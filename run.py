"""Run the report protocol in isolated subprocesses. Never reuse an output directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CATEGORIES = ("screw", "pill", "cable")


def check_split(category, root=None):
    split = json.loads((HERE / "splits" / (category + ".json")).read_text())
    batches = split["feedback"]
    train = split["initial"] + sum(batches, [])
    paths = train + split["validation"] + split["holdout"]
    assert split["seed"] == 42 and len(batches) == 5
    assert len(paths) == len(set(paths))
    assert all(p.startswith(category + "/train/good/") for p in train)
    assert all(p.startswith(category + "/") and ".." not in Path(p).parts for p in paths)
    if root:
        missing = [p for p in paths if not (root / p).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing, first: {root / missing[0]}")
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--category", choices=(*CATEGORIES, "all"), default="all")
    parser.add_argument("--out", type=Path, default=HERE / "outputs" / "seed42")
    parser.add_argument("--check-only", action="store_true", help="Verify input files without GPU")
    args = parser.parse_args()
    root, out = args.data.resolve(), args.out.resolve()
    cats = CATEGORIES if args.category == "all" else [args.category]
    for cat in cats:
        check_split(cat, root)
        print(cat, "input OK", flush=True)
    if args.check_only:
        return
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required. Check torch and CUDA_VISIBLE_DEVICES.")
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, ROOT=str(root), R=str(out), OMP_NUM_THREADS="4",
               PYTHONPATH=str(HERE / "vendor/src"), PYTHONNOUSERSITE="1")
    env.pop("PYTHONOPTIMIZE", None)

    def stage(script, *params):
        subprocess.run([sys.executable, "-u", str(HERE / "src" / script), *map(str, params)],
                       env=env, check=True)

    for cat in cats:
        dest = out / cat
        dest.mkdir()
        stage("initialize.py", cat)
        env["B"] = str(out / (cat + "_m0_seed42"))
        stage("controller.py", dest / "D")
        env.update(B=str(dest / "D"), O=str(dest / "comparison"))
        stage("build.py", env["O"])
        stage("score.py")
    print("Results:", out)


if __name__ == "__main__":
    main()
