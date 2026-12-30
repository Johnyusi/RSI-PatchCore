"""Offline audit of reference results or comparison against a fresh run."""
import argparse
import csv
from pathlib import Path
from statistics import mean
from run import HERE, CATEGORIES, check_split


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit(out=None):
    ref = HERE / "reference"
    data = {(r["category"], r["group"]): r for r in read(ref / "results.csv")}
    assert len(data) == 15
    for cat in CATEGORIES:
        m = check_split(cat)
        rows = read(ref / (cat + "_D.csv"))
        assert len(rows) == 6
        n = len(m["initial"]) * 784 // 10
        j = float(data[cat, "A"]["validation_auc"])
        for t, row in enumerate(rows):
            assert int(row["round"]) == t
            assert int(row["batch"]) == (len(m["feedback"][t-1]) if t else 0)
            assert int(row["before"]) == n and float(row["previous_auc"]) == j
            candidate = float(row["candidate_auc"])
            decision = "initial" if not t else "accept" if candidate-j > .001 else "reject"
            assert row["decision"] == decision
            if decision == "accept":
                n += 100
                j = candidate
            assert int(row["size"]) == n and float(row["retained_auc"]) == j
        assert n == int(data[cat, "D"]["size"]) and j == float(data[cat, "D"]["validation_auc"])
        if cat == "screw":
            for group, file, field in [("C","screw_C.csv","holdout"),("D","screw_D_holdout.csv","test_auc")]:
                history = read(ref / file)
                assert [int(r["round"]) for r in history] == list(range(6))
                assert float(history[-1][field]) == float(data[cat, group]["test_auc"])
                assert history[-1]["size"] == data[cat, group]["size"]
        if out and (out / cat).exists():
            folder = out / cat
            actual = read(folder / "comparison/summary.csv")
            assert [r["group"] for r in actual] == list("ABCDE")
            for r in actual:
                expected = data[cat, r["group"]]
                for field in ["validation_auc", "test_auc", "size"]:
                    key = "bank_size" if field == "size" else field
                    assert abs(float(r[key])-float(expected[field])) < 1e-9, (cat,field,r,expected)
            log = read(folder / "D/iteration_log.csv")
            assert len(log) == 6
            for x,y in zip(log,rows):
                for key in ("decision","size","candidate_auc","retained_auc"):
                    assert x[key] == y[key], (cat,key,x,y)
            print(cat, "run matches reference")
    if out:
        assert any((out / c).exists() for c in CATEGORIES), "No category output found"
    for g in "ABCDE":
        vals = [data[c,g] for c in CATEGORIES]
        print(g, "test %", round(100*mean(float(x["test_auc"]) for x in vals),5),
              "vectors", sum(int(x["size"]) for x in vals))
    print("Reference audit passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    audit(parser.parse_args().out)
