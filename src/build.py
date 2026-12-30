import os,sys,shutil,json,csv,time
from pathlib import Path
import numpy as np, torch,faiss
b=Path(os.environ["B"])
from controller import choose,embed,search,evaluate,write,common,patchcore
from patchcore import sampler
out=Path(sys.argv[1])
out.mkdir()
shutil.copy(__file__,out)
shutil.copy(b/"manifest.json",out)
m=json.loads((b/"manifest.json").read_text())
root=Path(m["root"])
v,h=m["validation"],m["holdout"]
allp=m["initial"]+sum(m["feedback"],[])+v+h
assert len(set(allp))==len(allp) in (480,434,374)
assert all(p.startswith(m["initial"][0].split("/")[0]+"/train/good/") for p in allp[:len(allp)-len(v)-len(h)])
dev=torch.device("cuda:0")
torch.manual_seed(42)
np.random.seed(42)
rng=np.random.default_rng(42)
model=patchcore.PatchCore(dev)
model.load_from_path(str(b/"round_0"),dev,common.FaissNN(False,4))
name="nnscorer_search_index.faiss"
base=model.anomaly_scorer.nn_method.search_index
banks={g:faiss.clone_index(base) for g in "BC"}
assert base.ntotal==int(len(m["initial"])*784*.1)
history=[embed(model,root,m["initial"])]
for t,paths in enumerate(m["feedback"],1):
    x=embed(model,root,paths)
    history.append(x)
    for g in "BCE":
        folder=out/g/f"round_{t}"
        folder.mkdir(parents=True)
        if g=="E":
            pool=np.concatenate(history)
            torch.manual_seed(42)
            np.random.seed(42)
            core=sampler.ApproximateGreedyCoresetSampler(.1,dev).run(pool)
            bank=faiss.IndexFlatL2(1024)
            bank.add(np.ascontiguousarray(core))
            assert bank.ntotal==int(.1*len(pool))
            del pool
        else:
            bank=banks[g]
            dist=rng.random(len(x)) if g=="B" else search(bank,x)
            ids=choose(dist)
            write(folder/"selected.csv",["path","row","col","priority"],[(paths[i//784],i%784//28,i%28,float(dist[i])) for i in ids])
            bank.add(x[ids])
            assert bank.ntotal==int(len(m["initial"])*784*.1)+100*t
        faiss.write_index(bank,str(folder/name))
        shutil.copy(b/"round_0/patchcore_params.pkl",folder)
    print("built round",t,"E size",bank.ntotal,flush=True)
