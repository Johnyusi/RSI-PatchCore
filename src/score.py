import os,sys,json,shutil,csv
from pathlib import Path
import torch,numpy as np,faiss
b=Path(os.environ["B"])
o=Path(os.environ["O"])
from controller import embed,evaluate,write,patchcore,common
m=json.loads((o/"manifest.json").read_text())
assert m==json.loads((b/"manifest.json").read_text())
assert len(list(o.glob("*/round_*/nnscorer_search_index.faiss")))==15
shutil.copy(__file__,o)
dev=torch.device("cuda:0")
model=patchcore.PatchCore(dev)
model.load_from_path(str(b/"round_0"),dev,common.FaissNN(False,4))
res={}
rounds=[]
for split,n,k in [("validation",len(m["validation"]),len(m["validation"])-len(m["initial"])),("holdout",len(m["holdout"]),{64:79,53:94,44:61}[len(m["initial"])])]:
    paths=m[split]
    y=np.array([int(Path(p).parent.name!="good") for p in paths])
    assert len(paths)==n and y.sum()==k
    x=embed(model,Path(m["root"]),paths)
    scores=[]
    for g in "ABCDE":
        folder=b/"round_0" if g=="A" else b/"round_5" if g=="D" else o/g/"round_5"
        idx=faiss.read_index(str(folder/"nnscorer_search_index.faiss"))
        a,s,_=evaluate(idx,x,y)
        scores.append(s)
        res.setdefault(g,[idx.ntotal]).append(float(a))
        print(split,g,idx.ntotal,float(a),flush=True)
    write(o/(split+".csv"),["path","label"]+list("ABCDE"),zip(paths,y,*scores))
    # Replay retained snapshots only. No test scores enter the update policy.
    for group,base in [("C",o/"C"),("D",b)]:
        for t in range(6):
            folder=base/f"round_{t}" if t else b/"round_0"
            idx=faiss.read_index(str(folder/"nnscorer_search_index.faiss"))
            auc,_,_=evaluate(idx,x,y)
            rounds.append([group,t,split,idx.ntotal,float(auc)])
    del x
write(o/"rounds.csv",["group","round","split","size","auc"],rounds)
old=list(csv.DictReader((b/"iteration_log.csv").open()))
for g,r in zip("AD",[old[0],old[-1]]):
    assert abs(res[g][1]-float(r["retained_auc"]))<1e-12
write(o/"summary.csv",["group","bank_size","validation_auc","test_auc","test_gain_pp"],[[g,*z,round(100*(z[-1]-res["A"][-1]),6)] for g,z in res.items()])
print("PASS")
