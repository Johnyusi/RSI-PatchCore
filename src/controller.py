"""Group D: choose from the retained bank, evaluate a copy and commit only on improvement."""
import os, csv, json, time, shutil, hashlib, sys
from pathlib import Path
from fractions import Fraction
import numpy as np
import faiss, torch, torchvision
from PIL import Image
from torchvision import transforms as T
from sklearn.metrics import roc_auc_score
from patchcore import patchcore, common

def accept(delta):
    return delta > Fraction(1,1000)

def choose(dist):
    # Stable ties: image order in manifest, then row-major patch position.
    counts = np.zeros(len(dist)//784, dtype=int)
    picked=[]
    for j in np.argsort(-dist,kind="stable"):
        if counts[j//784] >= 10:
            continue
        picked.append(j)
        counts[j//784]+=1
        if len(picked)==100:
            break
    assert len(set(picked))==100 and counts.max()<=10
    return picked

def write(path,header,rows):
    with path.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def search(index,x):
    d=index.search(x,1)[0].ravel()
    assert np.isfinite(d).all()
    return d

def evaluate(index,x,y):
    # Official 1-NN squared L2 followed by max over all patches.
    d=search(index,x)
    s=d.reshape(len(y),784).max(axis=1)
    z=np.subtract.outer(s[y==1],s[y==0])
    auc=Fraction(int(2*(z>0).sum()+(z==0).sum()),2*z.size)
    assert abs(float(auc)-roc_auc_score(y,s))<1e-12
    return auc,s,d

@torch.no_grad()
def embed(model,root,paths):
    trans=T.Compose([T.Resize(256),T.CenterCrop(224),T.ToTensor(),
        T.Normalize([.485,.456,.406],[.229,.224,.225])])
    model.forward_modules.eval()
    parts=[]
    for i in range(0,len(paths),6):
        images=torch.stack([trans(Image.open(root/p).convert("RGB")) for p in paths[i:i+6]])
        parts.append(np.asarray(model._embed(images.to(model.device))))
    x=np.ascontiguousarray(np.concatenate(parts),dtype=np.float32)
    assert x.shape==(len(paths)*784,1024)
    return x

def main():
    assert [accept(x) for x in [Fraction(-1),0,Fraction(1,1000),Fraction(2,1000)]]==[False,False,False,True]
    b=Path(os.environ["B"])
    out=Path(sys.argv[1])
    out.mkdir()
    m=json.loads((b/"manifest.json").read_text())
    root=Path(m["root"])
    val,batches=m["validation"],m["feedback"]
    train=m["initial"]+sum(batches,[])
    assert list(map(len,batches))==[len(z) for z in np.array_split(range(len(train)-len(m["initial"])),5)] and len(train) in (256,214,180)
    assert all(p.startswith(m["initial"][0].split("/")[0]+"/train/good/") for p in train)
    allpaths=train+val+m["holdout"]
    assert len(set(allpaths))==len(allpaths) in (480,434,374)
    old=list(csv.DictReader((b/"scores.csv").open()))
    assert [r["path"] for r in old]==val
    y=np.array([int(r["label"]) for r in old])
    assert (len(y),y.sum()) in [(104,40),(100,47),(75,31)]
    shutil.copy(b/"manifest.json",out)
    shutil.copy(__file__,out)
    torch.manual_seed(42)
    dev=torch.device("cuda:0")
    model=patchcore.PatchCore(dev)
    model.load_from_path(str(b),dev,common.FaissNN(False,4))
    bank=model.anomaly_scorer.nn_method.search_index
    assert bank.ntotal==int(len(m["initial"])*784*.1) and bank.metric_type==faiss.METRIC_L2
    config=dict(group="D",seed=42,k=100,cap=10,epsilon=">0.001",torch=torch.__version__,
        torchvision=torchvision.__version__,faiss=faiss.__version__,gpu=torch.cuda.get_device_name(0))
    (out/"config.json").write_text(json.dumps(config,indent=2))
    x=embed(model,root,val)
    j,s,d=evaluate(bank,x,y)
    np.testing.assert_allclose(s,[float(r["score"]) for r in old],rtol=1e-5,atol=1e-5)
    assert abs(float(j)-json.loads((b/"metrics.json").read_text())["all"][1])<1e-12
    header="round,batch,before,candidate_size,previous_auc,candidate_auc,delta,decision,retained_auc,size,seconds".split(",")
    rows=[]
    for t,paths in enumerate([[]]+batches):
        start=time.perf_counter()
        folder=out/f"round_{t}"
        folder.mkdir()
        before,prev=bank.ntotal,j
        if t:
            features=embed(model,root,paths)
            dist=search(bank,features)
            ids=choose(dist)
            write(folder/"selected.csv",["rank","source","row","col","l2_squared"],
                [(rank,paths[i//784],i%784//28,i%28,float(dist[i])) for rank,i in enumerate(ids,1)])
            additions=features[ids]
            np.save(folder/"candidate_additions.npy",additions)
            candidate=faiss.clone_index(bank)
            candidate.add(additions)
            assert bank.ntotal==before and candidate.ntotal==before+100
            cj,cs,cd=evaluate(candidate,x,y)
            assert np.max(cd-d)<0.001
            decision="accept" if accept(cj-prev) else "reject"
            if decision=="accept":
                bank,j,s,d=candidate,cj,cs,cd
            del features
        else:
            cj,cs,decision=j,s,"initial"
        assert j>=prev and bank.ntotal==before+100*(decision=="accept")
        write(folder/"scores.csv",["path","label","candidate","retained"],zip(val,y,cs,s))
        shutil.copy(b/"patchcore_params.pkl",folder)
        file=folder/"nnscorer_search_index.faiss"
        faiss.write_index(bank,str(file))
        check=faiss.read_index(str(file))
        np.testing.assert_array_equal(check.reconstruct_n(0,bank.ntotal),bank.reconstruct_n(0,bank.ntotal))
        bank=check
        rows.append([t,len(paths),before,before+100 if t else before,float(prev),float(cj),
                     float(cj-prev),decision,float(j),bank.ntotal,round(time.perf_counter()-start,3)])
        write(out/"iteration_log.csv",header,rows)
        print(rows[-1],flush=True)
    np.testing.assert_allclose(evaluate(bank,x,y)[1],s,rtol=1e-6)
    print("PASS",flush=True)

if __name__=="__main__":
    main()

