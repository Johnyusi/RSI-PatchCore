import os,json,csv,random,torch,numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from patchcore import patchcore,common,backbones,sampler
from patchcore.datasets.mvtec import MVTecDataset
from torch.utils.data import DataLoader,Subset
from PIL import Image
import sys
c=sys.argv[1]
root=Path(os.environ["ROOT"])
out=Path(os.environ["R"])/f"{c}_m0_seed42"
out.mkdir()
random.seed(42)
torch.manual_seed(42)
np.random.seed(42)
ds=MVTecDataset(str(root),c)
idx=list(range(len(ds)))
random.shuffle(idx)
paths=[str(Path(ds.data_to_iterate[i][2]).relative_to(root)) for i in idx]
assert len(set(paths))==len(paths)
n=len(paths)//5
kind=lambda p:Path(p).parent.name
test=sorted(str(p.relative_to(root)) for p in (root/c/"test").glob("*/*.png"))
bad=[p for p in test if kind(p)!="good"]
assert len(bad) > 0
m=round(len(bad)/3)
a,_=train_test_split(bad,train_size=m,random_state=42,stratify=list(map(kind,bad)))
val=paths[-n:]+sorted(a)
hold=sorted(set(test)-set(a))
assert len(set(val))==n+m and len(hold)==len(test)-m and not set(val)&set(hold)
(out/"manifest.json").write_text(json.dumps(dict(root=str(root),seed=42,initial=paths[:n],feedback=[list(x) for x in np.array_split(paths[n:-n],5)],validation=val,holdout=hold),indent=2))
reference=json.loads((Path(__file__).resolve().parents[1]/"splits"/(c+".json")).read_text())
actual=json.loads((out/"manifest.json").read_text())
del actual["root"]
assert actual==reference, "Split mismatch: check MVTec AD version and image order"
dev=torch.device("cuda:0")
net=backbones.load("wideresnet50")
net.name="wideresnet50"
model=patchcore.PatchCore(dev)
model.load(net,["layer2","layer3"],dev,(3,224,224),1024,1024,featuresampler=sampler.ApproximateGreedyCoresetSampler(0.1,dev),nn_method=common.FaissNN(False,4))
model.fit(DataLoader(Subset(ds,idx[:n]),batch_size=4))
model.save_to_path(str(out))
print("bank",model.anomaly_scorer.nn_method.search_index.ntotal)
scores=[]
with torch.inference_mode():
    for i in range(0,len(val),6):
        x=torch.stack([ds.transform_img(Image.open(root/p).convert("RGB")) for p in val[i:i+6]])
        scores.extend(map(float,model.predict(x)[0]))
assert len(scores)==n+m and np.isfinite(scores).all()
with (out/"scores.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["path","label","score"])
    w.writerows((p,int(p in a),s) for p,s in zip(val,scores))
res={}
for k in ["all"]+sorted(set(map(kind,a))):
    pos=[s for p,s in zip(val,scores) if p in a and k in ["all",kind(p)]]
    auc=float(roc_auc_score([0]*n+[1]*len(pos),scores[:n]+pos))
    d=np.subtract.outer(pos,scores[:n])
    assert np.isclose(auc,(d>0).mean()+.5*(d==0).mean())
    res[k]=[len(pos),auc]
print(res)
(out/"metrics.json").write_text(json.dumps(res,indent=2))
