"""Distill the ramp-constrained anchor interval teacher; compare matched checks."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn


class ResidualRanker(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,12),
                                nn.SiLU(),nn.Linear(12,1))
    def forward(self,x):
        return self.body(x).squeeze(-1)


def load(p):
    rows=[json.loads(f.read_bytes()) for f in sorted(p.glob("*.json")) if f.name!="summary.json"]
    assert rows and len({r["scenario_id"] for r in rows})==len(rows)
    return rows


def features(y):
    # The exact teacher outcome (column 3) is excluded.
    return np.column_stack((y[:,0]/24.,(y[:,1]-y[:,0])/24.,np.log1p(y[:,2]),
                            np.log1p(np.maximum(0.,y[:,4:10])),y[:,10],
                            np.log1p(np.maximum(0.,y[:,11:14])), y[:,14:]))


def report(rows,net,center,scale):
    delta=[]; seen=[]
    for r in rows:
        a=np.array(r["intervals"],dtype=float)
        if not len(a):
            delta.append([0.,0.,0.,0.]);seen.append([0,0]);continue
        x=torch.tensor(features(a),dtype=torch.float32)
        with torch.no_grad():
            pred=net((x-center)/scale).numpy()
        h=np.log1p(a[:,2])
        order=np.argsort(-h,kind="stable")
        learn=np.argsort(-(h+pred),kind="stable")
        for idx,l in enumerate((1,2)):
            z=np.max(a[order[:l],3])
            w=np.max(a[learn[:l],3])
            if idx==0:
                row=[z,w]; chosen=[int(order[0]!=learn[0])]
            else:
                row.extend([z,w]);chosen.append(int(set(order[:l])!=set(learn[:l])))
        delta.append(row);seen.append(chosen)
    out={}
    a=np.asarray(delta)
    for i,k in enumerate((1,2)):
        phys,learn=a[:,2*i:2*i+2].T
        diff=learn-phys
        out[f"budget_{k}"]=dict(physical_eur=float(phys.sum()),learned_eur=float(learn.sum()),
            median_delta=float(median(diff)),losses=int((diff< -1e-6).sum()),
            wins=int((diff>1e-6).sum()),different_proposals=int(np.array(seen)[:,i].sum()))
    return dict(n=len(rows),oracle_eur=sum(r["teacher_eur"] for r in rows),**out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","dev","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.manual_seed(741)
    train,dev=load(opt.train),load(opt.dev)
    assert not ({r["scenario_id"] for r in train}&{r["scenario_id"] for r in dev})
    valid=[r for r in train if r["intervals"]]
    if not valid:
        raise ValueError("No feasible prescreened training intervals.")
    a=np.concatenate([np.array(r["intervals"],dtype=float) for r in valid])
    x=torch.tensor(features(a),dtype=torch.float32)
    center=x.mean(0)
    scale=x.std(0,unbiased=False).clamp(min=1e-3)
    weights=torch.tensor(np.repeat([1/len(r["intervals"]) for r in valid],
        [len(r["intervals"]) for r in valid]),dtype=torch.float32)
    y=torch.from_numpy(np.log1p(a[:,3])-np.log1p(a[:,2])).float()
    z=(x-center)/scale
    net=ResidualRanker(x.shape[1])
    optim=torch.optim.AdamW(net.parameters(),lr=0.005,weight_decay=.01)
    for _ in range(250):
        optim.zero_grad()
        loss=(nn.functional.smooth_l1_loss(net(z),y,reduction="none")*weights).sum()/weights.sum()
        loss.backward();optim.step()
    rep=dict(training_candidates=len(a),training_positives=int((a[:,3]>1.e-7).sum()),
             train=report(train,net,center,scale),dev=report(dev,net,center,scale))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    torch.save(dict(state=net.state_dict(),center=center,scale=scale),opt.out/"rank.pt")
    print(rep,flush=True)


if __name__=="__main__":
    main()