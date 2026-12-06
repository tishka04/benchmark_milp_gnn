"""Distill a one-rollout choice between individually audited commitment signals."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn


ARMS=("single","cluster")


def load(p):
    rows=[json.loads(f.read_bytes()) for f in sorted(p.glob("*.json")) if f.name!="summary.json"]
    assert rows and len({r["scenario_id"] for r in rows})==len(rows)
    return rows


def feature(r,arm):
    c=r["control"];a=r[arm]
    other=r[ARMS[1-ARMS.index(arm)]]
    return np.array([int(arm=="cluster"),a["units"],other["units"],
        np.log1p(a["optimistic_eur"]),np.log1p(other["optimistic_eur"]),
        np.log1p(abs(c["eur"])),np.log1p(c["ens"]),
        np.log1p(c["direct_co2_t"]),np.log1p(c["gross_imports"]),
        np.log1p(c["gross_exports"]),r["zones"]/200.,r["score"]],dtype=np.float32)


def gains(r,arm):
    a=r[arm];c=r["control"]
    if not a["keep"]:
        return 0.,0.,0.
    return c["eur"]-a["eur"],c["direct_co2_t"]-a["direct_co2_t"],c["ens"]-a["ens"]


def report(rows,net,center,scale):
    values={m:[] for m in ("single_first","group_first","physical","student","posthoc_ceiling")}
    counts={m:dict(single=0,cluster=0,none=0) for m in values}
    for r in rows:
        possible=[a for a in ARMS if r[a]["units"]]
        for name in values:
            if not possible:
                counts[name]["none"]+=1
                values[name].append((0.,0.,0.))
                continue
            if name=="single_first":
                a=possible[0]
            elif name=="group_first":
                a=possible[-1]
            elif name=="physical":
                a=max(possible,key=lambda key:r[key]["optimistic_eur"])
            elif name=="posthoc_ceiling":
                a=max(possible,key=lambda key:gains(r,key)[0])
            else:
                x=torch.tensor(np.array([feature(r,key) for key in possible]))
                with torch.no_grad():
                    v=net((x-center)/scale).flatten().numpy()
                a=possible[int(v.argmax())]
            counts[name][a]+=1
            values[name].append(gains(r,a))
    out={}
    for name,val in values.items():
        v=np.asarray(val)
        out[name]=dict(cost_savings_eur=float(v[:,0].sum()),co2_savings_t=float(v[:,1].sum()),
                       ens_savings_mwh=float(v[:,2].sum()),median_eur=float(median(v[:,0])),
                       cases_won=int((v[:,0]>1.e-6).sum()),choices=counts[name])
    for control in ("group_first","single_first","physical"):
        d=np.asarray(values["student"])[:,0]-np.asarray(values[control])[:,0]
        out["student__"+control]=dict(med=float(median(d)),wins=int((d>1.e-6).sum()),
            losses=int((d< -1.e-6).sum()),total=float(d.sum()))
    return dict(n=len(rows),**out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","dev","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(871646);torch.set_num_threads(1)
    train,dev=load(opt.train),load(opt.dev)
    assert not ({r["scenario_id"] for r in train}&{r["scenario_id"] for r in dev})
    x=[];y=[];mass=[]
    for r in train:
        eligible=[a for a in ARMS if r[a]["units"]]
        for a in eligible:
            x.append(feature(r,a))
            y.append(np.log1p(gains(r,a)[0]/1000.))
            mass.append(1/len(eligible))
    x=torch.tensor(np.array(x));y=torch.tensor(y,dtype=torch.float32)
    mass=torch.tensor(mass,dtype=torch.float32)
    center=x.mean(0);scale=x.std(0,unbiased=False).clamp(min=1.e-3)
    z=(x-center)/scale
    net=nn.Sequential(nn.Linear(z.shape[1],16),nn.SiLU(),nn.Linear(16,1))
    optim=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.08)
    for _ in range(150):
        optim.zero_grad()
        loss=(nn.functional.smooth_l1_loss(net(z).flatten(),y,reduction="none")*mass).sum()/mass.sum()
        loss.backward();optim.step()
    s=dict(training_features=len(x),training_positives=int((y>0.).sum()),
           train=report(train,net,center,scale),dev=report(dev,net,center,scale))
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    torch.save(dict(state=net.state_dict(),center=center,scale=scale),opt.out/"rank.pt")
    print(s,flush=True)


if __name__=="__main__":
    main()