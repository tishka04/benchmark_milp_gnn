"""Distill audited proposal gains and compare one-verification rankings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("train","dev","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    opt=parser.parse_args()
    train=json.loads(opt.train.read_bytes());dev=json.loads(opt.dev.read_bytes())
    assert {r["scenario_id"] for r in train}.isdisjoint(r["scenario_id"] for r in dev)
    # Weight independent training grids equally, not every correlated window.
    src=[(a,1./len(r["rows"])) for r in train for a in r["rows"]]
    x=np.array([a["features"] for a,_ in src])
    mu=x.mean(axis=0);sd=np.maximum(x.std(axis=0),1e-6)
    res=np.array([(a["cost_gain"]-a["margin_score"])/100000. for a,_ in src])
    w=torch.tensor([v for _,v in src],dtype=torch.float32)
    xx=torch.tensor(np.clip((x-mu)/sd,-6,6),dtype=torch.float32)
    yy=torch.tensor(res,dtype=torch.float32)
    torch.manual_seed(871631)
    torch.set_num_threads(1)
    model=nn.Sequential(nn.Linear(xx.shape[1],8),nn.ReLU(),nn.Linear(8,1))
    optim=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.15)
    for _ in range(240):
        optim.zero_grad()
        residual=(model(xx).flatten()-yy).abs()
        h=torch.where(residual<.15,.5*residual.square(),.15*(residual-.075))
        loss=(h*w).sum()/w.sum()
        loss.backward();optim.step()
    pairs=[]
    for r in dev:
        rr=r["rows"]
        if not rr:
            continue
        x=np.array([a["features"] for a in rr])
        prior=np.array([a["margin_score"] for a in rr])
        with torch.no_grad():
            pred=prior+1.e5*model(torch.tensor(np.clip((x-mu)/sd,-6,6),dtype=torch.float32)).flatten().numpy()
        picks={k:int(np.argmax(v)) for k,v in (
            ("learned",pred),("margin",prior),("volume",np.array([a["volume"] for a in rr])),
            ("teacher",np.array([a["cost_gain"] for a in rr])))}
        pairs.append(dict(scenario_id=r["scenario_id"],candidates=len(rr),picks=picks,
                          gains={a:rr[i]["cost_gain"] for a,i in picks.items()},
                          co2={a:rr[i]["co2_gain"] for a,i in picks.items()}))
    summary=dict(train_n=len(train),rows=len(src),train_multi=sum(len(r["rows"])>1 for r in train),
                 dev_n=len(dev),dev_multi=sum(len(r["rows"])>1 for r in dev),eligible=len(pairs))
    for a in ("learned","margin","teacher"):
        for b in ("volume","margin") if a!="margin" else ("volume",):
            if a==b:continue
            summary[a+"__"+b]={}
            for k in ("gains","co2"):
                v=np.array([q[k][a]-q[k][b] for q in pairs]+[0.]*(len(dev)-len(pairs)))
                summary[a+"__"+b][k]=dict(med=float(np.median(v)),total=float(v.sum()),
                                         wins=int((v>1e-6).sum()),losses=int((v< -1e-6).sum()))
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(weights=model.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd)),opt.out/"head.pt")
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    (opt.out/"comparisons.json").write_text(json.dumps(pairs,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
