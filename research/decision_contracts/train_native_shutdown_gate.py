"""Diagnostic distillation of whether further arithmetic verification changes quality."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def arrays(rows):
    x=np.array([r["features"] for r in rows],dtype=np.float64)
    delta=np.array([[r["stop96"][k]-r["adaptive"][k] for k in ("eur","ens","direct_co2_t")]
                    for r in rows],dtype=np.float64)
    useful=(delta>np.array([.01,1e-6,1e-6])).any(axis=1)
    return x,delta,useful


def diag(stops,delta,useful):
    v=np.where(stops[:,None],delta,0.)
    return dict(stop_n=int(stops.sum()),miss_n=int((stops&useful).sum()),
                extra_cost_eur=float(v[:,0].sum()),extra_ens_mwh=float(v[:,1].sum()),
                extra_direct_co2_t=float(v[:,2].sum()),
                worst_missed_eur=float(v[:,0].max()))


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for a in ("train","dev","out"):
        arg.add_argument("--"+a,type=Path,required=True)
    opt=arg.parse_args()
    train=json.loads(opt.train.read_bytes());dev=json.loads(opt.dev.read_bytes())
    assert {r["scenario_id"] for r in train}.isdisjoint(r["scenario_id"] for r in dev)
    x,delta,y=arrays(train)
    xd,dd,yd=arrays(dev)
    assert 0<y.sum()<len(y)
    mu=x.mean(axis=0);sd=np.maximum(x.std(axis=0),1e-6)
    xx=torch.tensor(np.clip((x-mu)/sd,-6,6),dtype=torch.float32)
    target=torch.tensor(y.astype(np.float32))
    w=torch.tensor(1+np.minimum(4,np.maximum(0,delta[:,0])/max(1.,np.median(delta[y,0]))),dtype=torch.float32)
    torch.manual_seed(871631)
    torch.set_num_threads(1)
    # A single well-regularized linear head avoids fitting a large model to 24 labels.
    model=nn.Linear(x.shape[1],1)
    optim=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.15)
    for _ in range(240):
        optim.zero_grad()
        loss=(nn.functional.binary_cross_entropy_with_logits(
                model(xx).squeeze(-1),target,reduction="none")*w).mean()
        loss.backward();optim.step()
    with torch.no_grad():
        prob=torch.sigmoid(model(torch.tensor(np.clip((xd-mu)/sd,-6,6),dtype=torch.float32))).flatten().numpy()
    summary=dict(train_n=len(train),train_useful=int(y.sum()),dev_n=len(dev),dev_useful=int(yd.sum()),diagnostic=True)
    for cutoff in (.10,.20,.35):
        stop=(prob<cutoff)
        # Match coverage against simple arithmetic evidence on the dev batch.
        # This ranking is a diagnostic control, not a deployed policy.
        ctl=np.zeros(len(dev),dtype=bool)
        ctl[np.argsort(xd[:,1],kind="stable")[:int(stop.sum())]]=True
        summary[str(cutoff)]=dict(distilled=diag(stop,dd,yd),arithmetic=diag(ctl,dd,yd))
    summary["always_stop96"]=diag(np.ones(len(dev),dtype=bool),dd,yd)
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(weights=model.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd)),opt.out/"head.pt")
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
