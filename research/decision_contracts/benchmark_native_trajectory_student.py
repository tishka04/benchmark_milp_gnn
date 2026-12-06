"""Scenario-wise request-level distillation and a programmed clamp block."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as f


class Student(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer("mean",torch.zeros(width))
        self.register_buffer("sd",torch.ones(width))
        self.project=nn.Linear(width,24)
        self.time=nn.Conv1d(24,24,5,padding=2)
        self.head=nn.Linear(24,8)

    def forward(self,x):
        a=f.silu(self.project(((x-self.mean)/self.sd).clamp(-8,8)))
        b=f.silu(self.time(a.transpose(1,2))).transpose(1,2)
        return self.head(a+b).chunk(2,dim=-1)


class ProgrammedBounds(nn.Module):
    """Fixed weights implicitly [1,1] and [1,-1], not trained."""
    def __init__(self):
        super().__init__()
        self.register_buffer("low",torch.tensor([-2.,-.7,-1.,-1.],dtype=torch.float64))
        self.register_buffer("high",torch.tensor([2.,.3,1.,1.],dtype=torch.float64))

    def forward(self,x):
        # Equivalent to elementwise clip, up to float64 rounding.
        return self.low+f.relu(x-self.low)-f.relu(x-self.high)


def proposal(model,x,y,threshold=.5,programmed=False,scale=1.):
    with torch.inference_mode():
        logits,sizes=model(torch.as_tensor(x,dtype=torch.float32))
        mask=torch.sigmoid(logits)>=threshold
        z=torch.as_tensor(np.asarray(y[...,:4],dtype=np.float64).copy())
        q=z+scale*sizes.to(torch.float64)
        if programmed:
            q=ProgrammedBounds()(q)
        out=np.asarray(y,dtype=np.float64).copy()
        out[...,:4]=torch.where(mask,q,z).numpy()
        return out


def loss_for(model,x,y):
    mask=y.abs()>1.e-6
    logits,mag=model(x)
    n=mask.sum().float()
    # Sparse equation edits, not a histogram dominated by untouched decisions.
    weights=torch.where(mask,torch.clamp(1.0/mask.float().mean().clamp(min=1.e-6),max=24.),1.)
    ce=(f.binary_cross_entropy_with_logits(logits,mask.float(),reduction="none")*weights).sum()/weights.sum()
    size=f.smooth_l1_loss(mag[mask],y[mask],reduction="sum")/n.clamp(min=1.)
    return ce+size


def collect(cohort,traces):
    ids=[r["scenario_id"] for r in json.loads(cohort.read_bytes())["test"]]
    result=[]
    for uid in ids:
        with np.load(traces/(uid+".npz"),allow_pickle=False) as z:
            assert np.isfinite(z["x"]).all() and np.isfinite(z["target"]).all()
            result.append((uid,torch.from_numpy(z["x"].astype(np.float32)),
                          torch.from_numpy(z["target"].astype(np.float32)),bool(z["accepted"])))
    return result


@torch.inference_mode()
def score(model,rows,threshold):
    true=pred=hit=n=win=0
    err=none=0.
    for _,x,y,accepted in rows:
        mask=y.abs()>1.e-6
        logits,delta=model(x)
        select=torch.sigmoid(logits)>=threshold
        q=torch.where(select,delta,0.)
        true+=int(mask.sum()); pred+=int(select.sum()); hit+=int((mask&select).sum())
        err+=float((q-y).abs().sum()); none+=float(y.abs().sum()); n+=y.numel()
        win+=int(accepted)
    return dict(cases=len(rows),teacher_wins=win,mae=err/n,zero_mae=none/n,
                precision=hit/max(1,pred),recall=hit/max(1,true),
                f1=2*hit/max(1,pred+true),proposed_entries=pred,teacher_entries=true)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--traces",required=True,type=Path)
    p.add_argument("--train",required=True,type=Path,nargs="+")
    p.add_argument("--validate",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    assert {q.parent.name for q in a.train}=={"cohort_871693","cohort_871694"}
    assert a.validate.parent.name=="cohort_871695"
    proto=json.loads((a.traces/"protocol.json").read_bytes())
    train=[q for src in a.train for q in collect(src,a.traces)]
    val=collect(a.validate,a.traces)
    assert len(set(q[0] for q in train+val))==len(train)+len(val)==len(proto["ids"])
    assert set(q[0] for q in train+val)==set(proto["ids"])
    torch.set_num_threads(1)
    torch.manual_seed(32)
    rng=np.random.default_rng(42)
    model=Student(train[0][1].shape[-1])
    flat=torch.cat([q[1].flatten(0,1) for q in train],0)
    model.mean.copy_(flat.mean(0));model.sd.copy_(flat.std(0).clamp(min=1.e-5))
    del flat
    opt=torch.optim.AdamW(model.parameters(),lr=1.e-3,weight_decay=.01)
    best=None
    for epoch in range(1,25):
        model.train()
        for i in rng.permutation(len(train)):
            _,x,y,_=train[int(i)]
            opt.zero_grad()
            loss=loss_for(model,x,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        if epoch%4:continue
        model.eval()
        for threshold in (.4,.5,.6,.7,.8):
            k=score(model,val,threshold)
            key=(k["f1"],-k["mae"])
            if best is None or key>best[0]:
                best=(key,epoch,threshold,k,{k:v.detach().clone() for k,v in model.state_dict().items()})
        print(epoch,best[1],best[2],round(best[3]["f1"],4),flush=True)
    _,epoch,th,vs,weights=best
    model.load_state_dict(weights)
    a.out.mkdir(exist_ok=True,parents=True)
    torch.save(dict(weights=weights, width=int(model.mean.numel()),threshold=th,train_ids=[q[0] for q in train],
                    validation_ids=[q[0] for q in val]),a.out/"student.pt")
    r=dict(epoch=epoch,threshold=th,validation=vs,train=score(model,train,th),
           data_protocol_sha256=hashlib.sha256((a.traces/"protocol.json").read_bytes()).hexdigest(),
           fit_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (a.out/"summary.json").write_text(json.dumps(r,indent=2))
    print(r,flush=True)


if __name__=="__main__":
    main()
