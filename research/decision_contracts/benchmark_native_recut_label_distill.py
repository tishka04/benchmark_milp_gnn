"""Test upstream thermal proposals against the complete storage-aware hybrid."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from contextlib import contextmanager
from torch import nn
from .benchmark_native_recut_early_rank import ranked,service,a,e,CAP,tree,graph_layer
from .benchmark_native_decoder import SL,pack
from src.milp.scenario_loader import load_scenario_data


def physical_score(c,q,topology):
    x,f=q[2].copy(),q[4].copy()
    moved=graph_layer(x,f,*topology,True)
    return (q[0]-(c.costs[6]-c.costs[4])*moved*c.costs[0],q[1],x,q[3],f,q[5])


def dataset(rows):
    rng=np.random.default_rng(8149)
    X=[]; label=[[],[]]
    for item in rows:
        c=pack(load_scenario_data(Path(item["path"])))
        y,q=service.physics_anchor(c)
        topology=tree(c.topology)
        for rep in range(2):
            edits,x,h=service.choices(c,y,q)
            if not edits:continue
            idx=np.unique(np.r_[service.rank(h)[:24],rng.choice(len(edits),size=min(24,len(edits)),replace=False)])
            old=physical_score(c,q,topology)
            X.append(x[idx])
            scale=max(100.,c.scale*.0001)
            bestp=old
            chosen=y,q
            for i in idx:
                y1=service.apply(y,edits[i]);q1=service.dispatch(c,y1)
                new=physical_score(c,q1,topology)
                label[0].append(np.log1p(max(0.,q[0]-q1[0])/scale) if service.safe(q,q1,True) else 0.)
                label[1].append(np.log1p(max(0.,old[0]-new[0])/scale) if service.safe(old,new,True) else 0.)
                if service.safe(old,new,True) and new[0]<bestp[0]:
                    bestp=new;chosen=y1,q1
            y,q=chosen
    xx=torch.from_numpy(np.concatenate(X))
    yy=[torch.tensor(v,dtype=torch.float32) for v in label]
    return xx,yy


def newmodel(width):
    return nn.Sequential(nn.Linear(width,80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))


def trainer(rows,out):
    fn=out/"weights.pt"
    if not fn.exists():
        x,ys=dataset(rows)
        state=[]
        for y in ys:
            torch.manual_seed(8149)
            model=newmodel(x.shape[1])
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            for _ in range(28):
                for i in torch.randperm(len(y)).split(128):
                    z=model(x[i]).reshape(-1)
                    loss=((z-y[i]).square()*(1.+y[i])).mean()
                    opt.zero_grad();loss.backward();opt.step()
            state.append(model.state_dict())
        torch.save(dict(state=state,width=x.shape[1],n=len(x),pos=[int((y>0).sum()) for y in ys]),fn)
    ck=torch.load(fn,weights_only=True)
    mods=[]
    for st in ck["state"]:
        m=newmodel(ck["width"])
        m.load_state_dict(st);m.eval();mods.append(m)
    print("solver-free",ck["n"],ck["pos"],flush=True)
    return mods,ck["n"],ck["pos"]


@contextmanager
def rule_mode(is_rule):
    namespace=a.d.base.__globals__
    old=namespace["run_rank"]
    if is_rule:
        def forced(c,model,method,**kwargs):
            return old(c,model,"rule_point",**kwargs)
        namespace["run_rank"]=forced
    try:yield
    finally:namespace["run_rank"]=old


def execute(net,recipes,rank,ck,r,arm):
    with rule_mode(arm=="physical"),ranked("control" if arm=="frozen" else "recut") as counts:
        ans=e.execute(net,recipes,rank,ck,r,"salvage")
    return dict(ans,forecast_shutdown=counts[0],forecast_derate=counts[1])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","train","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    records=json.loads(opt.cohort.read_bytes())["test"]
    ids=[r["scenario_id"] for r in records]
    assert len(set(ids))==len(ids)==24
    protocol=dict(ids=ids,script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=CAP)
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    train=json.loads(opt.train.read_bytes())["test"]
    assert not set(ids)&{r["scenario_id"] for r in train}
    mods,n,pos=trainer(train,opt.out)
    arms=("frozen","physical","raw_label","recut_label")
    models=dict(frozen=net,physical=net,raw_label=mods[0],recut_label=mods[1])
    rows=[]
    for i,it in enumerate(records):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            row={};times={arm:[] for arm in arms}
            for h in range(3):
                j=(i+h)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=execute(models[arm],recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["frozen"]["eur"]),row[k]["realized_moves"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows),train_rows=n,positive=pos)
    for arm,base in (("raw_label","frozen"),("recut_label","frozen"),("recut_label","raw_label"),("recut_label","physical"),("physical","frozen")):
        d=rep[arm+"_vs_"+base]={}
        d["same_plan"]=sum(r[arm]["plan"]==r[base]["plan"] for r in rows)
        d["same_menu"]=sum(r[arm]["actions"]==r[base]["actions"] for r in rows)
        for k in ("eur","ens","direct_co2_t","seconds","forecast_shutdown","forecast_derate"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()