"""Learn which commitment edits pay off from solver-free rollouts."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .benchmark_native_commit_prune import (
    ROOT,anchor,paths,redispatch,variant,hydro_move,demand_move,
    candidate_list,attempt,main,
)
from .benchmark_native_decoder import T,U,V,SL,O,WW,SW,TF,TK,TC,TS,TD
from .benchmark_native_storage import route_room

OUT=ROOT/"native_commit_learnrank_v1"
K=32

def prior(c,b):
    route=paths(c)
    ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
    inc=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
    for i,inds in enumerate(ids):
        order=np.argsort(np.where(route[inds,2]<0,0,np.where(route[inds,5]<0,1,2)),kind="stable")
        inc[i,:len(inds)]=inds[order]
    return route,inc

def descriptors(c,q,f,route,incoming,edits):
    rows=[]
    for k,a,b in edits:
        p=q[T,k,a:b]
        local=q[O,k,a:b]+q[WW,k,a:b]+q[SW,k,a:b]
        # Independent local/remote totals overestimate shared-route feasibility;
        # audit remains obligatory. Limit feature cost: inspect local plus one-hop only.
        remote=np.zeros_like(p)
        for ri in incoming[k]:
            if ri<0:break
            rr=route[ri]
            j=int(rr[0])
            if j==k or rr[5]>=0:continue
            port=np.maximum(0.,rr[4]-rr[3]*f[int(rr[2]),a:b])
            remote+=np.minimum(port,q[O,j,a:b]+q[WW,j,a:b]+q[SW,j,a:b])
        total=local+remote
        cap=max(c.st[k,TC],1.)
        ratio=np.minimum(total/np.maximum(p,1.),5.)
        rows.append([a/24,(b-a)/24,b/24,p.sum()/1000,p.mean()/cap,
                     p.max()/cap,c.st[k,TF]/200,c.st[k,TK]/10000,
                     c.st[k,TS]/cap,c.st[k,TD]/cap,q[V,k,a:b].sum(),
                     ratio.min(),ratio.mean(),np.mean(total>=p-1.e-7),
                     np.maximum(p-total,0).sum()/1000,local.sum()/1000,
                     remote.sum()/1000,np.mean(local>=p-1.e-7)])
    return np.asarray(rows,dtype=np.float32).reshape(-1,18)

def train():
    torch.set_num_threads(1)
    torch.manual_seed(733)
    rng=np.random.default_rng(733)
    cfg=torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    train_set=json.loads((ROOT/"native_hydro_v1/cohort.json").read_bytes())["test"]
    xx=[]; yy=[]; ww=[]
    for row in train_set:
        d,c,_,b=anchor(net,Path(row["path"]))
        assert d.scenario_id==row["scenario_id"]
        route,inc=prior(c,b)
        base=min((redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
        base=variant(c,base,route,inc,False)[0]
        base=variant(c,base,route,inc,True)[0]
        f,flow,s,_,_=hydro_move(base[2],base[4],c.st,c.costs,route,False)
        base=demand_move(c,(base[0]-s,f[SL].sum()*c.costs[0],f,base[3],flow,base[5]),route,inc)[0]
        q,f=base[2],base[4]
        edits=candidate_list(c,q,True)
        if len(edits)>256:
            extra=sorted(rng.choice(np.arange(128,len(edits)),128,replace=False))
            edits=edits[:128]+[edits[i] for i in extra]
        if not edits:continue
        targets=[]
        for k,a,b in edits:
            ok,delta=attempt(q.copy(),f.copy(),k,a,b,c.st,c.costs,route,inc)
            targets.append(-delta if ok else 0.)
        x=descriptors(c,q,f,route,inc,edits)
        xx.append(x)
        yy.extend(np.log1p(np.asarray(targets)/10000))
        ww.extend([1./len(edits)]*len(edits))
        print(d.scenario_id,len(edits),sum(y>0 for y in targets),flush=True)
    x=torch.from_numpy(np.concatenate(xx))
    y=torch.tensor(yy,dtype=torch.float32)
    w=torch.tensor(ww,dtype=torch.float32)
    center=x.mean(0); scale=x.std(0).clamp_min(.01)
    x=(x-center)/scale
    model=ranker()
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    # Expected log-saving on partial candidate rollouts; zero denotes failed edits.
    for _ in range(120):
        opt.zero_grad()
        score=model(x).squeeze(1)
        loss=(w*(score-y).square()).sum()/w.sum()
        loss.backward()
        opt.step()
    OUT.mkdir(exist_ok=True,parents=True)
    torch.save(dict(state=model.state_dict(),center=center,scale=scale,
                    scenarios=[r["scenario_id"] for r in train_set]),OUT/"ranker.pt")
    print("rollouts",len(y),"accepted",int((y>0).sum()),"training loss",float(loss.detach()),flush=True)

def ranker():
    return nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

def runner(c,base,route,inc,model,center,scale):
    q,f=base[2],base[4]
    edits=candidate_list(c,q,True)
    if model is not None and edits:
        with torch.no_grad():
            x=torch.from_numpy(descriptors(c,q,f,route,inc,edits))
            score=model((x-center)/scale).squeeze(1).numpy()
        edits=[edits[i] for i in np.argsort(-score,kind="stable")]
    saving, accepted=0.,0
    for k,a,b in edits[:K]:
        trial,flow=q.copy(),f.copy()
        ok,d=attempt(trial,flow,k,a,b,c.st,c.costs,route,inc)
        if ok:
            q,f=trial,flow
            saving-=d
            accepted+=1
    assert np.array_equal(q[SL],base[2][SL])
    return (base[0]-saving,base[1],q,base[3],f,base[5]),dict(accepted=accepted,eligible=len(edits))

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["train"]:
        train()
    else:
        cfg=torch.load(OUT/"ranker.pt",weights_only=True)
        model=ranker()
        model.load_state_dict(cfg["state"]);model.eval()
        main(additional={
            "fuel32":lambda c,b,r,i:runner(c,b,r,i,None,None,None),
            "learn32":lambda c,b,r,i:runner(c,b,r,i,model,cfg["center"],cfg["scale"]),
        })

