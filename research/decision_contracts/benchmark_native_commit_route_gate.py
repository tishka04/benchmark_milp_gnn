"""Learn which shutdown attempts deserve long routes, from solver-free rollouts."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn

from .benchmark_native_commit_learnrank import OUT, anchor, demand_move, hydro_move, prior, redispatch, variant, ranker
from .benchmark_native_commit_learnrank_fast import cached_features
from .benchmark_native_commit_prune import BUDGET, candidate_list, main
from .benchmark_native_commit_mixed import attempt_mixed as attempt
from .benchmark_native_commit_route import extend, attempt_path, run
from .benchmark_native_decoder import SL, T
from .benchmark_native_storage import ROOT

FILE=OUT/"route_gate.pt"
LONG=48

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
    positive=0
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
        r4,i4=extend(c,route,inc,4)
        scores=[]
        for k,a,b in edits:
            ok2,d2=attempt(q.copy(),f.copy(),k,a,b,c.st,c.costs,route,inc)
            # If short succeeded, it makes the same choices as long
            # only if no extra renewables displace dispatchable supply.
            ok4,d4=attempt_path(q.copy(),f.copy(),k,a,b,c.st,c.costs,r4,i4)
            gain=(d2 if ok2 else 0.)-(d4 if ok4 else 0.)
            scores.append(np.sign(gain)*np.log1p(abs(gain)/10000.))
        x=cached_features(c.st,q,f,route,inc,np.asarray(edits,dtype=np.int64))
        xx.append(x);yy.extend(scores);ww.extend([1./len(edits)]*len(edits))
        positive+=sum(g>1.e-6 for g in scores)
        print(d.scenario_id,len(edits),sum(g>1.e-6 for g in scores),flush=True)
    x=torch.from_numpy(np.concatenate(xx))
    y=torch.tensor(yy,dtype=torch.float32)
    w=torch.tensor(ww,dtype=torch.float32)
    center=x.mean(0); scale=x.std(0).clamp_min(.01)
    x=(x-center)/scale
    model=ranker()
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(120):
        opt.zero_grad()
        score=model(x).squeeze(1)
        loss=(w*(score-y).square()).sum()/w.sum()
        loss.backward()
        opt.step()
    torch.save(dict(state=model.state_dict(),center=center,scale=scale,
                    scenarios=[r["scenario_id"] for r in train_set]),FILE)
    print("rollouts",len(y),"positive",positive,"loss",float(loss.detach()),flush=True)

def gate(c,base,route,inc,mode,model,cfg):
    q,f=base[2],base[4]
    edits=candidate_list(c,q,True)[:BUDGET]
    if not edits:
        return base,dict(accepted=0,eligible=0,long=0)
    x=cached_features(c.st,q,f,route,inc,np.asarray(edits,dtype=np.int64))
    if mode=="net":
        with torch.no_grad():
            score=model((torch.from_numpy(x)-cfg["center"])/cfg["scale"]).squeeze(1).numpy()
        idx=np.argsort(-score,kind="stable")
    else:
        # Favor material but not extreme shortfalls; the long path is
        # expensive and is unnecessary if nearby renewables suffice.
        potential=x[:,3]*x[:,6]*np.clip(1.-x[:,13],0.,1.)/(1.+x[:,14])
        idx=np.argsort(-potential,kind="stable")
    use=set(idx[:LONG].tolist())
    r4,i4=extend(c,route,inc,4)
    saving=0.
    accepted=0
    for i,(k,a,b) in enumerate(edits):
        trial,flow=q.copy(),f.copy()
        if i in use:
            ok,d=attempt_path(trial,flow,k,a,b,c.st,c.costs,r4,i4)
        else:
            ok,d=attempt(trial,flow,k,a,b,c.st,c.costs,route,inc)
        if ok:
            q,f=trial,flow
            saving-=d
            accepted+=1
    assert np.array_equal(q[SL],base[2][SL])
    assert q[T].sum()<=base[2][T].sum()+1.e-7
    return (base[0]-saving,base[1],q,base[3],f,base[5]),dict(accepted=accepted,eligible=len(edits),long=len(use))

if __name__=="__main__":
    if sys.argv[1:]==["train"]:
        train()
    else:
        cfg=torch.load(FILE,weights_only=True)
        model=ranker();model.load_state_dict(cfg["state"]);model.eval()
        main(additional={"route4":lambda c,b,r,i:run(c,b,r,i,4),
            "gate_physics48":lambda c,b,r,i:gate(c,b,r,i,"physics",model,cfg),
            "gate_neural48":lambda c,b,r,i:gate(c,b,r,i,"net",model,cfg)})
