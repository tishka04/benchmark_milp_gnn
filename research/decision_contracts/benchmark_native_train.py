"""Train graph-temporal dispatch on native scenario JSON, without solver labels.

The candidate contract accepts coupled edits only when exact native cost falls.
The solver is isolated in the optional reference command on reserved instances.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.milp.scenario_loader import load_scenario_data
from .benchmark_native_decoder import CHANNELS, D, SL, O, U, N, H, pack, dispatch, as_plan

GROUPS=("low","medium","high")
BASE=Path("outputs/load_shifting_v1")

def split(root=BASE):
    data={"train":[],"validation":[],"test":[]}
    seen=set()
    for g in GROUPS:
        files=list((root/(g+"_criticality_scenarios")).glob("scenario_*.json"))
        cases=[]
        for p in files:
            raw=json.loads(p.read_bytes())
            assert raw["id"] not in seen
            seen.add(raw["id"])
            cases.append((hashlib.sha256(("native-v1-split:"+raw["id"]).encode()).hexdigest(),p))
        ordered=[p for _,p in sorted(cases)]
        if g=="low":
            prior=next(p for p in ordered if p.name=="scenario_00001.json")
            ordered.remove(prior); ordered.insert(0,prior)
        for tag,ps in (("test",ordered[:8]),("validation",ordered[8:16]),("train",ordered[16:80])):
            data[tag].extend((g,p) for p in ps)
    return data

class GraphTime(nn.Module):
    def __init__(self,width=40,guided=False,residual=False):
        super().__init__()
        self.guided=guided
        self.residual=residual
        self.inp=nn.LazyLinear(width)
        self.time=nn.ModuleList(nn.Conv1d(width,width,5,padding=2*d,dilation=d) for d in (1,2,4,8))
        self.mix=nn.ModuleList(nn.Linear(width*3,width) for _ in range(4))
        self.edge=nn.ModuleList(nn.Linear(2,width) for _ in range(4))
        self.norm=nn.ModuleList(nn.LayerNorm(width) for _ in range(4))
        self.head=nn.Linear(width,len(CHANNELS))
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self,x,src,dst,edge):
        h=F.silu(self.inp(x))
        degree=torch.bincount(dst,minlength=len(x)).clamp_min(1)[:,None,None]
        for conv,mix,em,norm in zip(self.time,self.mix,self.edge,self.norm):
            t=conv(h.transpose(1,2)).transpose(1,2)
            message=torch.zeros_like(h).index_add(0,dst,h[src]*torch.sigmoid(em(edge))[:,None,:])/degree
            context=t.mean(dim=1,keepdim=True).expand_as(t)
            h=norm(h+F.silu(mix(torch.cat([t,message,context],dim=-1))))
        return 1.5*torch.tanh(self.head(h))

def baseline_context(c):
    if not hasattr(c,"baseline"):
        c.baseline=dispatch(c,np.zeros((*c.x.shape[:2],len(CHANNELS))))
    return c.baseline

def inputs(c,guided=False,residual=False):
    x=c.x
    if guided:
        _,_,q,_,_,_=baseline_context(c)
        excess=q[O]+q[5]+q[7]
        price=(c.costs[1]-c.st[:,7])/1000.
        context=np.stack([q[SL]/1000.,excess/1000.,q[N]/1000.,q[H]/1000.,
                          np.broadcast_to(price[:,None],q[SL].shape)],axis=-1)
        x=np.concatenate([x,context.astype(np.float32)],axis=-1)
    if residual:
        a,q=physics_anchor(c)
        o=q[2]
        x=np.concatenate([x,a,np.stack([o[SL]/1000.,o[O]/1000.,o[U]],axis=-1).astype(np.float32)],axis=-1)
    return tuple(torch.from_numpy(a) for a in (x,c.src,c.dst,c.edge))

def physics_anchor(c):
    if not hasattr(c,"anchor"):
        b=baseline_context(c)
        y0=np.zeros((*c.x.shape[:2],len(CHANNELS)),dtype=np.float32)
        options=[(y0,b)]+[(y,dispatch(c,y)) for y in physics_candidates(c,y0,b)]
        c.anchor=min(options,key=lambda pair:pair[1][0])
    return c.anchor

def predict(model,c):
    out=model(*inputs(c,model.guided,model.residual))
    if model.residual:
        base=torch.from_numpy(physics_anchor(c)[0])
        delta=torch.where(out.abs()>.025,torch.sign(out)*F.relu(out.abs()-.025),.10*out)
        out=(base+delta).clamp(-1.5,1.5)
    return out

def physics_candidates(c,base,decoded):
    # No oracle: score edits with the same native objective used for random contracts.
    q=decoded[2]
    base0=baseline_context(c)[2]
    thermal=c.st[:,0]>1.e-6
    ue=np.maximum(q[SL],base0[SL])
    candidates=[]
    source=q[SL]+base0[SL]
    # Share deficits with 1-hop neighbors, whose power may be deliverable.
    for j,k in zip(c.src,c.dst):
        ue[k]+=source[j]*.35
    for night in (1,3):
        qg=base.copy()
        cold=np.pad(ue,((0,0),(night,night)),mode="constant")
        need=np.maximum.reduce([cold[:,i:i+ue.shape[1]] for i in range(2*night+1)])
        activate=(need>10)&thermal[:,None]
        qg[:,:,0]=np.where(activate,.95,qg[:,:,0])
        qg[:,:,1]=np.where(activate,.55,qg[:,:,1])
        candidates.append(qg)
    econ=(c.st[:,7]+c.st[:,8]/np.maximum(c.st[:,0]*c.x.shape[1],1.)<min(c.costs[1],-c.costs[2]))&thermal
    qg=base.copy()
    qg[econ,:,0]=.95; qg[econ,:,1]=.55
    candidates.append(qg)
    qg=base.copy()
    qg[:,:,2:4]=0.; qg[:,:,6]=0.
    candidates.append(qg)
    qg=base.copy()
    qg[:,:,4:6]=0.
    candidates.append(qg)
    return candidates

def load(rows):
    return [(g,p,pack(load_scenario_data(p))) for g,p in rows]

def masks(c):
    return c.st[:,[0,0,12,19,9,26,29]]>1e-6

def proposals(c,base,rng,attempts,epoch):
    # Both isolated and joint, smooth multi-hour edits on individual zones
    # or connected neighborhoods. Hard commitment is executed by the decoder.
    nz,nt,ch=base.shape; exists=masks(c)
    z,cidx=np.nonzero(exists)
    clocks=np.arange(nt)
    for _ in range(attempts):
        patch=np.zeros_like(base)
        j, k = (lambda i:(z[i],cidx[i]))(rng.integers(len(z)))
        center=int(rng.integers(nt)); span=int(rng.choice([2,4,7,12,24]))
        curve=np.maximum(0.,1.-np.abs(clocks-center)/span) if span<24 else np.ones(nt)
        amp=float(rng.choice([.2,.45,.8,1.3]))
        patch[j,:,k]=amp*rng.choice([-1.,1.])*curve
        if rng.random()<.30 and k in [2,3,6]:
            curve2=np.maximum(0.,1.-np.abs(clocks-int(rng.integers(nt)))/span)
            patch[j,:,k]-=patch[j,:,k].max(initial=0.)*curve2
        if rng.random()<.38:
            neigh=c.dst[c.src==j]
            other=int(rng.choice(neigh)) if len(neigh) and rng.random()<.5 else j
            options=np.flatnonzero(exists[other])
            if len(options):
                k2=int(rng.choice(options)); patch[other,:,k2]+=amp*rng.choice([-1.,1.])*curve
        yield np.clip(base+patch,-1.5,1.5)
        yield np.clip(base-patch,-1.5,1.5)

def metrics(model,rows,baseline):
    groups={}
    with torch.no_grad():
        for g,p,c in rows:
            pred=predict(model,c).numpy()
            obj,ue,*_=dispatch(c,pred)
            groups.setdefault(g,[]).append(((obj-baseline[str(p)][0])/c.scale,ue))
    return {g:dict(delta=float(np.median(np.asarray(v)[:,0])),ue=float(np.median(np.asarray(v)[:,1]))) for g,v in groups.items()}

def train(args, files):
    torch.manual_seed(args.seed); torch.set_num_threads(1)
    rng=np.random.default_rng(args.seed)
    trainrows=load(files["train"]); val=load(files["validation"])
    m=GraphTime(guided=args.guided,residual=args.residual)
    predict(m,trainrows[0][2])
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.005)
    baselines={str(p):dispatch(c,np.zeros((*c.x.shape[:2],len(CHANNELS))))[:2]
               for _,p,c in trainrows+val}
    best=float("inf")
    history=[]
    # Best contract per training case kept across epochs; no validation or test candidates.
    target={}
    args.out.mkdir(exist_ok=True,parents=True)
    for epoch in range(args.epochs):
        gains=[]
        for i in rng.permutation(len(trainrows)):
            _,p,c=trainrows[i]; active=masks(c)
            if not np.any(active): continue
            y=predict(m,c); pred=y.detach().numpy()
            decoded=dispatch(c,pred)
            obj=decoded[0]; win=pred; win_obj=obj
            old=target.get(str(p))
            if args.residual and old is None:
                anchor, q0 = physics_anchor(c)
                anchor_obj=q0[0]
            else:
                anchor=np.zeros_like(pred) if old is None else old[1]
                anchor_obj=baselines[str(p)][0] if old is None else old[0]
            if anchor_obj<win_obj: win,win_obj=anchor,anchor_obj
            if args.guided:
                for candidate in physics_candidates(c,win,decoded):
                    cost=dispatch(c,candidate)[0]
                    if cost<win_obj-1e-7: win,win_obj=candidate,cost
            for src in (pred,anchor):
                for candidate in proposals(c,src,rng,args.attempts,epoch):
                    cost=dispatch(c,candidate)[0]
                    if cost<win_obj-1e-7: win,win_obj=candidate,cost
            target[str(p)]=(win_obj,win.copy())
            gain=max(0.,(obj-win_obj)/c.scale)
            gains.append(gain)
            if gain<=1e-10: continue
            weight=torch.from_numpy(np.broadcast_to(active[:,None,:],pred.shape).copy())
            yt=torch.from_numpy(win.copy())
            diff=(yt-y.detach()).abs()
            w=weight*(.08+diff.clamp(max=1.)*7.)
            loss=(F.smooth_l1_loss(y,yt,reduction="none",beta=.20)*w).sum()/w.sum().clamp_min(1.)
            if args.guided and bool(active[:,0].any()):
                ta=torch.from_numpy(active[:,0,None])
                a=(yt[:,:,0]>.40).float()
                logits=(y[:,:,0]-.40)*8.
                aux=F.binary_cross_entropy_with_logits(logits,a,reduction="none")
                loss=loss+.15*(aux*ta).sum()/ta.sum().clamp_min(1.)/a.shape[1]
            loss=loss*min(5.,.30+float(np.sqrt(1000.*gain)))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step()
        report=metrics(m,val,baselines)
        score=float(np.mean([v["delta"] for v in report.values()]))
        entry=dict(epoch=epoch+1,validation=report,score=score,contract_gain=float(np.mean(gains)))
        history.append(entry); print(json.dumps(entry),flush=True)
        if score<best:
            best=score
            tmp=args.out/"checkpoint.tmp"
            torch.save(dict(state=m.state_dict(),seed=args.seed,epoch=epoch+1,validation=report,guided=args.guided,residual=args.residual),tmp)
            tmp.replace(args.out/"checkpoint.pt")
    (args.out/"training.json").write_text(json.dumps(history,indent=2),encoding="utf-8")

def references(args, files):
    from pyomo.environ import SolverFactory, value
    from src.milp.model import build_uc_model
    args.out.mkdir(exist_ok=True,parents=True)
    for g,p in files["test"]:
        dest=args.out/(g+"_"+p.stem+"_milp.json")
        if dest.exists(): continue
        d=load_scenario_data(p); m=build_uc_model(d)
        s=SolverFactory("highs")
        s.options["time_limit"]=args.limit; s.options["threads"]=1; s.options["mip_rel_gap"]=0.0001
        t=perf_counter()
        r=s.solve(m,load_solutions=False)
        lb=r.problem.lower_bound
        record=dict(group=g,path=str(p),scenario_id=d.scenario_id,termination=str(r.solver.termination_condition),
                    seconds=perf_counter()-t,lower_bound=float(lb) if lb is not None and np.isfinite(lb) else None)
        if len(r.solution)>0:
            m.solutions.load_from(r)
            record.update(objective=float(value(m.obj)),unserved=float(sum(value(m.unserved[z,t]) for z in m.Z for t in m.T)*d.dt_hours))
        dest.write_text(json.dumps(record,indent=2),encoding="utf-8")
        print(json.dumps(record),flush=True)

def evaluate(args, files):
    from .benchmark_low_transfer import evaluate as check
    torch.set_num_threads(1)
    ck=torch.load(args.out/"checkpoint.pt",weights_only=True)
    model=GraphTime(guided=ck.get("guided",False),residual=ck.get("residual",False))
    model.load_state_dict(ck["state"]); model.eval()
    rows=[]
    for g,p in files["test"]:
        d=load_scenario_data(p); c=pack(d)
        y0=np.zeros((*c.x.shape[:2],len(CHANNELS)))
        with torch.no_grad(): y=predict(model,c).numpy()
        a=dispatch(c,y); b=dispatch(c,y0)
        record=dict(group=g,scenario_id=d.scenario_id,scenario=p.name,zones=len(d.zones),hours=len(d.periods))
        variants=[("learned",a),("decoder_only",b)]
        if model.guided:
            h=min([b]+[dispatch(c,z) for z in physics_candidates(c,y0,b)],key=lambda q:q[0])
            variants.append(("physics_only",h))
        for label,q in variants:
            e=check(d,as_plan(q))
            np.testing.assert_allclose(q[0],e["objective"],atol=1.e-4,rtol=1.e-9)
            assert not e["infeasibilities"],(p,label,e["infeasibilities"][:10])
            record[label]=dict(eur=q[0],ue_mwh=q[1],max_violation=e["max_violation"],
                               constraints=e["checked_constraints"],energy=e["energy"],
                               thermal_on_hours=e["thermal_on_hours"])
        ref=(args.ref_dir or args.out)/(g+"_"+p.stem+"_milp.json")
        if ref.exists():
            r=json.loads(ref.read_text(encoding="utf-8")); assert r["scenario_id"]==d.scenario_id
            record["milp"]=r
            if abs(r.get("objective",0.))>1.e-7:
                for key,_ in variants:
                    record[key]["gap_pct"]=100.*(record[key]["eur"]-r["objective"])/abs(r["objective"])
        rows.append(record); print(json.dumps(record),flush=True)
    (args.out/"evaluation.json").write_text(json.dumps(dict(epoch=ck["epoch"],rows=rows),indent=2),encoding="utf-8")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("train","reference","evaluate","smoke"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=125143)
    p.add_argument("--epochs",type=int,default=22)
    p.add_argument("--attempts",type=int,default=14)
    p.add_argument("--ref-dir",type=Path)
    p.add_argument("--guided",action="store_true")
    p.add_argument("--residual",action="store_true")
    p.add_argument("--limit",type=float,default=30.)
    a=p.parse_args()
    if a.residual: a.guided=True
    files=split()
    if a.mode=="smoke":
        from .benchmark_low_transfer import evaluate as check,native_plan
        for g,p in (files["test"][0],files["test"][8],files["test"][16]):
            d=load_scenario_data(p);c=pack(d); rng=np.random.default_rng(42)
            y=np.zeros((*c.x.shape[:2],len(CHANNELS)))
            for q in (dispatch(c,y),dispatch(c,rng.uniform(-1,1,y.shape))):
                ev=check(d,as_plan(q))
                assert not ev["infeasibilities"], ev["infeasibilities"][:20]
                np.testing.assert_allclose(q[0],ev["objective"],rtol=1e-9,atol=1e-4)
                print(g,p.name,len(d.zones),q[:2],ev["max_violation"])
            if g=="low":
                prior=check(d,native_plan(d,(y[:,:,0],)*3))
                np.testing.assert_allclose(dispatch(c,y)[0],prior["objective"],rtol=1e-9)
    else:
        a.out.mkdir(exist_ok=True,parents=True)
        (a.out/"split.json").write_text(json.dumps({tag:[[g,str(p)] for g,p in rows] for tag,rows in files.items()},indent=2),encoding="utf-8")
        {"train":train,"reference":references,"evaluate":evaluate}[a.mode](a,files)

if __name__=="__main__":
    main()



