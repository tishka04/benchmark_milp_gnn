"""Distill the audited clean-charge teacher into a fixed-budget hour-pair shortlist."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_market_root_preview import plan
from .benchmark_native_clean_charge_shift import move_charge as raw
from .benchmark_native_storage_cancel import room_path, reverse_room, send_path, thermal_room
from .benchmark_native_decoder import (
    C, B, Q, BM, P, PD, PQ, PM, BP, BE, BC, BR, PP, PE, PC, PR,
    T, TF, WW, WI, SW, SO, O,
)
from .benchmark_native_topology_cache import PathCache
from .benchmark_native_signal_portfolio import guard


@njit(cache=True)
def execute(q0, f0, st, par, routes, near, allowed, record):
    q, f = q0.copy(), f0.copy()
    dt, spill, over = par[0], par[4], par[6]
    n, horizon = q[T].shape
    targets = np.zeros(allowed.shape) if record else np.zeros((0,0,0,0))
    eps = .05
    saved, moves, mw_removed, mw_added = 0., 0, 0., 0.
    for z in range(n):
        for kind in range(2):
            if kind == 0:
                ch, dis, soc, mode = C, B, Q, BM
                power, energy, cycle, ret = st[z,BP],st[z,BE],st[z,BC],st[z,BR]
                ec = par[7]
            else:
                ch, dis, soc, mode = P, PD, PQ, PM
                power, energy, cycle, ret = st[z,PP],st[z,PE],st[z,PC],st[z,PR]
                ec = par[9]
            if power < eps or min(ret, ec) <= 0.:
                continue
            # Only replace originally booked charging. Do not shift the same MWh twice.
            booked = q[ch,z].copy()
            for old in range(horizon):
                if booked[old] < eps:
                    continue
                for new in range(horizon):
                    if booked[old] < eps:
                        break
                    if not allowed[z,kind,old,new] or old == new or q[dis,z,new] > 1.e-10:
                        continue
                    ratio = ret**(new-old)
                    if ratio <= 1.e-12:
                        continue
                    limit = min(booked[old], q[ch,z,old], (power-q[ch,z,new])/ratio)
                    if new < old:
                        for h in range(new,old):
                            limit = min(limit,(energy-q[soc,z,h])/(dt*ec*ratio*ret**(h-new)))
                    else:
                        for h in range(old,new):
                            limit = min(limit,q[soc,z,h]/(dt*ec*ret**(h-old)))
                    if limit < eps:
                        continue
                    for j in near[z]:
                        if j < 0 or limit < eps:
                            break
                        fossil_route = routes[j]
                        donor = int(fossil_route[0,0])
                        available = min(limit,thermal_room(q,st,donor,old),
                                        reverse_room(f,fossil_route,old))
                        if available < eps:
                            continue
                        for k in near[z]:
                            if k < 0 or available < eps:
                                break
                            clean_route = routes[k]
                            source = int(clean_route[0,0])
                            for w in (WW,SW,O):
                                reward = st[donor,TF]+cycle*(1-ratio)+ratio*(over if w==O else spill)
                                if reward <= 0.:
                                    continue
                                a = min(available,q[w,source,new]/ratio,
                                        room_path(f,clean_route,new)/ratio)
                                if a < eps:
                                    continue
                                v = a*ratio
                                q[T,donor,old] -= a
                                q[w,source,new] -= v
                                if w==WW:
                                    q[WI,source,new] += v
                                if w==SW:
                                    q[SO,source,new] += v
                                q[ch,z,old] -= a
                                q[ch,z,new] += v
                                q[mode,z,new] = 1.
                                if new < old:
                                    for h in range(new,old):
                                        q[soc,z,h] += dt*ec*v*ret**(h-new)
                                else:
                                    for h in range(old,new):
                                        q[soc,z,h] -= dt*ec*a*ret**(h-old)
                                send_path(f,fossil_route,old,-a)
                                send_path(f,clean_route,new,v)
                                booked[old] -= a
                                limit -= a
                                available -= a
                                saved += dt*reward*a
                                if record:
                                    targets[z,kind,old,new] += dt*reward*a
                                mw_removed += dt*a
                                mw_added += dt*v
                                moves += 1
                                if available < eps:
                                    break
    return q, f, saved, moves, mw_removed, mw_added, targets


@njit(cache=True)
def features(q,f,st,par,rr,ix):
    n,H=q[T].shape
    features=np.zeros((n,2,H,H,12),np.float32)
    present=np.zeros((n,2,H,H),np.bool_)
    physics=np.zeros((n,2,H,H))
    dt,spill,over=par[0],par[4],par[6]
    for z in range(n):
        fossil=np.zeros(H)
        value=np.zeros(H)
        clean=np.zeros(H)
        clean_value=np.zeros(H)
        for k in ix[z]:
            if k<0:
                break
            route=rr[k]
            donor=int(route[0,0])
            for h in range(H):
                a=min(thermal_room(q,st,donor,h),reverse_room(f,route,h))
                if a>.0:
                    fossil[h]+=a
                    value[h]=max(value[h],st[donor,TF])
                room=room_path(f,route,h)
                w=max(0.,q[WW,donor,h])+max(0.,q[SW,donor,h])
                overgen=max(0.,q[O,donor,h])
                clean[h]+=min(room,w+overgen)
                if room>0.:
                    if w>0.:
                        clean_value[h]=max(clean_value[h],spill)
                    if overgen>0.:
                        clean_value[h]=max(clean_value[h],over)
        for kind in range(2):
            if kind==0:
                ch,dis,soc,pow,col,ret=C,B,Q,st[z,BP],st[z,BE],st[z,BR]
                ec,cycle=par[7],st[z,BC]
            else:
                ch,dis,soc,pow,col,ret=P,PD,PQ,st[z,PP],st[z,PE],st[z,PR]
                ec,cycle=par[9],st[z,PC]
            if min(pow,ret,ec)<=0.:
                continue
            for old in range(H):
                if q[ch,z,old]<.05:
                    continue
                for new in range(H):
                    if old==new or q[dis,z,new]>1.e-10:
                        continue
                    ratio=ret**(new-old)
                    if ratio<=1.e-12:
                        continue
                    head=(pow-q[ch,z,new])/ratio
                    stock=1.e12
                    if new<old:
                        for h in range(new,old):
                            stock=min(stock,(col-q[soc,z,h])/(dt*ec*ratio*ret**(h-new)))
                    else:
                        for h in range(old,new):
                            stock=min(stock,q[soc,z,h]/(dt*ec*ret**(h-old)))
                    a=max(0.,min(q[ch,z,old],head,stock,fossil[old],clean[new]/ratio))
                    score=a*dt*max(0.,value[old]+cycle*(1-ratio)+ratio*clean_value[new])
                    v=features[z,kind,old,new]
                    v[0]=np.log1p(q[ch,z,old])
                    v[1]=np.log1p(max(0.,head))
                    v[2]=np.log1p(max(0.,min(stock,4*col/(dt*ec))))
                    v[3]=np.log1p(fossil[old])
                    v[4]=np.log1p(clean[new])
                    v[5]=np.log1p(value[old])
                    v[6]=np.log1p(clean_value[new])
                    v[7]=(new-old)/24.
                    v[8]=np.log1p(score)
                    v[9]=kind
                    v[10]=old/24.
                    v[11]=new/24.
                    present[z,kind,old,new]=True
                    physics[z,kind,old,new]=score
    return features,present,physics


def model():
    return torch.nn.Sequential(torch.nn.Linear(12,32),torch.nn.SiLU(),
                               torch.nn.Linear(32,16),torch.nn.SiLU(),torch.nn.Linear(16,1))


def fit(files, dest):
    xx,yy=[],[]
    for file in files:
        with np.load(file) as s:
            xx.append(s["x"])
            yy.append(s["y"])
    x=np.concatenate(xx)
    y=np.concatenate(yy)
    assert np.count_nonzero(y)>0
    torch.manual_seed(871651)
    avg=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.05)
    xx=torch.tensor((x-avg)/scale)
    yy=torch.tensor(np.log1p(y).astype(np.float32))
    positive=torch.where(yy>0.)[0]
    net=model()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for k in range(400):
        ip=positive[torch.randint(len(positive),(128,))]
        ib=torch.randint(len(xx),(896,))
        ix=torch.cat((ip,ib))
        loss=torch.nn.functional.smooth_l1_loss(net(xx[ix]).flatten(),yy[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
    out=dict(weights=net.state_dict(),avg=torch.tensor(avg),scale=torch.tensor(scale),
             n=len(y),positive=int(np.count_nonzero(y)),train_files=len(files))
    torch.save(out,dest)
    print("fit",out["n"],out["positive"],flush=True)


def validate(q,values,data,c,model_audit,seconds):
    x,f,delta,*_=values
    out=(q[0]-delta,q[1],x,q[3],f,q[5])
    assert guard(c,q,out,True)
    assert np.array_equal(x[[B,PD]],q[2][[B,PD]])
    assert np.array_equal(x[[Q,PQ],:,-1],q[2][[Q,PQ],:,-1])
    return b.validate(data,c,out,model_audit,seconds)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("train","dev","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    opt.out.joinpath("teacher").mkdir(exist_ok=True)
    opt.out.joinpath("evaluation").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    tr=json.loads(opt.train.read_bytes())["test"]
    dev=json.loads(opt.dev.read_bytes())["test"]
    assert not {r["scenario_id"] for r in tr} & {r["scenario_id"] for r in dev}
    files=[]
    for i,r in enumerate(tr):
        dst=opt.out/"teacher"/(r["scenario_id"]+".npz")
        files.append(dst)
        if dst.exists():
            continue
        data,c,q=plan(net,recipes,rank,ck,r,"control")
        rr,ix=PathCache()(c,8)
        inp=(q[2],q[4],c.st,c.costs,rr,ix)
        feats,mask,_=features(*inp)
        # Exact chronological teacher only during training and as evaluation reference.
        allow=np.ones(mask.shape,dtype=bool)
        trace=execute(*inp,allow,True)
        orig=raw(*inp)
        assert all(np.array_equal(a,b) for a,b in zip(trace[:-1],orig))
        assert not np.any((trace[-1]>0.) & ~mask)
        validate(q,trace,data,c,b.d.build_uc_model(data),0.)
        tmp=dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,x=feats[mask],y=trace[-1][mask])
        tmp.replace(dst)
        print("teacher",i+1,len(feats[mask]),np.count_nonzero(trace[-1]),flush=True)
    saved=opt.out/"student.pt"
    if not saved.exists():
        fit(files,saved)
    weights=torch.load(saved,weights_only=True)
    student=model()
    student.load_state_dict(weights["weights"])
    student.eval()
    rows=[]
    for i,r in enumerate(dev):
        dst=opt.out/"evaluation"/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=plan(net,recipes,rank,ck,r,"control")
            audit=b.d.build_uc_model(data)
            row=dict(r,base=b.validate(data,c,q,audit,0.))
            def predict(arm):
                t=perf_counter()
                rr,ix=PathCache()(c,8)
                inp=(q[2],q[4],c.st,c.costs,rr,ix)
                if arm=="teacher":
                    out=raw(*inp)
                else:
                    x,m,p=features(*inp)
                    if arm=="student":
                        with torch.inference_mode():
                            v=student((torch.from_numpy(x[m])-weights["avg"])/weights["scale"]).flatten().numpy()
                    else:
                        v=p[m]
                    selected=np.zeros(len(v),dtype=bool)
                    selected[np.argsort(-v,kind="stable")[:64]]=True
                    m.flat[np.flatnonzero(m)]=selected
                    # Decode only nominated pairs. No full chronological teacher at inference.
                    out=execute(*inp,m,False)
                return out,perf_counter()-t
            for arm in ("teacher","physics","student"):
                predict(arm)
            speed={a:[] for a in ("teacher","physics","student")}
            for rep in range(3):
                order=("teacher","physics","student")
                for arm in order[rep:]+order[:rep]:
                    out,secs=predict(arm)
                    speed[arm].append(secs)
                    row[arm]=validate(q,out,data,c,audit,secs)
            for arm in speed:
                row[arm]["seconds"]=median(speed[arm])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print("development",i+1,[round(row[a]["eur"]-row["base"]["eur"]) for a in ("teacher","physics","student")],flush=True)
    summary=dict(n=len(rows),train=weights["n"],positive=weights["positive"])
    for a,c0 in (("teacher","base"),("physics","base"),("student","base"),("student","physics"),("student","teacher")):
        d=summary[f"{a}_vs_{c0}"]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[a][k]-r[c0][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.9)),total=float(z.sum()),
                      lower=int(sum(z< -1.e-6)),higher=int(sum(z>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
