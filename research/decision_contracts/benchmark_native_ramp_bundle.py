"""Coordinated fixed-commitment ramp reductions paid by renewable/surplus supply."""
import numpy as np
from numba import njit
from .benchmark_native_decoder import T,U,V,SO,SW,WI,WW,O,SL,TF,TM,TR,TS,TD,TP,TU
from .benchmark_native_storage import route_room, send

@njit(cache=True)
def slack(q,st,k,t):
    p=q[T,k,t]
    u=q[U,k,t]
    v=q[V,k,t]
    old=st[k,TP] if t==0 else q[T,k,t-1]
    uold=st[k,TU] if t==0 else q[U,k,t-1]
    w=uold-u+v
    up=st[k,TR]*uold+st[k,TS]*v
    down=st[k,TR]*u+st[k,TD]*w
    return max(0.,up-(p-old)),max(0.,down-(old-p))

@njit(cache=True)
def bundles(q0,f0,st,par,route,multi):
    q,f=q0.copy(),f0.copy()
    nt=q.shape[2]
    n=q.shape[1]
    dt,spill,over=par[0],par[4],par[6]
    upper=np.empty((n,nt))
    lower=np.empty((n,nt))
    room=np.empty(nt)
    left=np.empty(nt)
    allowed=np.empty(nt)
    paid=0.
    mwh=0.
    shifts=0
    multi_steps=0
    # Matched budget of at most 64 accepted coordinated actions.
    for _ in range(64):
        for k in range(n):
            for t in range(nt):
                upper[k,t],lower[k,t]=slack(q,st,k,t)
        best=0.
        ix=-1
        height=0.
        center=-1
        for i in range(len(route)):
            j,k=int(route[i,0]),int(route[i,1])
            if st[k,TF]<=0.:
                continue
            for t in range(nt):
                room[t]=max(0.,min(q[T,k,t]-q[U,k,t]*st[k,TM],
                                    q[O,j,t]+q[WW,j,t]+q[SW,j,t],route_room(f,route[i],t)))
            for t in range(nt):
                peak=room[t]
                if peak<.05:
                    continue
                if multi:
                    # For a target height h, the required reduction at any
                    # other hour is max(0,h-cumulative applicable ramp slack).
                    left[t]=0.
                    for h in range(t-1,-1,-1):left[h]=left[h+1]+lower[k,h+1]
                    for h in range(t+1,nt):left[h]=left[h-1]+upper[k,h]
                    for h in range(nt):peak=min(peak,room[h]+left[h])
                    peak=min(peak,left[0]+lower[k,0])  # immutable initial output
                else:
                    peak=min(peak,lower[k,t])
                    if t+1<nt:peak=min(peak,upper[k,t+1])
                if peak<.05:
                    continue
                benefit=0.
                for h in range(nt):
                    x=max(0.,peak-left[h]) if multi else (peak if h==t else 0.)
                    ox=min(x,q[O,j,h])
                    benefit+=x*(st[k,TF]+spill)+ox*(over-spill)
                if benefit>best:
                    best,ix,center,height=benefit,i,t,peak
                    for h in range(nt):
                        allowed[h]=max(0.,peak-left[h]) if multi else (peak if h==t else 0.)
        if ix<0:
            break
        j,k=int(route[ix,0]),int(route[ix,1])
        changed=0
        for h in range(nt):
            x=allowed[h]
            if x<=1.e-10:
                continue
            a=min(x,q[O,j,h])
            b=min(x-a,q[WW,j,h])
            c=max(0.,x-a-b)
            q[O,j,h]-=a
            q[WW,j,h]-=b
            q[WI,j,h]+=b
            q[SW,j,h]-=c
            q[SO,j,h]+=c
            q[T,k,h]-=x
            send(f,route[ix],h,x)
            changed+=1
            mwh+=dt*x
        paid+=dt*best
        shifts+=1
        multi_steps+=int(changed>1)
    return q,f,paid,mwh,shifts,multi_steps

def apply(c, base, route, multi):
    q,f,s,energy,count,joint=bundles(base[2],base[4],c.st,c.costs,route,multi)
    assert np.array_equal(q[U],base[2][U]) and np.array_equal(q[SL],base[2][SL])
    return (base[0]-s,base[1],q,base[3],f,base[5]),dict(displaced_mwh=float(energy),moves=int(count),joint=int(joint))

def main():
    import argparse,json
    from pathlib import Path
    from time import perf_counter
    import torch
    from torch import nn
    from .benchmark_native_carbon import OUT as CARBON, variant, dist
    from .benchmark_native_coordinate import anchor, paths
    from .benchmark_native_coordinate_fast import apply as redispatch
    from .benchmark_native_coordinate_cohort import make
    from .benchmark_native_hydro import OUT as HYDRO, move as hydro_move
    from .benchmark_native_service import audit_physical
    from .benchmark_native_storage import ROOT, OUT as STORAGE, metrics

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("dev","test"))
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    o=ROOT/"native_ramp_v1"
    o.mkdir(exist_ok=True,parents=True)
    file=o/"cohort.json"
    if not file.exists():
        p=json.loads((STORAGE/"cohort.json").read_bytes())
        q=json.loads((CARBON/"cohort.json").read_bytes())
        h=json.loads((HYDRO/"cohort.json").read_bytes())
        b=json.loads((ROOT/"native_border_v1/cohort.json").read_bytes())
        seen=p["dev"]+p["test"]+q["test"]+h["test"]+b["test"]
        m=make(exclude={r["scenario_id"] for r in seen},namespace="native-ramp-v1:")
        m["dev"]=h["test"]
        file.write_text(json.dumps(m,indent=2),encoding="utf-8")
    cohort=json.loads(file.read_bytes())
    torch.set_num_threads(1)
    cfg=torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]

    def evaluate(row,audit,reverse):
        t=perf_counter()
        d,c,_,b=anchor(net,Path(row["path"]))
        assert d.scenario_id==row["scenario_id"]
        route=paths(c)
        ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
        adj=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
        for i,k in enumerate(ids):adj[i,:len(k)]=k
        base=min((redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
        base=variant(c,base,route,adj,False)[0]
        base=variant(c,base,route,adj,True)[0]
        f,flow,s,_,_=hydro_move(base[2],base[4],c.st,c.costs,route,False)
        base=(base[0]-s,f[SL].sum()*c.costs[0],f,base[3],flow,base[5])
        before=perf_counter()-t
        row=dict(row,control=metrics(c,base,before))
        if audit:row["control"]["audit"]=audit_physical(d,base)
        arms=("single","bundled")
        for arm in (arms[::-1] if reverse else arms):
            t=perf_counter()
            q,stat=apply(c,base,route,arm=="bundled")
            added=perf_counter()-t
            row[arm]=dict(metrics(c,q,before+added),**stat,audit=audit_physical(d,q) if audit else None)
        return row

    evaluate(cohort["dev"][0],False,False)
    rows=[]
    for i,r in enumerate(cohort[args.phase][:args.limit]):
        row=evaluate(r,True,bool(i%2))
        rows.append(row)
        print(i+1,r["scenario_id"],row["single"]["displaced_mwh"],row["bundled"]["displaced_mwh"],row["bundled"]["joint"],flush=True)
    keys=("eur","eur_excl_ens","ens","direct_co2_t","seconds")
    arms=("control","single","bundled")
    out=dict(n=len(rows),arms={k:{v:dist([r[k][v] for r in rows]) for v in keys} for k in arms},paired={})
    for k in arms[1:]:
        out["paired"][k]={v:dist([r[k][v]-r["control"][v] for r in rows]) for v in keys}
        out["paired"][k]["wins_cost"]=sum(r[k]["eur"]<r["control"]["eur"]-1e-5 for r in rows)
        out["paired"][k]["max_violation"]=max(r[k]["audit"] for r in rows)
    out["multi_vs_single"]={v:dist([r["bundled"][v]-r["single"][v] for r in rows]) for v in keys}
    out["bundled_joint_cases"]=sum(r["bundled"]["joint"]>0 for r in rows)
    (o/(args.phase+("_smoke" if args.limit else "")+".json")).write_text(json.dumps(dict(summary=out,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":main()
