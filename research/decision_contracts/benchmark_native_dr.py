"""Native demand deferral and full rebound behind congested cuts (solver free)."""
import numpy as np
from numba import njit
from .benchmark_native_decoder import DS, DX, DB, DA, SL, O, WI, WW, SO, SW, DM, DR, U
from .benchmark_native_storage import route_room, send

@njit(cache=True)
def move(q0, f0, blocks0, st, dyn, par, block_caps, block_prices, route, incoming, max_delay=0):
    q,f,blocks=q0.copy(),f0.copy(),blocks0.copy()
    dt,voll,spill,over=par[0],par[3],par[4],par[6]
    active=q[DA].sum(axis=1)
    nt=q.shape[2]
    saved=0.
    shifted=0.
    by_price=np.argsort(block_prices)
    for t in range(nt-1):
        for di in range(len(route)):
            j,k=int(route[di,0]),int(route[di,1])
            if q[SL,k,t]<.05 or q[DX,j,t]>1e-9:
                continue
            if q[DA,j,t]<.5 and active[j]>=st[j,DM]-1e-9:
                continue
            cap=dyn[j,t,5]
            ramp=st[j,DR]
            if t>0: cap=min(cap,q[DS,j,t-1]+ramp)
            cap=min(cap,q[DS,j,t+1]+ramp)
            remaining=min(cap-q[DS,j,t],q[SL,k,t],route_room(f,route[di],t))
            for late in range(t+1,min(nt,t+max_delay+1) if max_delay>0 else nt):
                minimum=.05 if q[DA,j,t]>.5 else .1
                if remaining<minimum:
                    break
                if q[DA,j,late]>.5:
                    continue
                recovery=max(0.,dyn[j,late,5]*par[11]-q[DX,j,late])
                if recovery<minimum:
                    continue
                for n in range(incoming.shape[1]):
                    ci=incoming[j,n]
                    if ci<0:
                        break
                    a=int(route[ci,0])
                    for curtail in (O,WW,SW):
                        for b in by_price:
                            minimum=.05 if q[DA,j,t]>.5 else .1
                            room=min(remaining,recovery,q[curtail,a,late],route_room(f,route[ci],late),
                                     block_caps[j,t,b]-blocks[j,t,b])
                            merit=voll-block_prices[b]+(over if curtail==O else spill)
                            if room<minimum or merit<=0.:
                                continue
                            if q[DA,j,t]<.5:
                                q[DA,j,t]=1.
                                active[j]+=1.
                            blocks[j,t,b]+=room
                            q[DS,j,t]+=room
                            q[DX,j,late]+=room
                            q[SL,k,t]=max(0.,q[SL,k,t]-room)
                            q[curtail,a,late]-=room
                            if curtail==WW: q[WI,a,late]+=room
                            if curtail==SW: q[SO,a,late]+=room
                            for h in range(t,late):q[DB,j,h]+=dt*room
                            send(f,route[di],t,room)
                            send(f,route[ci],late,room)
                            saved+=dt*merit*room
                            shifted+=dt*room
                            recovery-=room
                            remaining-=room
                        if remaining<.05 or recovery<.05:
                            break
                    if remaining<.05 or recovery<.05:
                        break
    return q,f,blocks,saved,shifted

def apply(c, base, route, incoming, max_delay=0):
    q,f,b,s,shift=move(base[2],base[4],base[3],c.st,c.dyn,c.costs,c.block,c.dr_cost,route,incoming,max_delay)
    assert np.array_equal(q[U],base[2][U]) and np.all(q[SL]<=base[2][SL]+1e-7)
    np.testing.assert_array_equal(q[DB,:,-1],base[2][DB,:,-1])
    return (base[0]-s,q[SL].sum()*c.costs[0],q,b,f,base[5]),float(shift)

def main():
    import argparse,json
    from pathlib import Path
    from time import perf_counter
    import torch
    from torch import nn
    from .benchmark_native_carbon import variant, dist
    from .benchmark_native_coordinate import anchor, paths
    from .benchmark_native_coordinate_fast import apply as redispatch
    from .benchmark_native_hydro import OUT as HYDRO, move as hydro_move
    from .benchmark_native_service import audit_physical
    from .benchmark_native_storage import ROOT, metrics

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("dev","test"))
    parser.add_argument("--limit",type=int)
    parser.add_argument("--max-delay",type=int,default=0,help="Limit in steps for all new deferral-recovery pairs; 0 means no extra cap.")
    args=parser.parse_args()
    if args.max_delay<0: parser.error("max delay must be nonnegative")
    o=ROOT/"native_dr_v1"
    o.mkdir(exist_ok=True,parents=True)
    file=o/"cohort.json"
    if not file.exists():
        p=json.loads((HYDRO/"cohort.json").read_bytes())
        q=json.loads((ROOT/"native_border_v1/cohort.json").read_bytes())
        assert not (ROOT/"native_border_v1/test.json").exists(), "Do not reuse a measured holdout"
        m=dict(dev=p["test"],test=q["test"])
        file.write_text(json.dumps(m,indent=2),encoding="utf-8")
    cohort=json.loads(file.read_bytes())
    torch.set_num_threads(1)
    cfg=torch.load(ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]

    def incoming(c,route):
        ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
        adj=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
        for i,k in enumerate(ids):adj[i,:len(k)]=k
        return adj

    def max_late(c,q):
        # Cumulative older deferrals not recovered by deadline (all plans).
        f=q[2]
        n=q[2].shape[2]
        dd=np.cumsum(f[DS],axis=1)*c.costs[0]
        rr=np.cumsum(f[DX],axis=1)*c.costs[0]
        return {str(L):float(max(0.,np.max(dd[:,:-L]-rr[:,L:]))) if L<n else 0. for L in (2,4,8)}

    def evaluate(row,audit,reverse):
        t=perf_counter()
        d,c,_,b=anchor(net,Path(row["path"]))
        assert d.scenario_id==row["scenario_id"]
        route=paths(c)
        adj=incoming(c,route)
        base=min((redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
        base=variant(c,base,route,adj,False)[0]
        base=variant(c,base,route,adj,True)[0]
        f,flow,s,_,_=hydro_move(base[2],base[4],c.st,c.costs,route,False)
        base=(base[0]-s,f[SL].sum()*c.costs[0],f,base[3],flow,base[5])
        before=perf_counter()-t
        row=dict(row,control=dict(metrics(c,base,before),overdue_mwh=max_late(c,base)))
        if audit:row["control"]["audit"]=audit_physical(d,base)
        arms=("local","coupled")
        for arm in (arms[::-1] if reverse else arms):
            t=perf_counter()
            rr=route if arm=="coupled" else route[route[:,2]<0.]
            aa=adj if arm=="coupled" else incoming(c,rr)
            q,shifted=apply(c,base,rr,aa,args.max_delay)
            added=perf_counter()-t
            row[arm]=dict(metrics(c,q,before+added),shifted_mwh=shifted,overdue_mwh=max_late(c,q),audit=audit_physical(d,q) if audit else None)
        return row

    evaluate(cohort["dev"][0],False,False)
    rows=[]
    for i,r in enumerate(cohort[args.phase][:args.limit]):
        row=evaluate(r,True,bool(i%2))
        rows.append(row)
        print(i+1,r["scenario_id"],*(round(row[k]["ens"],1) for k in ("control","local","coupled")),flush=True)
    keys=("eur","eur_excl_ens","ens","direct_co2_t","seconds")
    arms=("control","local","coupled")
    out=dict(n=len(rows),arms={k:{v:dist([r[k][v] for r in rows]) for v in keys} for k in arms},paired={})
    for k in arms[1:]:
        out["paired"][k]={v:dist([r[k][v]-r["control"][v] for r in rows]) for v in keys}
        out["paired"][k]["wins_ens"]=sum(r[k]["ens"]<r["control"]["ens"]-1e-7 for r in rows)
        out["paired"][k]["max_violation"]=max(r[k]["audit"] for r in rows)
    out["spatial_vs_local"]={v:dist([r["coupled"][v]-r["local"][v] for r in rows]) for v in keys}
    out["overdue_any_zone_hour"]={arm:{str(L):sum(r[arm]["overdue_mwh"][str(L)]>1e-7 for r in rows) for L in (2,4,8)} for arm in arms}
    suffix=(f"_delay{args.max_delay}" if args.max_delay else "")+("_smoke" if args.limit else "")
    (o/(args.phase+suffix+".json")).write_text(json.dumps(dict(summary=out,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":main()

