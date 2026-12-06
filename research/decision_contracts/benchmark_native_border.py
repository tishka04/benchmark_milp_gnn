"""Native radial border-to-load pass; no solver and no generation change."""
import numpy as np
from numba import njit
from .benchmark_native_decoder import SL,U

@njit(cache=True)
def route_border(q0,f0,market0,topology,par,import_max):
    q,f,market=q0.copy(),f0.copy(),market0.copy()
    # topology is in leaves-to-root order; sg maps child-to-parent to line sign.
    need=np.zeros(len(topology))
    budget=np.zeros(len(topology))
    remaining=np.zeros(len(topology))
    dt,price,voll=par[0],par[1],par[3]
    assert abs(price+par[2])<1e-8
    if price>=voll:
        return q,f,market,0.
    served=0.
    for t in range(q.shape[2]):
        need[:]=q[SL,:,t]
        budget[:]=0.
        remaining[:]=0.
        for j,k,l,sg,cap in topology:
            j,k,l=int(j),int(k),int(l)
            if l>=0:
                need[j]=min(need[j],max(0.,cap+sg*f[l,t]))
                need[k]+=need[j]
            else:
                net=market[0,t]-market[1,t]
                increment=min(need[j],max(0.,import_max-net))
                budget[j]=increment
                newnet=net+increment
                market[0,t]=max(0.,newnet)
                market[1,t]=max(0.,-newnet)
                if net != newnet:
                    market[2,t]=newnet>0.
                served+=increment
        for i in range(len(topology)-1,-1,-1):
            j,k,l,sg,_=topology[i]
            j,k,l=int(j),int(k),int(l)
            if l>=0:
                room=min(need[j],remaining[k])
                remaining[k]-=room
                budget[j]=room
                f[l,t]-=sg*room
            local=min(q[SL,j,t],budget[j])
            q[SL,j,t]-=local
            remaining[j]=budget[j]-local
    return q,f,market,dt*(voll-price)*served

def apply(c, base, enable_imports=False):
    # Pure redirection cancels exports but never adds gross imported energy.
    # In hours that already import, import_max=0 implies no update that hour.
    q,f,m,s=route_border(base[2],base[4],base[5],c.topology,c.costs,
                           c.costs[12] if enable_imports else 0.)
    assert np.array_equal(q[U],base[2][U]) and np.all(q[SL]<=base[2][SL]+1e-8)
    if not enable_imports:
        assert np.all(m[0]<=base[5][0]+1e-8)
    return (base[0]-s,q[SL].sum()*c.costs[0],q,base[3],f,m)

def main():
    import argparse,json
    from pathlib import Path
    from time import perf_counter
    import torch
    from torch import nn
    from .benchmark_native_carbon import OUT as CARBON,variant,dist
    from .benchmark_native_storage import ROOT, OUT as STORAGE, metrics
    from .benchmark_native_coordinate import anchor, paths
    from .benchmark_native_coordinate_fast import apply as redispatch
    from .benchmark_native_coordinate_cohort import make
    from .benchmark_native_service import audit_physical

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","dev","test"))
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    o=ROOT/"native_border_v1"
    o.mkdir(exist_ok=True,parents=True)
    file=o/"cohort.json"
    if not file.exists():
        p=json.loads((STORAGE/"cohort.json").read_bytes())
        q=json.loads((CARBON/"cohort.json").read_bytes())
        seen=p["dev"]+p["test"]+q["test"]
        m=make(exclude={r["scenario_id"] for r in seen},namespace="native-border-v1:")
        m["dev"]=q["test"]
        file.write_text(json.dumps(m,indent=2),encoding="utf-8")
    if args.phase=="freeze": return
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
        before=perf_counter()-t
        row=dict(row,control=metrics(c,base,before))
        if audit:row["control"]["audit"]=audit_physical(d,base)
        arms=(("export_only",False),("allow_imports",True))
        for name,imports in (arms[::-1] if reverse else arms):
            t=perf_counter()
            q=apply(c,base,imports)
            added=perf_counter()-t
            row[name]=dict(metrics(c,q,before+added),audit=audit_physical(d,q) if audit else None)
        return row

    evaluate(cohort["dev"][0],False,False)  # prime compiled kernels only
    rows=[]
    for i,r in enumerate(cohort[args.phase][:args.limit]):
        row=evaluate(r,True,bool(i%2))
        rows.append(row)
        print(i+1,r["scenario_id"],*(round(row[k]["ens"],1) for k in ("control","export_only","allow_imports")),flush=True)
    keys=("eur","eur_excl_ens","ens","direct_co2_t","gross_imports","gross_exports","seconds")
    arms=("control","export_only","allow_imports")
    out=dict(n=len(rows),arms={k:{v:dist([r[k][v] for r in rows]) for v in keys} for k in arms},paired={})
    for k in arms[1:]:
        out["paired"][k]={v:dist([r[k][v]-r["control"][v] for r in rows]) for v in keys}
        out["paired"][k]["wins_ens"]=sum(r[k]["ens"]<r["control"]["ens"]-1e-7 for r in rows)
        out["paired"][k]["max_violation"]=max(r[k]["audit"] for r in rows)
    (o/(args.phase+("_smoke" if args.limit else "")+".json")).write_text(json.dumps(dict(summary=out,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2),flush=True)

if __name__=="__main__":main()
