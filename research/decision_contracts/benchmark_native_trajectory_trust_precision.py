"""Echo complete audited storage and thermal trajectories before proposal search."""
from contextlib import contextmanager
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_coverage_echo as e
from .benchmark_native_decoder import T,U,C,B,P,PD,Q,PQ,SL,BP,PP,TC
from .benchmark_native_water_dr_end_to_end import reroute
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_reclear_budget import reclear

m=e.m
EPS=1.e-7

@contextmanager
def echo(source,arm):
    original=m.a.d.base
    stats=[0,0]
    def inject(net,r):
        data,c,q,y,tr=original(net,r)
        z=np.asarray(y,dtype=np.float64).copy()
        goal=source[2]
        # Select one connected root branch by simultaneous trajectory changes.
        # Fractional modes interpolate two feasible storage requests and leave
        # thermal on/off logits untouched; joint_branch echoes the whole branch.
        topology=c.topology
        root=int(topology[-1,0])
        parent={int(v):int(p) for v,p,*_ in topology}
        branch={}
        for u in range(len(c.st)):
            v=u
            while parent[v]>=0 and parent[v]!=root:v=parent[v]
            branch[u]=v
        diff_store=np.abs(goal[C]-goal[B]-q[2][C]+q[2][B])+np.abs(goal[P]-goal[PD]-q[2][P]+q[2][PD])
        diff_therm=np.abs(goal[T]-q[2][T])
        score=(diff_store+diff_therm).sum(1)
        totals={}
        for u,v in branch.items():
            if v!=root:totals[v]=totals.get(v,0.)+score[u]
        sel=max(totals,key=totals.get) if totals else root
        mask=np.array([branch[u]==sel for u in range(len(c.st))])
        thermal=c.st[:,TC]>1.e-6
        if arm!="fractional_grid":thermal &= mask
        fraction=.35 if arm.startswith("fractional") else 1.
        if arm=="joint_branch":
            z[thermal,:,0]=np.where(goal[U,thermal]>.5,2.,-2.)
        request=goal[T,thermal]/c.st[thermal,TC,None]-.70
        z[thermal,:,1]=(1.-fraction)*z[thermal,:,1]+fraction*request
        stats[0]=int(np.sum((goal[U,thermal]>.5)!=(q[2][U,thermal]>.5))) if arm=="joint_branch" else 0
        for action,charge,discharge,power in ((2,C,B,BP),(3,P,PD,PP)):
            active=c.st[:,power]>1.e-6
            if arm!="fractional_grid":active &= mask
            request=goal[charge,active]-goal[discharge,active]
            actual=q[2][charge,active]-q[2][discharge,active]
            z[active,:,action]=((1.-fraction)*actual+fraction*request)/c.st[active,power,None]
            stats[1]+=int(np.count_nonzero(np.abs(request-actual)>1.e-6))
        return data,c,m.a.d.dispatch(c,z),z,tr
    m.a.d.base=inject
    try:yield stats
    finally:m.a.d.base=original

def tail(data,c,q):
    route=m.prepare(c,14)
    hydro,*_=reroute(c,q,("thermal",),route)
    dr,*_=reroute(c,q,("cancel_screened","thermal"),route)
    b=m.a.verify(data,c,hydro); d=m.a.verify(data,c,dr)
    if d["eur"]<b["eur"]-EPS and d["direct_co2_t"]<=b["direct_co2_t"]+EPS and np.array_equal(dr[2][SL],hydro[2][SL]):
        hydro=dr
    p,*_=apply_tree(c,hydro,False)
    p,*_=reclear(c,p,"alternate")
    return p,m.a.verify(data,c,p)

def allowed(mv,base,p,q):
    return (mv["eur"]<base["eur"]-EPS and mv["direct_co2_t"]<=base["direct_co2_t"]+EPS
            and np.all(p[2][SL]<=q[2][SL]+1.e-7))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[x["scenario_id"] for x in cohort],
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("fractional_grid","fractional_branch","joint_branch")
    for i,it in enumerate(cohort):
        record=opt.out/(it["scenario_id"]+".json")
        if record.exists():rows.append(json.loads(record.read_bytes()));continue
        row={};times={a:[] for a in ("base",)+arms}
        r=dict(file=it["path"],uuid=it["scenario_id"])
        for rep in range(3):
            t=perf_counter()
            data,c,_,raw,_,_=e.replay(net,recipes,rank,ck,r,[])
            base,bm=tail(data,c,raw)
            times["base"].append(perf_counter()-t)
            row["base"]=dict(bm,accepted=0,thermal_edits=0,storage_edits=0)
            k=(i+rep)%len(arms)
            for a in arms[k:]+arms[:k]:
                t=perf_counter()
                with echo(base,a) as edits:
                    data2,c2,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
                assert tuple(data.zones)==tuple(data2.zones)
                p,mv=tail(data2,c2,q)
                stock=float(np.max(np.abs(p[2][[Q,PQ],:,-1]-base[2][[Q,PQ],:,-1])))
                accept=allowed(mv,bm,p,base) and stock<1.e-6
                times[a].append(times["base"][-1]+perf_counter()-t)
                row[a]=dict(mv if accept else bm,accepted=int(accept),raw_eur=mv["eur"]-bm["eur"], raw_co2=mv["direct_co2_t"]-bm["direct_co2_t"], raw_ens=mv["ens"]-bm["ens"],
                    service_cells_worse=int(np.count_nonzero(p[2][SL]>base[2][SL]+1.e-7)),
                    thermal_edits=edits[0],storage_edits=edits[1],stock_change=stock)
        for a,times_a in times.items():row[a]["seconds"]=median(times_a[1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,[(a,round(row[a]["raw_eur"]),row[a]["accepted"],row[a]["thermal_edits"],row[a]["storage_edits"]) for a in arms],flush=True)
    summary=dict(n=len(rows))
    for a,b in tuple((a,"base") for a in arms)+(("joint_branch","fractional_branch"),("fractional_branch","fractional_grid")):
        z=summary[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","accepted","thermal_edits","storage_edits"):
            d=np.array([r[a][k]-r[b][k] for r in rows])
            z[k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
                lower=int((d< -1.e-6).sum()),higher=int((d>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
