"""Offline case-paired balance of non-market thermal differences; no model inputs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
import torch

from .benchmark_native_stacked_final_gate import a, prefixes, finish
from .benchmark_native_thermal_floor import floor
from .benchmark_native_decoder import SL, T, as_plan
from .forensic_native_final_guard_archive import campaign, record, PHYSICS

from numba import njit

SOURCES=("thermal_nonroot","thermal_market_zone","nuclear","vre","hydro",
         "storage","demand_response","less_disposal","unserved","market_net_import")
THERMAL,ROOT_FUEL=0,1


@njit(cache=True)
def route_difference(terms,edges,flow,target):
    # Proportional sharing of signed balance changes, not physical tracing.
    n,nh,k=terms.shape
    p=np.zeros(k); local=np.zeros(k)
    for h in range(nh):
        indegree=np.zeros(n,np.int64)
        amount=np.zeros((n,n))
        incoming=np.zeros((n,k))
        for z,par,line,sg,cap in edges:
            z,par,line=int(z),int(par),int(line)
            if par<0:continue
            d=sg*flow[line,h]
            if d>1.e-7:
                indegree[par]+=1;amount[z,par]=d
            elif d< -1.e-7:
                indegree[z]+=1;amount[par,z]=-d
        queue=np.empty(n,np.int64)
        tail=0
        for z in range(n):
            if indegree[z]==0:
                queue[tail]=z;tail+=1
        i=0
        while i<tail:
            z=queue[i];i+=1
            added=np.maximum(terms[z,h],0.)
            pool=incoming[z]+added
            total=pool.sum()
            demand=np.maximum(-terms[z,h],0.).sum()
            assert abs(total-demand-amount[z].sum())<1.e-3
            if target[z,h]>1.e-8 and total>1.e-8:
                p+=pool*(target[z,h]/total)
                local+=added*(target[z,h]/total)
            for dst in range(n):
                vol=amount[z,dst]
                if vol<=1.e-9:continue
                if total>1.e-9:
                    incoming[dst]+=pool*(vol/total)
                indegree[dst]-=1
                if indegree[dst]==0:
                    queue[tail]=dst;tail+=1
        assert tail==n
    return p,local


def source_trace(c,live,ref,target,dt):
    def d(k):
        return np.asarray(ref[k])-live[k]
    root=int(c.topology[-1,0])
    fuel=d("p_thermal")
    root_fuel=np.zeros_like(fuel)
    root_fuel[root]=fuel[root]
    external=np.zeros_like(fuel)
    external[root]=d("net_import")-d("net_export")
    terms=np.stack((fuel-root_fuel,root_fuel,d("p_nuclear"),d("p_wind")+d("p_solar"),
        d("h_release"),d("b_discharge")+d("pumped_discharge")-d("b_charge")-d("pumped_charge"),
        d("dr_shed")-d("dr_recover"),-d("overgen_spill"),d("unserved"),external),axis=-1)
    p,l=route_difference(terms,c.topology,d("flow"),target)
    assert abs(p.sum()-target.sum())<.003
    return dict(zip(SOURCES,(p*dt).tolist())),dict(zip(SOURCES,(l*dt).tolist()))

FAMILIES = ("high_criticality_scenarios", "persona_mathematician_scenarios")


def isolate(case, choice, ref, dt):
    live=as_plan(choice)
    th=live["p_thermal"]
    root=int(case.topology[-1,0])
    diff=th-np.asarray(ref["p_thermal"])
    excess=diff > 1.e-5
    excess[root]=False
    all_nonroot=np.ones_like(excess)
    all_nonroot[root]=False
    nonroot=diff[all_nonroot]
    minimum=floor(case,choice[2])
    ref_on=np.asarray(ref["u_thermal"])>.5
    u=live["u_thermal"]>.5
    full_off=u & ~ref_on
    saving=np.where(excess,diff,0.)
    cuts=np.zeros_like(excess)
    if saving.sum()>1.e-8:
        idx=np.argsort(saving.sum(axis=1))[::-1][:max(1,int(np.ceil(.1*len(th))))]
        cuts[idx]=True
    def val(x,mask=excess):
        return float(np.sum(np.asarray(x)[mask])*dt)
    def delta(k,mask=excess):
        return val(np.asarray(ref[k])-live[k],mask)
    en=dict(thermal=val(diff), nuclear=delta("p_nuclear"), wind=delta("p_wind"),
            solar=delta("p_solar"), hydro=delta("h_release"),
            battery=delta("b_discharge")-delta("b_charge"),
            pumped=delta("pumped_discharge")-delta("pumped_charge"),
            dr=delta("dr_shed")-delta("dr_recover"),
            disposal=-delta("overgen_spill"), ens=delta("unserved"))
    f=np.asarray(ref["flow"])-live["flow"]
    assert f.shape==choice[4].shape
    gain=np.zeros_like(th)
    for z,par,line,sg,cap in case.topology:
        z,par,line=int(z),int(par),int(line)
        if par<0: continue
        gain[z]-=sg*f[line]
        gain[par]+=sg*f[line]
    en["interzone"]=val(gain)
    closure=en["thermal"]-sum(v for k,v in en.items() if k!="thermal")
    assert abs(closure)<.002,(en,closure)
    traced,local=source_trace(case,live,ref,saving,dt)
    return dict(trace=traced,local_trace=local,positive_mwh=val(diff),nonroot_signed_mwh=float(nonroot.sum()*dt),
                whole_signed_mwh=float(diff.sum()*dt),
                root_signed_mwh=float(diff[root].sum()*dt),
                reference_off_mwh=val(diff,excess&full_off),
                floor_locked_mwh=val(np.maximum(minimum-np.asarray(ref["p_thermal"]),0.)),
                top_decile_zones_mwh=val(diff,excess&cuts), components=en)


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("archive","expected","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    ids=json.loads((opt.archive/"protocol.json").read_bytes())["ids"]
    root=campaign()
    rows=[]
    for uid in ids:
        r=json.loads((opt.archive/(uid+".json")).read_bytes())
        if r["family"] not in FAMILIES:
            continue
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            exp=json.loads((opt.expected/(uid+".json")).read_bytes())
            data,c,memo,p,q=prefixes(net,recipes,rank,ck,r,"stacked")
            chosen=finish(c,p,memo)
            if q is not p:
                z=finish(c,q,memo)
                a0,a1=(a.d.metrics(c,w,0.) for w in (chosen,z))
                if (a1["eur"]<=a0["eur"]+1.e-6 and a1["direct_co2_t"]<=a0["direct_co2_t"]+1.e-6
                    and np.all(z[2][SL]<=chosen[2][SL]+1.e-8)):
                    chosen=z
            m=a.verify(data,c,chosen)
            assert abs(m["eur"]-r["reference_cost"]-exp["eur"])<.001
            ref=record(root/"references"/r["family"]/(r["scenario_id"]+".json"))["result"]
            assert ref["physics"]==PHYSICS and ref["solver_limit"]==600 and ref["valid"]
            sr=ref["dispatch"]
            assert list(sr["zones"])==list(data.zones) and list(sr["lines"])==list(data.lines)
            parts=isolate(c,chosen,sr["values"],data.dt_hours)
            row=dict(family=r["family"],uuid=uid,**parts,matched_ens=m["ens"]<.001 and ref["validation"]["ens_mwh"]<.001,
                     caps=ref["validation"]["ens_mwh"]<=m["ens"]+1.e-8 and parts["whole_signed_mwh"]>=-1.e-6)
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        if len(rows)%10==0:print(len(rows),row["family"],flush=True)
    ans={}
    for f in FAMILIES:
        rr=[r for r in rows if r["family"]==f and r["matched_ens"] and r["caps"] and r["positive_mwh"]>1.e-6]
        direct=[k for k in rr[0] if k.endswith("_mwh")]
        ans[f]=dict(n=len(rr),md={k:float(np.median([r[k] for r in rr])) for k in direct},
                    shares={k:float(np.median([r[k]/r["positive_mwh"] for r in rr])) for k in
                            ("reference_off_mwh","floor_locked_mwh","top_decile_zones_mwh")},
                    components={k:float(np.median([r["components"][k] for r in rr])) for k in rr[0]["components"]},
                    trace_shares={k:float(np.median([r["trace"][k]/r["positive_mwh"] for r in rr])) for k in SOURCES},
                    trace_remote_shares={k:float(np.median([(r["trace"][k]-r["local_trace"][k])/r["positive_mwh"] for r in rr])) for k in SOURCES})
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()