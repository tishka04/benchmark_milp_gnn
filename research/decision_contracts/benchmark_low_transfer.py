"""Transfer frozen V6 weights onto the full four-node low-criticality benchmark.

No optimization at inference. The six local network calls propose thermal and
battery actions; reserve, market and unsupported resources are not learned here.
The original Pyomo model is only used as an independent checker and evaluator.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from .coupled_coverage_benchmark import Plan, case, forward, prep, vec
from .coupled_grid import Profile
from src.milp.scenario_loader import load_scenario_data
from src.thermal import project_dispatch, scenario_thermal_limits


def signals(d, ck):
    zidx={z:i for i,z in enumerate(d.zones)}
    nt=len(d.periods)
    u=np.zeros((len(zidx),nt))
    p=u.copy(); b=u.copy()
    regions=sorted(set(d.region_of_zone.values()))
    assert nt%8==0 and d.dt_hours==1
    base=case()
    for r in regions:
        zones=[z for z in d.zones if d.region_of_zone[z]==r]
        if len(zones)!=2:
            raise ValueError("this adapter requires two nodes per region")
        tie=next(l for l in d.lines.values() if {l.from_zone,l.to_zone}==set(zones))
        dem=np.array([[d.demand[z,t] for t in d.periods] for z in zones])
        re=np.array([[d.res_available[z,t]+d.hydro_ror_generation[z,t] for t in d.periods] for z in zones])
        fixed=np.array([[d.nuclear_min_power[z]] for z in zones])
        demand=(dem-fixed).clip(0)
        renew=re+(fixed-dem).clip(0)
        s=max(float(dem.max())/90.,float(renew.max())/75.,1.)
        plants=[]
        for i,z in enumerate(zones):
            flex=max(0.,d.nuclear_capacity[z]-d.nuclear_min_power[z])+d.hydro_res_capacity.get(z,0.)
            cap=max(.001,flex/s)
            k=replace(base.plants[2*i],capacity=cap,up=max(.001,min(cap,35.)),
                      down=max(.001,min(cap,35.)),fuel=d.nuclear_cost[z] if d.nuclear_capacity[z]>0 else 0.)
            cap=max(.001,d.thermal_capacity[z]/s)
            ramp=max(.001,d.thermal_ramp[z]/s)
            f=replace(base.plants[2*i+1],capacity=cap,up=ramp,down=ramp,fuel=d.thermal_cost[z],
                      startup=d.thermal_startup_cost[z]/s)
            plants.extend((k,f))
        g=replace(base,plants=tuple(plants),lines=((0,1,tie.capacity_mw/s),))
        (pu,pc),w,mu,sd=prep(g,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":ck["models"]["replay"]}))
        av=vec(g).astype(float)
        starts=np.array([g.battery_energy*d.battery_initial[z]/max(d.battery_energy[z],1.e-6) for z in zones])
        for h in range(0,nt,8):
            x=Profile(r,demand[:,h:h+8]/s,renew[:,h:h+8]/s,starts)
            q=Plan(*forward(x.demand,x.renewable,x.start_soc,pu,pc,w,mu,sd,av,True))
            for j,z in enumerate(zones):
                k=zidx[z]
                if d.thermal_capacity[z]>0.:
                    u[k,h:h+8]=q.on[2*j+1]
                    p[k,h:h+8]=q.p[2*j+1]*s
                b[k,h:h+8]=(q.charge[j]-q.discharge[j])/g.battery_power*d.battery_power[z]
    return u,p,b


def storage_step(prev, request, power, energy, eta_c, eta_d, retention, end_min, end_max, remaining, dt):
    if energy<=1.e-9 or power<=1.e-9:
        return 0.,0.,prev*retention
    future=retention**remaining
    geom=sum(retention**j for j in range(remaining))
    natural=retention*prev
    hard_lo=max(0.,natural-power*dt/eta_d,(end_min-power*eta_c*dt*geom)/future)
    hard_hi=min(energy,natural+power*eta_c*dt,(end_max+power*dt/eta_d*geom)/future)
    if hard_lo>hard_hi+1.e-7:
        raise ValueError("storage terminal interval unreachable")
    target=natural+dt*(eta_c*max(request,0.)+min(request,0.)/eta_d)
    state=np.clip(target,hard_lo,hard_hi)
    return max(0.,state-natural)/(dt*eta_c),max(0.,natural-state)*eta_d/dt,float(state)


def tree(d):
    root=d.import_anchor_zone
    adj={z:[] for z in d.zones}
    for l in d.lines.values():
        adj[l.from_zone].append((l.to_zone,l,1))
        adj[l.to_zone].append((l.from_zone,l,-1))
    seen={root}; order=[root]; edges={}
    for z in order:
        for v,l,sign in adj[z]:
            if v not in seen:
                edges[v]=(z,l,-sign)
                order.append(v); seen.add(v)
    if len(seen)!=len(d.zones) or len(d.lines)!=len(d.zones)-1:
        raise ValueError("this exact routing adapter is restricted to a connected tree")
    return root,order,edges


def native_plan(d, intents):
    nt=len(d.periods); nz=len(d.zones); dt=d.dt_hours
    up,pp,bp=intents
    zidx={z:i for i,z in enumerate(d.zones)}
    root,order,edges=tree(d)
    terms=("p_thermal","u_thermal","v_thermal_startup","p_nuclear","p_solar","spill_solar","p_wind",
           "spill_wind","dr_shed","dr_recover","dr_rebound","dr_active","unserved","b_charge","b_discharge",
           "b_soc","b_charge_mode","h_release","h_spill","h_level","pumped_charge","pumped_discharge",
           "pumped_level","pumped_charge_mode","overgen_spill")
    out={k:np.zeros((nz,nt)) for k in terms}
    out.update({k:np.zeros(nt) for k in ("net_import","net_export","import_mode")})
    out["flow"]=np.zeros((len(d.lines),nt))
    out["dr_shed_block"]=np.zeros((nz,nt,d.dr_num_blocks))
    lineidx={k:i for i,k in enumerate(d.lines)}
    th=scenario_thermal_limits(d)
    past_p={z:th[z].initial_power for z in d.zones}
    past_u={z:th[z].initial_on for z in d.zones}
    nuc={z:None for z in d.zones}
    bat=d.battery_initial.copy()
    pumps=d.pumped_initial.copy()
    water=d.hydro_initial.copy()
    for k,t in enumerate(d.periods):
        extra={z:0. for z in d.zones}
        for z in reversed(order):
            i=zidx[z]
            def put(key,x):
                out[key][i,k]=x
            pt,ut=project_dispatch(th[z],past_p[z],past_u[z],pp[i,k],up[i,k]>.5)
            put("p_thermal",pt); put("u_thermal",ut)
            put("v_thermal_startup",float(ut>past_u[z]))
            past_p[z]=pt; past_u[z]=ut
            cb,db,bat[z]=storage_step(bat.get(z,0.),bp[i,k],d.battery_power[z],d.battery_energy[z],
                        d.battery_eta_charge,d.battery_eta_discharge,d.battery_retention[z],
                        d.battery_final_min[z],d.battery_final_max[z],nt-k-1,dt)
            cp,dp,pumps[z]=storage_step(pumps.get(z,0.),0.,d.pumped_power[z],d.pumped_energy[z],
                        d.pumped_eta_charge,d.pumped_eta_discharge,d.pumped_retention[z],
                        d.pumped_final_min[z],d.pumped_final_max[z],nt-k-1,dt)
            for key,x in (("b_charge",cb),("b_discharge",db),("b_soc",bat[z]),("b_charge_mode",cb>1.e-8),
                          ("pumped_charge",cp),("pumped_discharge",dp),("pumped_level",pumps[z]),
                          ("pumped_charge_mode",cp>1.e-8)):
                put(key,x)
            base=pt+d.hydro_ror_generation[z,t]+db-cb+dp-cp-d.demand[z,t]+extra[z]
            sol=d.solar_available[z,t]; wind=d.wind_available[z,t]
            reserve_space=d.import_capacity if z==root else edges[z][1].capacity_mw
            hydro_energy=d.hydro_res_energy[z]
            stock=water.get(z,0.)+dt*d.hydro_inflow_power[z,t]
            release=min(d.hydro_res_capacity[z],stock/dt,max(0.,reserve_space-base-sol-wind))
            hspill=max(0.,(stock-dt*release-hydro_energy)/dt)
            water[z]=max(0.,stock-dt*(release+hspill))
            put("h_release",release); put("h_spill",hspill); put("h_level",water[z] if hydro_energy>1.e-6 else 0.)
            lower=d.nuclear_min_power[z]; upper=d.nuclear_capacity[z]
            if nuc[z] is not None:
                lower=max(lower,nuc[z]-.5*d.nuclear_capacity[z]); upper=min(upper,nuc[z]+.5*d.nuclear_capacity[z])
            nuc[z]=float(np.clip(reserve_space-base-sol-wind-release,lower,upper))
            put("p_nuclear",nuc[z])
            available=base+release+nuc[z]+sol+wind
            send=np.clip(available,-reserve_space,reserve_space)
            missing=available-send
            if z==root:
                out["net_export"][k]=max(0.,send); out["net_import"][k]=max(0.,-send)
                out["import_mode"][k]=send<0.
            else:
                parent,line,sign=edges[z]
                out["flow"][lineidx[line.name],k]=sign*send
                extra[parent]+=send
            # Curtail solar and wind pro rata; then use native slack variables.
            fraction=min(1.,max(0.,missing)/max(1.e-8,sol+wind))
            put("p_solar",(1.-fraction)*sol); put("spill_solar",fraction*sol)
            put("p_wind",(1.-fraction)*wind); put("spill_wind",fraction*wind)
            put("overgen_spill",max(0.,missing-sol-wind))
            put("unserved",max(0.,-missing))
    return out


def evaluate(d, out, *, model=None):
    from pyomo.environ import Constraint, Var, value
    from src.milp.model import build_uc_model
    from src.milp.solve import _compute_cost_components
    m=build_uc_model(d) if model is None else model
    for var in m.component_objects(Var,active=True):
        ary=np.asarray(out[var.local_name])
        arr=ary.reshape(-1)
        if var.local_name=="flow":
            keys=[(l,t) for l in d.lines for t in d.periods]
        elif var.local_name in ("net_import","net_export","import_mode"):
            keys=d.periods
        elif var.local_name=="dr_shed_block":
            keys=[(z,t,k) for z in d.zones for t in d.periods for k in range(d.dr_num_blocks)]
        else:
            keys=[(z,t) for z in d.zones for t in d.periods]
        assert len(keys)==len(arr)
        for key,x in zip(keys,arr,strict=True):
            obj=var[key]
            if obj.fixed and abs(value(obj)-x)>1.e-7:
                raise ValueError(f"attempt to change fixed variable {obj}")
            obj.set_value(float(x))
    bad=[]; worst=0.; count=0
    for c in m.component_data_objects(Constraint,active=True):
        v=value(c.body); lo=value(c.lower) if c.has_lb() else -np.inf; hi=value(c.upper) if c.has_ub() else np.inf
        gap=max(0.,lo-v,v-hi)
        worst=max(worst,gap); count+=1
        if gap>1.e-6:
            bad.append([c.name,gap])
    for v in m.component_data_objects(Var,active=True):
        x=value(v); gap=max((v.lb-x) if v.has_lb() else 0.,(x-v.ub) if v.has_ub() else 0.,
                            abs(x-round(x)) if v.is_binary() else 0.)
        worst=max(worst,gap)
        if gap>1.e-6:
            bad.append([v.name,gap])
    cats=_compute_cost_components(m)
    return dict(objective=float(value(m.obj)),infeasibilities=bad,max_violation=worst,
                checked_constraints=count,cost_components=cats,
                energy={key:float(out[key].sum()*d.dt_hours) for key in
                        ("net_import","net_export","unserved","overgen_spill","p_thermal","p_nuclear",
                         "b_charge","b_discharge","pumped_discharge","h_release")},
                thermal_on_hours=float(out["u_thermal"].sum()))


def run(scenario,weights,ref,dest):
    torch.set_num_threads(1)
    d=load_scenario_data(scenario)
    actual=hashlib.sha256(scenario.read_bytes()).hexdigest()
    rg=json.loads(ref.read_text(encoding="utf-8-sig"))
    assert rg["scenario_id"]==d.scenario_id
    ck=torch.load(weights,weights_only=False)
    start=signals(d,ck)
    neural=native_plan(d,start)
    zero=tuple(np.zeros_like(x) for x in start)
    check=evaluate(d,neural)
    control=evaluate(d,native_plan(d,zero))
    thermal_only=evaluate(d,native_plan(d,(start[0],start[1],zero[2])))
    battery_only=evaluate(d,native_plan(d,(zero[0],zero[1],start[2])))
    no_thermal_override=np.count_nonzero(np.abs(neural["u_thermal"]-start[0])>1.e-8)
    tm=[]
    for _ in range(101):
        t=perf_counter_ns()
        native_plan(d,signals(d,ck))
        tm.append((perf_counter_ns()-t)/1.e6)
    for item in (check,control,thermal_only,battery_only):
        item["net_objective_loss_eur"]=item["objective"]-rg["mip"]["objective"]
        item["net_objective_loss_pct_abs_ref"]=100.*item["net_objective_loss_eur"]/abs(rg["mip"]["objective"])
    out=dict(scenario=scenario.name,scenario_id=d.scenario_id,sha256=actual,
             criticality=json.loads(scenario.read_text(encoding="utf-8-sig"))["criticality_index"],
             topology=dict(zones=d.zones,n_links=len(d.lines),hours=len(d.periods)),
             reference=rg["mip"],reference_components=rg["cost_components"],
             network=check,adapter_only=control,thermal_only=thermal_only,battery_only=battery_only,
             ramp_overrides=int(no_thermal_override),
             native_nn_inference_count=6,time_ms=[float(np.median(tm)),float(np.quantile(tm,.95))])
    dest.write_text(json.dumps(out,indent=2),encoding="utf-8")
    print(json.dumps(out,indent=2))
    assert all(not x["infeasibilities"] for x in (check,control,thermal_only,battery_only))
    np.savez_compressed(dest.with_suffix(".npz"),**neural,requested_on=start[0],requested_thermal=start[1],requested_battery=start[2])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.scenario,a.weights,a.reference,a.out)

