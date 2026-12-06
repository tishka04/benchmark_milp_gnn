"""Grouped full storage-cycle edits, with a matched one-device reclear control."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_coverage_echo as e
from .benchmark_native_water_dr_end_to_end import reroute
from .benchmark_native_nuclear_thermal_tree import apply_tree
from .benchmark_native_merit_stack_hydro_pair import prices
from .native_merit_stack_external_pooled import apply_pooled
from .benchmark_native_decoder import C,B,Q,BM,BP,BE,BR,BC,P,PD,PQ,PM,PP,PE,PR,PC,SL,U,V
m=e.m
EPS=1.e-7
ASSETS=((C,B,Q,BM,BP,BE,BR,BC,7,8),(P,PD,PQ,PM,PP,PE,PR,PC,9,10))

def cap(c,x,z,a,charge,discharge,sg):
    cc,dd,soc,mode,cap_p,cap_e,ret,cy,ec,ed=ASSETS[a]
    pmax,emax,rho=c.st[z,[cap_p,cap_e,ret]]
    if charge>=discharge or pmax<=EPS or emax<=EPS or not 0.<rho<=1.:
        return 0.,0.,None
    if x[mode,z,charge]<.5 or x[mode,z,discharge]>.5:return 0.,0.,None
    eta_c,eta_d=c.costs[[ec,ed]]
    ratio=eta_c*eta_d*rho**(discharge-charge)
    if ratio<=EPS:return 0.,0.,None
    if sg>0:
        q=min(pmax-x[cc,z,charge],(pmax-x[dd,z,discharge])/ratio)
    else:
        q=min(x[cc,z,charge],x[dd,z,discharge]/ratio)
    h=np.arange(discharge-charge)
    changes=sg*c.costs[0]*eta_c*rho**h
    stock=x[soc,z,charge:discharge]
    room=np.min((emax-stock)/changes) if sg>0 else np.min(-stock/changes)
    return max(0.,min(q,room)),ratio,changes

def menus(c,p,budget):
    band=prices(c,p)
    x=p[2]
    hours=x.shape[2]
    parent={int(z):int(pa) for z,pa,*_ in c.topology}
    root=int(c.topology[-1,0])
    def branch(z):
        k=z
        while parent[k]>=0 and parent[k]!=root:k=parent[k]
        return k
    menus={}
    for a,(cc,dd,soc,mode,cp,ce,rt,cy,ec,ed) in enumerate(ASSETS):
        for z_ in np.flatnonzero(c.st[:,ce]>EPS):
            z=int(z_);local=[]
            for charge_ in np.flatnonzero(x[mode,z]>.5):
                charge=int(charge_)
                for dis in range(charge+1,hours):
                    if x[mode,z,dis]>.5:continue
                    for sg in (-1,1):
                        q,ratio,_=cap(c,x,z,a,charge,dis,sg)
                        if q<.1:continue
                        u=sg*(ratio*band[z,dis]-band[z,charge]-(1.+ratio)*c.st[z,cy])
                        if u<=EPS:continue
                        local.append((-q*u,charge,dis,z,a,sg))
            for neg,c0,d0,z,a,sg in sorted(local)[:4]:
                key=(c0,d0,branch(z))
                menus.setdefault(key,[]).append((neg,z,a,sg))
    output=[]
    for key,v in menus.items():
        v=sorted(v)
        seen=set();opts=[]
        for neg,z,a,sg in v:
            if z in seen:continue
            seen.add(z);opts.append((neg,z,a,sg))
            if len(opts)==4:break
        output.append((sum(x[0] for x in opts),key,opts))
    return sorted(output)[:budget]

def advance(c,base,opts,arm):
    p=base; tries=0; gains=0;vol=0.;grouped=0
    for _,(i,j,branch),events in opts:
        extra=np.zeros(p[2][SL].shape); plan=[]
        qvol=0.;cycle=0.
        for _,z,a,sg in events[:1] if arm=="single" else events:
            q,r,shift=cap(c,p[2],z,a,i,j,sg)
            if q<.1:continue
            q*=.5
            extra[z,i]-=sg*q;extra[z,j]+=sg*r*q
            plan.append((z,a,sg*q,r,shift*q))
            qvol+=q*c.costs[0]
            cycle+=c.costs[0]*c.st[z,ASSETS[a][7]]*sg*q*(1.+r)
        if not plan:continue
        tries+=1
        trial,ok=apply_pooled(c,p,(i,j),extra if arm!="no_cycle" else extra*0.)
        if not ok:continue
        obj=trial[0]+(cycle if arm!="no_cycle" else 0.)
        if obj>=p[0]-1.e-6:continue
        x=trial[2]
        if arm!="no_cycle":
            for z,a,q,r,changes in plan:
                cc,dd,soc,*_=ASSETS[a]
                x[cc,z,i]+=q;x[dd,z,j]+=r*q;x[soc,z,i:j]+=changes
            vol+=qvol
            grouped+=int(len(plan)>1)
        p=(obj,p[1],x,p[3],trial[4],trial[5])
        gains+=1
    return p,tries,gains,vol,grouped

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
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=12))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("no_cycle","single","grouped")
    for i,it in enumerate(cohort):
        record=opt.out/(it["scenario_id"]+".json")
        if record.exists():rows.append(json.loads(record.read_bytes()));continue
        data,c,_,q,_,_=e.replay(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[])
        route=m.prepare(c,14)
        qh,*_=reroute(c,q,("thermal",),route)
        qc,*_=reroute(c,q,("cancel_screened","thermal"),route)
        bm=m.a.verify(data,c,qh); cm=m.a.verify(data,c,qc)
        if cm["eur"]<bm["eur"]-EPS and cm["direct_co2_t"]<=bm["direct_co2_t"]+EPS and np.array_equal(qc[2][SL],qh[2][SL]):
            qh=qc
        p,*_=apply_tree(c,qh,False)
        base=m.a.verify(data,c,p)
        row={"base":dict(base,stage_seconds=0.,tries=0,moved=0.,gains=0,grouped=0)}
        times={a:[] for a in arms}
        for rep in range(3):
            k=(i+rep)%len(arms)
            for a in arms[k:]+arms[:k]:
                t=perf_counter()
                opts=menus(c,p,12)
                got,tries,gains,vol,grouped=advance(c,p,opts,a)
                assert np.array_equal(got[2][[U,V,SL,BM,PM]],p[2][[U,V,SL,BM,PM]])
                assert np.array_equal(got[2][[Q,PQ],:,-1],p[2][[Q,PQ],:,-1])
                audit=m.a.verify(data,c,got)
                accepted=(audit["eur"]<base["eur"]-EPS and audit["direct_co2_t"]<=base["direct_co2_t"]+EPS)
                times[a].append(perf_counter()-t)
                row[a]=dict(audit if accepted else base,tries=tries,gains=gains,moved=vol,grouped=grouped,n_candidates=len(opts))
        for a in arms:row[a]["stage_seconds"]=median(times[a][1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["base"]["eur"]),row[a]["tries"],row[a]["gains"],row[a]["grouped"]) for a in arms],flush=True)
    summary=dict(n=len(rows))
    for a,b in tuple((a,"base") for a in arms)+(("grouped","single"),("grouped","no_cycle"),("single","no_cycle")):
        z=summary[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","stage_seconds","tries","moved","grouped"):
            d=np.array([r[a][k]-r[b][k] for r in rows])
            z[k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
                lower=int((d< -1e-6).sum()),higher=int((d>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
