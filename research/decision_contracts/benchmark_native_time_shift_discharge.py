"""Re-time discharge with paired complete tree reclear; no solver or labels."""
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
from .native_merit_stack_external import apply_injection
from .benchmark_native_decoder import B,Q,BM,BP,BE,BR,BC,PD,PQ,PM,PP,PE,PR,PC,SL,U,V
m=e.m
EPS=1.e-7
ASSETS=((B,Q,BM,BP,BE,BR,BC,8),(PD,PQ,PM,PP,PE,PR,PC,10))

def cap(c,x,z,a,old,new):
    dis,soc,mode,cap_p,cap_e,ret,cycle,eta=ASSETS[a]
    pmax,emax,rho=c.st[z,[cap_p,cap_e,ret]]
    if old==new or pmax<=EPS or emax<=EPS or rho<=EPS or x[mode,z,new]>.5:
        return 0.,0.,None
    eta=max(c.costs[eta],1.e-4)
    ratio=rho**(new-old)
    amax=min(x[dis,z,old],(pmax-x[dis,z,new])/ratio)
    level=x[soc,z]
    h=np.arange(len(level))
    change=np.zeros(len(level))
    if old<new:change[old:new]=rho**(h[old:new]-old)
    else:change[new:old]=-ratio*rho**(h[new:old]-new)
    change*=c.costs[0]/eta
    up=change>EPS
    down=change< -EPS
    if np.any(up):amax=min(amax,np.min((emax-level[up])/change[up]))
    if np.any(down):amax=min(amax,np.min(-level[down]/change[down]))
    return max(0.,float(amax)),ratio,change

def menu(c,p,budget,chronological):
    x=p[2]
    band=prices(c,p)
    options=[]
    for a,(dis,soc,mode,cp,ce,rt,cy,et) in enumerate(ASSETS):
        for z_ in np.flatnonzero(c.st[:,ce]>EPS):
            z=int(z_)
            loc=[]
            for old_ in np.flatnonzero(x[dis,z]>.1):
                old=int(old_)
                for new in range(x.shape[2]):
                    if abs(new-old)<2 or x[mode,z,new]>.5:continue
                    margin=band[z,new]-band[z,old]
                    if margin<=EPS:continue
                    q,ratio,_=cap(c,x,z,a,old,new)
                    if q<.1:continue
                    cost=c.st[z,cy]
                    score=q*(ratio*(band[z,new]-cost)-(band[z,old]-cost))
                    if score<=EPS:continue
                    key=(old,new,z,a) if chronological else (-score,old,new,z,a)
                    loc.append((key,z,a,old,new))
            options.extend(sorted(loc)[:2])
    return sorted(options)[:budget]

def advance(c,base,opts,arm):
    p=base; tries=0; gains=0; vol=0.
    for _,z,a,i,j in opts:
        dis,soc,*_=ASSETS[a]
        extra=np.zeros(p[2][SL].shape)
        # Re-evaluate the exact physical bound after all accepted edits.
        q,r,shift=cap(c,p[2],z,a,i,j)
        if q<.1:continue
        if arm!="control":
            q*=1. if arm=="joint" else .5
            extra[z,i]=-q;extra[z,j]=r*q
        tries+=1
        trial,ok=apply_injection(c,p,(i,j),extra)
        if not ok:continue
        x=trial[2]
        obj=trial[0]
        if arm!="control":
            obj+=c.costs[0]*c.st[z,ASSETS[a][6]]*q*(r-1.)
        if obj>=p[0]-1.e-6:continue
        if arm!="control":
            x[dis,z,i]-=q;x[dis,z,j]+=r*q;x[soc,z]+=q*shift
            assert np.array_equal(x[soc,:,-1],p[2][soc,:,-1])
            vol+=q*c.costs[0]
        p=(obj,p[1],x,p[3],trial[4],trial[5])
        gains+=1
    return p,tries,gains,vol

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
    rows=[];arms=("control","joint","joint_half","chrono_half")
    for i,it in enumerate(cohort):
        record=opt.out/(it["scenario_id"]+".json")
        if record.exists():rows.append(json.loads(record.read_bytes()));continue
        data,c,_,q,_,_=e.replay(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[])
        route=m.prepare(c,14)
        qh,*_=reroute(c,q,("thermal",),route)
        qc,*_=reroute(c,q,("cancel_screened","thermal"),route)
        bm=m.a.verify(data,c,qh); cm=m.a.verify(data,c,qc)
        if cm["eur"]<bm["eur"]-EPS and cm["direct_co2_t"]<=bm["direct_co2_t"]+EPS and np.array_equal(qc[2][SL],qh[2][SL]):
            qh,bm=qc,cm
        p,*_=apply_tree(c,qh,False)
        base=m.a.verify(data,c,p)
        row={"base":dict(base,stage_seconds=0.,tries=0,moved=0.,gains=0)}
        times={a:[] for a in arms}
        for rep in range(3):
            k=(i+rep)%len(arms)
            for a in arms[k:]+arms[:k]:
                t=perf_counter()
                opts=menu(c,p,12,a=="chrono_half")
                got,tries,gains,vol=advance(c,p,opts,a)
                assert np.array_equal(got[2][[U,V,SL,BM,PM]],p[2][[U,V,SL,BM,PM]])
                audit=m.a.verify(data,c,got)
                accepted=(audit["eur"]<base["eur"]-EPS and audit["direct_co2_t"]<=base["direct_co2_t"]+EPS)
                times[a].append(perf_counter()-t)
                row[a]=dict(audit if accepted else base,tries=tries,gains=gains,moved=vol,n_candidates=len(opts))
        for a in arms:row[a]["stage_seconds"]=median(times[a][1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["base"]["eur"]),row[a]["tries"],row[a]["gains"]) for a in arms],flush=True)
    summary=dict(n=len(rows))
    for a,b in tuple((a,"base") for a in arms)+tuple((a,"control") for a in arms[1:]):
        z=summary[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","stage_seconds","tries","moved"):
            d=np.array([r[a][k]-r[b][k] for r in rows])
            z[k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
                lower=int((d< -1e-6).sum()),higher=int((d>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
