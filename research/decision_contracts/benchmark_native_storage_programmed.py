"""Frozen four-edge storage correction and analytic ReLU bound implementation."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from . import benchmark_native_storage_residual as b
from . import benchmark_native_commit_prune as p
from .benchmark_native_storage_distill import source
from .benchmark_native_weight_programmed import lower,fixed_min,fixed_max
from .benchmark_native_commit_route import room_path
from .benchmark_native_decoder import SL
from .benchmark_native_storage import metrics
from src.milp.model import build_uc_model

ctx=dict(vars(b),fixed_min=fixed_min,fixed_max=fixed_max)
lower(room_path,"fixed_room",ctx)
prog=lower(b.bridge4,"program_storage",ctx)

def run(fn,c,q,rr,ix):
    f,r,s,k=fn(q[2],q[4],c.st,c.costs,rr,ix,True)
    assert np.all(f[SL]<=q[2][SL]+1.e-7)
    return (q[0]-s,f[SL].sum()*c.costs[0],f,q[3],r,q[5]),int(k)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args(); opt.out.mkdir(exist_ok=True,parents=True)
    cohort=json.loads((opt.out/"cohort.json").read_bytes()); rows=cohort["test"]
    assert cohort["seed"]==871606 and len(rows)==24
    torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    report=[]
    for i,rec in enumerate(rows):
        dest=opt.out/f'{rec["scenario_id"]}.json'
        if dest.exists():report.append(json.loads(dest.read_bytes()));continue
        d,c,q,rr,ix=source(net,recipes,rec); mod=build_uc_model(d)
        times=[[],[]];current={}
        for rep in range(7):
            for j in ((0,1) if (i+rep)%2==0 else (1,0)):
                t=perf_counter(); current[j]=run((b.bridge4,prog)[j],c,q,rr,ix)
                times[j].append(perf_counter()-t)
        (a,na),(h,nh)=current[0],current[1]
        maxerror=max(float(np.max(np.abs(a[k]-h[k]),initial=0)) for k in (2,3,4,5))
        row=dict(rec,base=metrics(c,q,0),rule=metrics(c,a,float(np.median(times[0][1:]))),
                 programmed=metrics(c,h,float(np.median(times[1][1:]))),
                 maxerror=maxerror,cost_error=abs(a[0]-h[0]),equal_moves=na==nh,
                 audit=[p.audit_physical(d,v,model=mod) for v in (q,a,h)])
        tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dest);report.append(row)
        print(i+1,rec["zones"],round(q[1]-a[1],3),maxerror,flush=True)
    out={}
    for u,v in (("rule","base"),("programmed","rule")):
        out[u+"_"+v]={}
        for k in ("eur","eur_excl_ens","ens","direct_co2_t","seconds"):
            z=np.array([row[u][k]-row[v][k] for row in report])
            out[u+"_"+v][k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.9)),wins=int(np.sum(z< -1.e-6)),ties=int(np.sum(np.abs(z)<=1.e-6)))
    out.update(max_audit=max(max(r["audit"]) for r in report),max_array_difference=max(r["maxerror"] for r in report),
               max_cost_difference=max(r["cost_error"] for r in report),same_move_days=sum(r["equal_moves"] for r in report))
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out),flush=True)

if __name__=="__main__":main()
