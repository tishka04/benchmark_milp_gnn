
import argparse,json,logging
from pathlib import Path
import numpy as np
import torch
from torch import nn
from research.decision_contracts.benchmark_native_dr_thermal import p,source,storage,metrics
from research.decision_contracts.benchmark_native_dr_thermal_screened import run_pair

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--cohort",required=True,type=Path)
    a.add_argument("--out",required=True,type=Path)
    opt=a.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads(opt.cohort.read_bytes())["test"]
    rows=[]
    for i,r in enumerate(pool):
        dest=opt.out/(r["scenario_id"]+".json")
        if dest.exists():rows.append(json.loads(dest.read_bytes()));continue
        d,c,b,rr,ix=source(net,recipes,r);base,_=storage(c,b,rr,ix)
        (q,f,blocks,gain,shift,events),ns=run_pair(c,base,rr,ix,flip=bool(i%2))
        plan=(base[0]-gain,base[1],q,blocks,f,base[5])
        rec=dict(r,audit=p.audit_physical(d,plan),metrics=metrics(c,plan,0),shifted=float(shift),events=int(events),sample_seconds=ns)
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec));tmp.replace(dest)
        rows.append(rec)
        print(i+1,round(float(np.median(ns[0]))*1000,3),round(float(np.median(ns[1]))*1000,3),flush=True)
    z=np.array([np.median(r["sample_seconds"],axis=1) for r in rows])*1000
    dz=z[:,1]-z[:,0]
    out=dict(n=len(rows),same_plan=len(rows),median_ms=np.median(z,axis=0).tolist(),
             paired_med_ms=float(np.median(dz)),paired_p90_ms=float(np.quantile(dz,.9)),
             faster=int(np.sum(dz<0)),audit=max(r["audit"] for r in rows))
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=="__main__":main()
