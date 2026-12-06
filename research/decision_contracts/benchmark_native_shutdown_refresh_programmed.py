"""Fold the exact startup arithmetic into frozen weights, then compare whole decisions."""
import argparse
import copy
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_shutdown_refresh_distill as q
from .benchmark_native_decoder import SL,Q,PQ,DB


class ProgrammedScorer(torch.nn.Module):
    def __init__(self, base, mu, sigma):
        super().__init__()
        self.register_buffer("keep",torch.as_tensor([0,1,2,3,*range(5,15)],dtype=torch.long))
        self.encoded=copy.deepcopy(base)
        first=torch.nn.Linear(14,24)
        with torch.no_grad():
            w=base[0].weight
            wnew=w[:,self.keep].clone()
            primitive=w[:,4]
            wnew[:,2] += primitive*sigma[2]/sigma[4]
            wnew[:,3] += primitive*sigma[3]/sigma[4]
            first.weight.copy_(wnew)
            first.bias.copy_(base[0].bias+primitive*(mu[2]+mu[3]-1.-mu[4])/sigma[4])
        self.encoded[0]=first
        self.requires_grad_(False)

    def forward(self,x):
        return self.encoded(x.index_select(1,self.keep))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("trace","student","cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    state=torch.load(opt.student,weights_only=True)
    student=q.mlp()
    student.load_state_dict(state["weights"])
    student.eval()
    programmed=ProgrammedScorer(student,state["avg"],state["scale"]).eval()
    max_log_error=0.
    traces=0
    with torch.inference_mode():
        for f in (opt.trace/"dev").glob("*.npz"):
            with np.load(f) as z:
                x=torch.from_numpy(z["x"])
            traces+=len(x)
            x=(x-state["avg"])/state["scale"]
            v0,v1=student(x),programmed(x)
            torch.testing.assert_close(v0,v1,rtol=0.,atol=2.e-5)
            if len(x):
                max_log_error=max(max_log_error,float((v0-v1).abs().max()))
    nets={"student":student,"fixed_weights":programmed}
    net,recipes=q.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=q.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    out=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,base=q.cover.plan(net,recipes,rank,ck,r,"mixed")
            base,*_=q.cover.apply(c,base,"cover",128)
            base,_=q.bridge(c,base,4,64)
            model=q.d.build_uc_model(data)
            row=dict(r)
            plans={}
            for name,m in nets.items():
                plan,stats=q.policy(c,base,"student",m,state)
                plans[name]=plan
                assert np.array_equal(plan[2][[Q,PQ,DB],:,-1],base[2][[Q,PQ,DB],:,-1])
                assert np.array_equal(plan[2][SL],base[2][SL])
                row[name]=dict(q.d.metrics(c,plan,0.),**stats,audit=q.d.audit_physical(data,plan,model=model))
            row["equal_arrays"]=all(np.array_equal(a,b) for a,b in zip(*plans.values()))
            times={name:[] for name in nets}
            for j in range(4):
                order=tuple(nets) if (j+i)%2==0 else tuple(reversed(nets))
                for name in order:
                    t=perf_counter()
                    q.policy(c,base,"student",nets[name],state)
                    times[name].append(perf_counter()-t)
            for name in nets:
                row[name]["seconds"]=median(times[name])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        out.append(row)
        print(i+1,row["equal_arrays"],round(1000*(row["fixed_weights"]["seconds"]-row["student"]["seconds"]),3),flush=True)
    report=dict(n=len(out),trace_rows=traces,max_log_error=max_log_error,
                identical_plans=sum(r["equal_arrays"] for r in out),
                max_audit=max(r[k]["audit"] for r in out for k in nets))
    for k in ("eur","ens","direct_co2_t","seconds"):
        v=np.array([r["fixed_weights"][k]-r["student"][k] for r in out])
        report[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),
                       lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
