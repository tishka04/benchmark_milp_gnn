"""Fixed replay budget portfolio of deterministic and neural rankers."""
import argparse,json
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
from .benchmark_native_trajectory_gate_train import read,metrics

def stable(score):
    return np.argsort(-np.asarray(score),kind="stable")

def interleave(a,b,k):
    out=[]
    for i,j in zip(a,b):
        for v in (int(i),int(j)):
            if v not in out:out.append(v)
            if len(out)==k:return np.array(out)
    raise ValueError("unfilled")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test",required=True,nargs="+",type=Path)
    for k in ("checkpoint","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    d=len(ck["mu"])
    model=nn.Sequential(nn.Linear(d,8),nn.Tanh(),nn.Linear(8,1))
    model.load_state_dict(ck["weights"]);model.eval()
    out={};ids=set()
    for path in opt.test:
        rows=read(path)
        assert not ids.intersection(r["scenario_id"] for r in rows)
        ids.update(r["scenario_id"] for r in rows)
        x=torch.tensor([r["feature"] for r in rows],dtype=torch.float32)
        with torch.inference_mode():
            s=model((x-ck["mu"])/ck["sd"]).flatten().numpy()
        a=stable([r["physical"] for r in rows])
        b=stable(s)
        service=stable([r["feature"][8] for r in rows])
        # Each pair of lists is fixed before evaluating any held-out scenarios.
        # If both lists select the same case it gets only one replay.
        g=out[path.name]={"full":metrics(rows,range(len(rows)))}
        for share in (.25,.5):
            k=int(len(rows)*share)
            idx=dict(physical=a[:k],student=b[:k],service=service[:k],
                portfolio=interleave(a,b,k),physical_service=interleave(a,service,k))
            g[str(share)]={name:dict(metrics(rows,v),case_ids=[rows[int(i)]["scenario_id"] for i in v])
                            for name,v in idx.items()}
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2))
    for group,r in out.items():
        print(group,round(r["full"]["captured_savings"]),[(q,{k:round(v["captured_savings"]) for k,v in r[q].items()}) for q in ("0.25","0.5") if q in r],flush=True)

if __name__=="__main__":
    main()
