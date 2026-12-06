"""Solver-free grouped thermal power trim, anchored on the frozen ranker."""
import argparse, json
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
from .benchmark_native_service import run_rank,audit_physical,safe
from .benchmark_native_decoder import T,U,O,SW,WW,SL,TC,TM,dispatch,pack
from src.milp.scenario_loader import load_scenario_data

def trim(c,y,q):
    # Shared 6-decode budget. All edits preserve the actual thermal commitment.
    best=q
    actual=q[2]
    base_p=actual[T]; commitment=actual[U]
    spill=actual[O]+actual[SW]+actual[WW]
    minp=c.st[:,TM,None]*commitment
    head=np.maximum(0.,base_p-minp)
    # First target proven excess. Then also test a cautious drop on export-oriented units.
    frac=[.6,1.]
    tries=0
    for target in (np.minimum(spill,head),np.minimum(spill+.25*head,head),.20*head):
        for strength in frac:
            w=y.copy()
            desired=base_p-strength*target
            target_controls=desired/np.maximum(c.st[:,TC,None],1.e-6)-.70
            w[:,:,0]=np.where(commitment>.5,1.,-1.)
            w[:,:,1]=np.where((commitment>.5)&(target>0.1),target_controls,w[:,:,1])
            z=dispatch(c,w);tries+=1
            if (np.array_equal(z[2][U],commitment) and safe(q,z,strict=True) and z[0]<best[0]):
                best=z
    return best,tries

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    ck=torch.load(a.checkpoint,weights_only=True)
    model=nn.Sequential(nn.Linear(ck["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    model.load_state_dict(ck["state"]);model.eval()
    rows=[]
    for r in json.loads(a.eval.read_bytes())["test"]:
        if r["group"]!="high": continue
        d=load_scenario_data(Path(r["path"]));c=pack(d)
        q,_,y=run_rank(c,model,"net_point",return_signals=True)
        np.testing.assert_allclose(q[:2],[r["net_point"]["eur"],r["net_point"]["ue"]],rtol=1.e-10,atol=1.e-6)
        b,k=trim(c,y,q)
        i=len(rows)
        rows.append(dict(scenario_id=r["scenario_id"],path=r["path"],before_eur=q[0],after_eur=b[0],
                         before_ue=q[1],after_ue=b[1],candidates=k,thermal_down_mwh=(q[2][T]-b[2][T]).sum()*d.dt_hours,
                         max_violation=audit_physical(d,b) if i in (0,10,19) else None))
    s=dict(n=len(rows),improved=sum(r["after_eur"]<r["before_eur"]-1.e-6 for r in rows),
           median_saving_eur=median(r["before_eur"]-r["after_eur"] for r in rows),
           median_thermal_down_mwh=median(r["thermal_down_mwh"] for r in rows))
    a.out.write_text(json.dumps(dict(summary=s,rows=rows),indent=2),encoding="utf-8")
    print(json.dumps(s),flush=True)

if __name__=="__main__":main()

