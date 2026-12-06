"""Fresh replay of the original full-plan policy, with service reported explicitly."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .coupled_anticipatory import cycle_states, flex_controls
from .coupled_grid import decode, grid_case, operating_cost, validate
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import run


KEYS=("cost","reserve_deficit","backup","charge","discharge","deferred","flow",
      "online","production","physical_ok","service_ok")


def outcome(g,x,q):
    r=float(q.reserve_shortfall.sum())
    b=float(q.backup.sum())
    return [operating_cost(g,q),r,b,float(q.charge.sum()),float(q.discharge.sum()),
            float(q.deferred.sum()),float(np.abs(q.flow).sum()),float(q.on.sum()),
            float(q.p.sum()),bool(validate(g,x,q)),bool(r<1.e-7 and b<1.e-7)]


def comparator(g,x):
    bits=np.ones(len(g.plants)*x.T,dtype=int)
    ctl,_=dispatch_controls(g,x,bits,usable=.90)
    q=reserve_controls(g,x,bits,ctl)
    price=25.+1.15*(x.demand-x.renewable)+19*np.minimum(q.backup,10.)+8*np.minimum(q.reserve_shortfall,8.)
    price=np.where(q.spill>1e-5,0.,price)
    ss,dd=cycle_states(g,x,price,1.,1.)
    ds=np.diff(ss,axis=1)
    net=x.demand+np.maximum(ds,0.)/g.eta+np.minimum(ds,0.)*g.eta-np.diff(dd,axis=1)
    ctl,_=dispatch_controls(g,replace(x,demand=net),bits,usable=.90)
    v=reserve_controls(g,x,bits,flex_controls(g,x,ctl,ss,dd))
    a=outcome(g,x,q)
    b=outcome(g,x,v)
    if not (a[-2] and b[-2]):
        raise RuntimeError("Rule comparison plan is not valid")
    return b if b[0]<a[0] and b[1]<=a[1]+1.e-7 and b[2]<=a[2]+1.e-7 else a


def replay(out,seed,ntrain,ntest,starts,epochs,big_only):
    records=[]
    cached={}
    snapshots={}
    def observe(g,test,z,p,mode,nz,t,strong,i):
        models=dict(representation=p.representation,binary=p.binary,continuous=p.continuous)
        np.savez_compressed(out/f"policy_{nz}_{t}_{int(strong)}_{i}_{mode}.npz",**models)
        for x in test:
            k=(nz,t,strong,x.id)
            if k not in cached:
                cached[k]=comparator(g,x)
            bits,controls=p.action(p.embedding(z[x.id]))
            q=decode(g,x,bits,controls)
            v=outcome(g,x,q)
            if not v[-2]:
                raise RuntimeError("Bad neural plan")
            if mode=="frozen":
                snapshots[k,i]=(q.on,q.p,q.charge,q.discharge)
            q0=snapshots[k,i]
            records.append(dict(id=x.id,zones=nz,hours=t,strong=strong,start=i,mode=mode,
                                plan=dict(zip(KEYS,v)),rule=dict(zip(KEYS,cached[k])),
                                binary_difference=int(np.sum(q.on!=q0[0])),
                                power_difference=float(np.abs(q.p-q0[1]).sum()),
                                battery_difference=float((np.abs(q.charge-q0[2])+np.abs(q.discharge-q0[3])).sum())))
    run(out,ntrain,ntest,starts,epochs,seed,True,big_only,observe=observe,
        only_modes=("frozen","masked","mixed"))
    data=[]
    for nz,t,strong,mode in sorted({(x["zones"],x["hours"],x["strong"],x["mode"]) for x in records}):
        rows=[x for x in records if (x["zones"],x["hours"],x["strong"],x["mode"])==(nz,t,strong,mode)]
        data.append(dict(zones=nz,hours=t,strong=strong,mode=mode,n=len(rows),
                         mean={k:float(np.mean([x["plan"][k] for x in rows])) for k in KEYS},
                         rule={k:float(np.mean([x["rule"][k] for x in rows])) for k in KEYS},
                         changed_binary_days=sum(x["binary_difference"]>0 for x in rows),
                         changed_power_days=sum(x["power_difference"]>1.e-7 for x in rows),
                         changed_battery_days=sum(x["battery_difference"]>1.e-7 for x in rows)))
    (out/"full_replay.json").write_text(json.dumps(dict(seed=seed,ntrain=ntrain,
        ntest=ntest,starts=starts,epochs=epochs,summary=data,days=records),indent=2),encoding="utf-8")
    print(json.dumps(data),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--train",type=int,default=24)
    p.add_argument("--test",type=int,default=24)
    p.add_argument("--starts",type=int,default=1)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--big-only",action="store_true")
    a=p.parse_args()
    replay(a.out,a.seed,a.train,a.test,a.starts,a.epochs,a.big_only)

