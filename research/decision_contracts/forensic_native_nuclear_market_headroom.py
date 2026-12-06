"""Evaluation only: attribute clean export constraints after the audited hybrid."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch

from . import benchmark_native_market_nuclear_day as m
from .benchmark_native_decoder import O,WW,SW

EPS=1e-6

def available(c,p):
    x,f,market=p[2],p[4],p[5]
    room=np.maximum(0.,c.costs[12]+market[0]-market[1])
    raw=np.where(c.st[:,m.NK,None]<-c.costs[2]-EPS,np.maximum(0.,c.st[:,m.NC,None]-x[m.N]),0.)
    now=raw.copy()
    ramp=.5*c.st[:,m.NC,None]
    dv=np.diff(x[m.N],axis=1)
    now[:,1:]=np.minimum(now[:,1:],ramp-dv)
    now[:,:-1]=np.minimum(now[:,:-1],ramp+dv)
    unused=np.maximum(0.,x[O])+np.maximum(0.,x[WW])+np.maximum(0.,x[SW])
    root=int(c.topology[-1,0])
    def tree(pool):
        v=pool.copy()
        for i,k,l,sg,cap in c.topology[:-1]:
            i,k,l=int(i),int(k),int(l)
            v[k]+=np.minimum(v[i],np.maximum(0.,cap-sg*f[l]))
        return v[root]
    path=tree(raw)
    ramped=tree(np.maximum(now,0.))
    spills=tree(unused)
    dt=c.costs[0]
    return dict(border_room=float(room.sum()*dt),border_active_hours=int(np.sum(room>EPS)),
                nuclear_raw=float(raw.sum()*dt),
                nuclear_border_no_lines=float(np.minimum(raw.sum(0),room).sum()*dt),
                nuclear_tree_no_border=float(path.sum()*dt),
                nuclear_tree_and_border=float(np.minimum(path,room).sum()*dt),
                nuclear_single_hour_ramp_bound=float(np.minimum(ramped,room).sum()*dt),
                nuclear_joint_spill_bound=float(np.minimum(tree(raw+unused),room).sum()*dt),
                spill_raw=float(unused.sum()*dt),
                spill_tree_no_border=float(spills.sum()*dt),
                spill_tree_and_border=float(np.minimum(spills,room).sum()*dt))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    ck=torch.load(opt.checkpoint,weights_only=True);torch.set_num_threads(1)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    rows=[]
    for it in json.loads(opt.cohort.read_bytes())["test"]:
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],m.CAP)
            p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
            p,_=m.diverse(c,p,"fill",m.prepare(c,14),8)
            m.a.verify(data,c,p)
            row=available(c,p)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(len(rows),row["border_active_hours"],round(row["nuclear_tree_and_border"],3),round(row["spill_tree_and_border"],3),flush=True)
    rep={k:dict(median=median([x[k] for x in rows]),maximum=max(x[k] for x in rows),
                positive=sum(x[k]>EPS for x in rows)) for k in rows[0]}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
