"""Separate resource, route, and ramp limits for routed fossil substitution."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
import numpy as np
from numba import njit
import torch
from .benchmark_native_ramp_adjacent_pair_budget import a,build,CAP,finish,apply_bounded,prepare,room_path,block_capacity
from .benchmark_native_decoder import T,U,N,TM,TF,NC,NK

EPS=1.e-7

@njit(cache=True)
def count(x,f,st,rr,ix):
    H=x.shape[2];potential=np.zeros(4,np.int64);energy=np.zeros(4)
    for k in range(len(st)):
        if not np.any(x[U,k]>.5):continue
        for ri in ix[k]:
            if ri<0:break
            path=rr[ri];j=int(path[0,0])
            if st[j,NC]<=EPS or st[k,TF]<=st[j,NK]+EPS:continue
            for h in range(H):
                if x[U,k,h]<.5:continue
                q=x[T,k,h]
                room=max(0.,st[j,NC]-x[N,j,h])
                if min(q,room)<=EPS:continue
                potential[0]+=1;energy[0]+=min(q,room)
                if min(q-st[k,TM],room)<=EPS:continue
                potential[1]+=1;energy[1]+=min(q-st[k,TM],room)
                cap=room_path(f,path,h)
                if min(q-st[k,TM],room,cap)<=EPS:continue
                potential[2]+=1;energy[2]+=min(q-st[k,TM],room,cap)
                b=block_capacity(x,f,st,path,k,j,h,h+1)
                if b>EPS:potential[3]+=1;energy[3]+=b
    return potential,energy

def main():
    arg=ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        arg.add_argument("--"+k,type=Path,required=True)
    opt=arg.parse_args()
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    opt.out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for i,it in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
            anchor=finish(c,p)
            best,_=apply_bounded(c,anchor,[0.,100.,500.,2000.])
            row={}
            for arm,q in (("before_merit",anchor),("after_merit",best)):
                st=c.st;nuclear=q[2][N]
                p1=np.maximum(0.,st[:,NC,None]-nuclear)
                fossil=np.maximum(0.,q[2][T]-q[2][U]*st[:,TM,None])
                row[arm]=dict(nuclear=float(p1.sum()),fossil=float(fossil.sum()),relaxed=float(np.minimum(p1.sum(0),fossil.sum(0)).sum()))
                for depth in (4,14):
                    p0,e=count(q[2],q[4],st,*prepare(c,depth))
                    row[arm][str(depth)]=dict(n=p0.tolist(),energy=e.tolist())
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["after_merit"]["4"]["n"],row["after_merit"]["14"]["n"],flush=True)
    s={}
    for arm in ("before_merit","after_merit"):
        u=s[arm]={k:median(r[arm][k] for r in rows) for k in ("nuclear","fossil","relaxed")}
        for d in ("4","14"):
            u[d]=dict(scenario_count_by_filter=[sum(r[arm][d]["n"][i]>0 for r in rows) for i in range(4)],
                      opportunities_by_filter=[sum(r[arm][d]["n"][i] for r in rows) for i in range(4)])
    (opt.out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s,flush=True)
if __name__=="__main__":
    main()
