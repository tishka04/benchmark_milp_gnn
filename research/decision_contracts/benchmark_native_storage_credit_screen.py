"""Count where frozen-plan storage-to-export pair opportunities disappear."""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
import torch

from . import benchmark_native_nuclear_storage_credit as b
from .benchmark_native_decoder import C,B,Q,BP,BC,BR,P,PD,PQ,PP,PC,PR,O,WW,SW,N,NK


@njit(cache=True)
def screen(q,f,m,st,par,rr,ix,root,topo,all_depth):
    # Counts of (asset, charge hour, discharge hour) surviving each gate.
    # Frozen margins; each pair is independent. Counts cannot be added as MWh.
    result=np.zeros((2,8),np.int64)
    dt,price,spill,over,market_cap=par[0],par[2],par[4],par[6],par[12]
    nz,H=q.shape[1:]
    eps=.05
    market_room=np.zeros((nz,H))
    for ri in ix[root]:
        if ri<0:
            break
        dst=rr[ri];z=int(dst[0,0])
        for h in range(H):
            market_room[z,h]=b.room_path(f,dst,h)
    if all_depth:
        market_room[root,:]=np.inf
        for i in range(nz-2,-1,-1):
            z,p,segment,sign,cap=topo[i]
            z,p,segment=int(z),int(p),int(segment)
            for h in range(H):
                market_room[z,h]=min(market_room[p,h],max(0.,cap-sign*f[segment,h]))
    for z in range(nz):
        for kind in range(2):
            if kind==0:
                ch,dis,soc,pi,ci,rt=C,B,Q,BP,BC,BR
                ec,ed=par[7],par[8]
            else:
                ch,dis,soc,pi,ci,rt=P,PD,PQ,PP,PC,PR
                ec,ed=par[9],par[10]
            if st[z,pi]<eps or min(ec,ed,st[z,rt])<=0.:
                continue
            ret=st[z,rt];cycle=st[z,ci]
            for hc in range(H):
                if q[ch,z,hc]<eps:
                    continue
                for hd in range(H):
                    if hc==hd or q[dis,z,hd]<eps:
                        continue
                    direction=int(hd<hc)
                    result[direction,0]+=1
                    ratio=ec*ed*ret**(hd-hc)
                    cap=min(q[ch,z,hc],q[dis,z,hd]/ratio)
                    if hc<hd:
                        for h in range(hc,hd):
                            cap=min(cap,max(0.,q[soc,z,h])/(dt*ec*ret**(h-hc)))
                    else:
                        ei=pi+1
                        for h in range(hd,hc):
                            cap=min(cap,max(0.,st[z,ei]-q[soc,z,h])*ed/(dt*ratio*ret**(h-hd)))
                    if cap<eps:
                        continue
                    result[direction,1]+=1
                    if m[0,hc]>1.e-9:
                        continue
                    result[direction,2]+=1
                    cap=min(cap,market_cap-m[1,hc])
                    if cap<eps:
                        continue
                    result[direction,3]+=1
                    cap=min(cap,market_room[z,hc])
                    if cap<eps:
                        continue
                    result[direction,4]+=1
                    raw=False; reach=False; profitable=False
                    for ri in ix[z]:
                        if ri<0:
                            break
                        path=rr[ri];j=int(path[0,0])
                        available=b.room_path(f,path,hd)
                        for si in (O,WW,SW,N):
                            vol=b.nuclear_headroom(q,st,j,hd) if si==N else q[si,j,hd]
                            if vol<eps*ratio:
                                continue
                            raw=True
                            if available<eps*ratio:
                                continue
                            reach=True
                            saved=-price+ratio*(-st[j,NK] if si==N else (over if si==O else spill))+cycle*(1.+ratio)
                            if saved>0.:
                                profitable=True
                    result[direction,5]+=raw
                    result[direction,6]+=reach
                    result[direction,7]+=profitable
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for a in ("cohort","checkpoint","out"):
        parser.add_argument("--"+a,required=True,type=Path)
    parser.add_argument("--all-depth",action="store_true")
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    items=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            memo=b.PathCache()
            data,c,q=b.base_plan(net,recipes,rank,ck,r,memo)
            q=b.extend(c,q,14,memo)
            t,_,_=b.apply_tree(c,q,False)
            q,_,_=b.policy(c,q,memo(c,14),memo(c,4),"bridge",t)
            rr,ix=memo(c,14)
            counts=screen(q[2],q[4],q[5],c.st,c.costs,rr,ix,int(c.topology[-1,0]),c.topology,opt.all_depth)
            row=dict(r,counts=counts.tolist())
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        items.append(row["counts"])
        print(i+1,row["counts"],flush=True)
    a=np.array(items)
    summ=dict(n=len(items),all_depth_export_route=opt.all_depth,direction=["early_charge","late_charge"],gates=["pairs","soc","no_import",
         "market_cap","market_route","source_present_within_14_links","source_deliverable","profitable"],
         total=a.sum(0).tolist(),cases_positive=(a>0).sum(0).tolist())
    (opt.out/"summary.json").write_text(json.dumps(summ,indent=2))
    print(summ,flush=True)


if __name__=="__main__":
    main()