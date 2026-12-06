"""Pilot a paired off-window and standby donor start after storage balancing."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from numba import njit
from .benchmark_native_joint_donor_storage import a,prefixes,finish,dominates,cover,install,menu,trial,EPS,CAP,pick_prefix
from .benchmark_native_decoder import T,U,SL,TC,TF,TD,TS,TP


@njit(cache=True)
def scan(x, f, st, cut, rr, ix, root, fixed):
    n,H=x[T].shape
    out=np.empty((n*H*(H+1)//2,4))
    m=0
    for k in range(n):
        if k==root or not np.any(x[U,k]>.5):continue
        avail=np.zeros(H,np.bool_)
        for ri in ix[k]:
            if ri<0:break
            j=int(rr[ri,0,0])
            if j==root or j==k or st[j,TC]<=EPS or st[j,TF]>st[k,TF]+EPS:continue
            for h in range(H):
                avail[h]=avail[h] or x[U,j,h]<.5
        for l in range(H):
            if x[U,k,l]<.5:continue
            prev=st[k,TP] if l==0 else x[T,k,l-1]
            if prev>st[k,TD]+EPS:continue
            v=clean=miss=possible=0.
            for j in range(l,H):
                h=j+1
                if x[U,k,j]<.5:break
                w=x[T,k,j];free=cut[k,j]
                # Explicit fixed [1,0] and [1,-1] hidden weights and
                # [1,-1] readout: the final difference is exactly min(w,free).
                supply=w-max(0.,w-free) if fixed else min(w,free)
                v+=w;clean+=supply;miss+=w-supply
                if avail[j]:possible+=w-supply
                if h-l not in (1,3,6,12) and h<H and x[U,k,h]>.5:continue
                if h<H and x[T,k,h]>st[k,TS]+EPS:continue
                if v<=EPS or clean<.05*v or miss<.1 or possible<.1:continue
                out[m,0]=-st[k,TF]*(clean+.15*v)
                out[m,1]=k;out[m,2]=l;out[m,3]=h
                m+=1
    return out[:m]


def fast_menu(c,p,rr,ix,fixed):
    x,f=p[2],p[4]
    cut=cover.renewable_cover(x,f,c.topology)
    root=int(c.topology[-1,0])
    out=scan(x,f,c.st,cut,rr,ix,root,fixed)
    idx=np.lexsort((out[:,3],out[:,2],out[:,1],out[:,0]))[:CAP]
    return [tuple(map(int,r[1:])) for r in out[idx]]


def execute(net,recipes,rank,ck,r,arm):
    data,c,memo,p,q=prefixes(net,recipes,rank,ck,r,"stacked")
    prefix,best,bm=pick_prefix(c,memo,p,q,data)
    w=prefix
    with install(memo):
        t=perf_counter()
        if arm=="ordinary":
            actions=menu(c,prefix)[:CAP]
            rd=cover.prepare(c,14)
        else:
            rd=cover.prepare(c,14)
            actions=fast_menu(c,prefix,*rd,arm=="fixed")
        rb=cover.prepare(c,8)
        stage=perf_counter()-t
    for act in actions:
        z,*_=trial(c,prefix,act,rd,rb,False)
        if z[0]<w[0]-EPS:w=z
    score=bm
    if w is not prefix:
        z=finish(c,w,memo)
        zm=a.verify(data,c,z)
        if dominates(z,zm,best,bm) and zm["eur"]<bm["eur"]-EPS:
            best,score=z,zm
    digest=hashlib.sha256()
    for comp in best[2:]:
        digest.update(comp.tobytes())
    return dict(score,stage=stage,trials=len(actions),actions=actions,plan=digest.hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    records=json.loads(opt.cohort.read_bytes())["test"]
    ids=[r["scenario_id"] for r in records]
    assert len(set(ids))==len(ids)==24
    protocol=dict(ids=ids,script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=CAP)
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    torch.set_num_threads(1)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    arms=("ordinary","compiled","fixed")
    rows=[]
    for i,it in enumerate(records):
        uid=it["scenario_id"]
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            r=dict(file=it["path"],uuid=uid)
            row={};times={arm:[] for arm in arms}
            for h in range(3):
                j=(i+h)%3
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    row[arm]=execute(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[row[k]["plan"]==row["ordinary"]["plan"] for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("compiled","ordinary"),("fixed","ordinary"),("fixed","compiled")):
        d=rep[arm+"_vs_"+base]={}
        d["same_plan"]=sum(r[arm]["plan"]==r[base]["plan"] for r in rows)
        d["same_menu"]=sum(r[arm]["actions"]==r[base]["actions"] for r in rows)
        for k in ("eur","ens","direct_co2_t","seconds","stage"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()