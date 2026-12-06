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

from .benchmark_native_stacked_final_gate import a,prefixes,finish
from .benchmark_native_stacked_early_anchor_guard import dominates
from .benchmark_native_shutdown_online_backup import cover_with_online,cover,fwd,flex
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import T,U,V,SL,TC,TM,TR,TS,TD,TF,TK,TP,TU,Q,PQ,DB
from .benchmark_native_topology_cache import install

EPS=1.e-8
CAP=16


@njit(cache=True)
def start_donor(x,f,st,par,rr,ix,k,left,right,exclude):
    # Enumerate one off-run segment of a reachable standby unit. Project
    # its upper/lower output envelopes including both immutable neighbors.
    H=x.shape[2]
    selected=np.zeros(H)
    best_ri=-1
    best_i,best_e=-1,-1
    best_g,best_mwh,best_score=0.,0.,0.
    dt=par[0]
    for ri in ix[k]:
        if ri<0:break
        path=rr[ri];j=int(path[0,0]);s=st[j]
        if j==k or j==exclude or s[TC]<=EPS or s[TF]>st[k,TF]+EPS:
            continue
        limits=np.zeros(H)
        for h in range(left,right):
            if x[U,j,h]<.5:
                limits[h]=min(s[TC],x[SL,k,h],max(0.,room_path(f,path,h)))
        for i in range(left,right):
            if limits[i]<s[TM]-EPS or limits[i]<=EPS:continue
            u0=s[TU] if i==0 else x[U,j,i-1]
            p0=s[TP] if i==0 else x[T,j,i-1]
            for e in range(i+1,right+1):
                if limits[e-1]<s[TM]-EPS or limits[e-1]<=EPS:break
                u1=x[U,j,e] if e<H else 0.
                p1=x[T,j,e] if e<H else 0.
                lo=np.full(e-i,s[TM])
                hi=limits[i:e].copy()
                hi[0]=min(hi[0],p0+s[TR] if u0>.5 else s[TS])
                if u0>.5:lo[0]=max(lo[0],p0-s[TR])
                if e<H:
                    hi[-1]=min(hi[-1],p1+s[TR] if u1>.5 else s[TD])
                    if u1>.5:lo[-1]=max(lo[-1],p1-s[TR])
                for h in range(1,e-i):
                    hi[h]=min(hi[h],hi[h-1]+s[TR])
                    lo[h]=max(lo[h],lo[h-1]-s[TR])
                for h in range(e-i-2,-1,-1):
                    hi[h]=min(hi[h],hi[h+1]+s[TR])
                    lo[h]=max(lo[h],lo[h+1]-s[TR])
                if np.any(hi+EPS<lo):continue
                vol=hi.sum()*dt
                cost=vol*s[TF]+s[TK]*(1.-u0-u1)
                # Compare how much residual is actually covered, not its
                # hypothetical ENS penalty. A full transaction later decides.
                score=vol*max(1.,st[k,TF]+80.-s[TF])-s[TK]*(1.-u0-u1)
                if score<=best_score+EPS:continue
                best_ri,best_i,best_e=ri,i,e
                best_mwh,best_g,best_score=vol,vol*par[3]-cost,score
                for h in range(i,e):
                    selected[h]=hi[h-i]
    if best_ri<0:return 0.,0.
    path=rr[best_ri];j=int(path[0,0])
    for h in range(best_i,best_e):
        x[T,j,h]=selected[h]
        x[U,j,h]=1.
        x[SL,k,h]=max(0.,x[SL,k,h]-selected[h])
        send_path(f,path,h,selected[h])
    prev=st[j,TU] if best_i==0 else x[U,j,best_i-1]
    for h in range(best_i,min(best_e+1,H)):
        x[V,j,h]=max(0.,x[U,j,h]-prev)
        prev=x[U,j,h]
    return best_g,best_mwh


def menu(c,z):
    x,f=z[2],z[4]
    cut=cover.renewable_cover(x,f,c.topology)
    root=int(c.topology[-1,0])
    H=x.shape[2]
    rr,ix=cover.prepare(c,14)
    out=[]
    for k in range(len(c.st)):
        if k==root or not np.any(x[U,k]>.5):continue
        ngh=[int(rr[j,0,0]) for j in ix[k] if j>=0 and int(rr[j,0,0]) not in (root,k)]
        if not ngh:continue
        nj=np.array(ngh,dtype=int)
        # Screen for actual alternate standby donor without consulting a
        # reference. This is loose; the transactional window verifies flows.
        avail=np.any((x[U,nj]<.5)&(c.st[nj,TC,None]>EPS)&
                     (c.st[nj,TF,None]<=c.st[k,TF]+EPS),axis=0)
        s=c.st[k]
        for l in range(H):
            if x[U,k,l]<.5:continue
            prev=s[TP] if l==0 else x[T,k,l-1]
            if prev>s[TD]+EPS:continue
            for h in range(l+1,H+1):
                if x[U,k,h-1]<.5:break
                if h-l not in (1,3,6,12) and h<H and x[U,k,h]>.5:continue
                if h<H and x[T,k,h]>s[TS]+EPS:continue
                w=x[T,k,l:h];v=w.sum()
                if v<=EPS:continue
                spare=np.minimum(w,cut[k,l:h]);clean=spare.sum()
                miss=w-spare
                if clean<.05*v or miss.sum()<.1 or np.sum(miss*avail[l:h])<.1:continue
                # Reward avoidable fuel plus multiple hours of replacement.
                score=s[TF]*(clean+.15*v)
                out.append((-score,k,l,h))
    return [(k,l,h) for _,k,l,h in sorted(out)]


def trial(c,z,action,rd,rb,enable):
    k,l,h=action
    ok,x,f,g,miss=fwd.direct_prefix(z[2],z[4],c.st,c.costs,*rd,k,l,h)
    if not ok:return z,0.,0.,0.
    blocks=z[3]
    b_mwh=donor=0.
    if miss>EPS:
        x,f,credit,_=fwd.bridge4(x,f,c.st,c.costs,*rb,True,x[SL]>EPS)
        if np.max(x[SL])>EPS:
            x,f,d,_=flex.recharge_later(x,f,c.st,c.costs,*rb)
            credit+=d
        b_mwh=(miss-x[SL].sum())*c.costs[0]
        if np.max(x[SL])>EPS:
            x,f,blocks,d,_=flex.deferral(x,f,blocks,c.st,c.dyn,c.costs,c.block,c.dr_cost,*rb)
            credit+=d
        if np.max(x[SL])>EPS:
            d,_=cover_with_online(x,f,c.st,c.costs,*rd)
            credit+=d
        if enable and np.max(x[SL])>EPS:
            root=int(c.topology[-1,0])
            d,donor=start_donor(x,f,c.st,c.costs,*rd,k,l,h,root)
            credit+=d
        if np.max(x[SL])>EPS:return z,0.,donor,b_mwh
        g+=credit-c.costs[3]*miss*c.costs[0]
    if g<=EPS or x[T].sum()>z[2][T].sum()+1.e-7:return z,0.,donor,b_mwh
    x[SL]=z[2][SL]
    assert np.array_equal(x[[Q,PQ,DB],:,-1],z[2][[Q,PQ,DB],:,-1])
    return (z[0]-g,z[1],x,blocks,f,z[5]),g,donor,b_mwh


def pick_prefix(c,memo,p,q,data):
    p_end=finish(c,p,memo)
    pm=a.verify(data,c,p_end)
    if p is q:return p,p_end,pm
    q_end=finish(c,q,memo)
    qm=a.verify(data,c,q_end)
    return (q,q_end,qm) if dominates(q_end,qm,p_end,pm) else (p,p_end,pm)


def execute(net,recipes,rank,ck,r,arm):
    data,c,memo,p,q=prefixes(net,recipes,rank,ck,r,"stacked")
    prefix,baseline,bm=pick_prefix(c,memo,p,q,data)
    if arm=="strong":return dict(bm,trials=0,proposed=0,donor=0,batt=0,accepted=0)
    with install(memo):
        actions=menu(c,prefix)
        rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    best=prefix
    selected_donor=selected_battery=0.
    proposed=0
    for act in actions[:CAP]:
        cand,_,new_donor,bat=trial(c,prefix,act,rd,rb,arm=="donor")
        proposed+=int(new_donor>EPS)
        if cand[0]<best[0]-EPS:
            best=cand
            selected_donor,selected_battery=new_donor,bat
    stats=dict(trials=min(len(actions),CAP),proposed=proposed,donor=selected_donor,batt=selected_battery,accepted=0)
    if best is prefix:return dict(bm,**stats)
    out=finish(c,best,memo)
    om=a.verify(data,c,out)
    if dominates(out,om,baseline,bm) and om["eur"]<bm["eur"]-EPS:
        stats["accepted"]=1
        return dict(om,**stats)
    return dict(bm,**stats)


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
    arms=("strong","screen","donor")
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
            assert row["screen"]["trials"]==row["donor"]["trials"]
            for arm in arms:row[arm]["seconds"]=median(times[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(arm,round(row[arm]["eur"]-row["strong"]["eur"]),row[arm]["proposed"],row[arm]["accepted"]) for arm in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("donor","screen"),("donor","strong"),("screen","strong")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    rep["stats"]={arm:{k:sum(r[arm][k] for r in rows) for k in ("trials","proposed","donor","batt","accepted")} for arm in arms}
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()