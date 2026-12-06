"""Solver-free, pre-replay feature traces for a trajectory-feedback gate."""
import argparse,hashlib,json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_trajectory_echo_cache as ec
from .benchmark_native_decoder import T,U,O,WW,SW,C,B,P,PD,SL,Q,PQ,TC,TF,BE,PE,D
tr=ec.tr
m=ec.m
e=ec.e

def features(c,q,p):
    x=q[2];y=p[2]
    n,nt=x[T].shape
    d=c.dyn[:,:,D]
    energy=max(d.sum(),1.)
    root=int(c.topology[-1,0])
    parent={int(v):int(pa) for v,pa,*_ in c.topology}
    branch={}
    for k in range(n):
        v=k
        while parent[v]>=0 and parent[v]!=root:v=parent[v]
        branch[k]=v
    ds=np.abs(y[C]-y[B]-x[C]+x[B])+np.abs(y[P]-y[PD]-x[P]+x[PD])
    dt=np.abs(y[T]-x[T])
    totals={}
    for k,v in branch.items():
        if v!=root:totals[v]=totals.get(v,0.)+float(np.sum(ds[k]+dt[k]))
    chosen=max(totals,key=totals.get) if totals else root
    mask=np.array([branch[k]==chosen for k in range(n)])
    capmax=np.sum(c.st[:,TC])*nt
    cap=max(capmax,1.)
    branchload=max(1.,d[mask].sum())
    sat=np.zeros((n,nt),dtype=float)
    for k,v,l,sg,cp in c.topology:
        if v>=0 and cp>0:sat[int(k)]=np.abs(p[4][int(l)])/cp
    satmask=sat[mask,:]>.95
    out=np.array([
        np.log1p(n),float(mask.mean()),branchload/energy,
        y[T].sum()/energy, y[T,mask].sum()/branchload, (y[O]+y[WW]+y[SW]).sum()/energy,
        (y[O,mask]+y[WW,mask]+y[SW,mask]).sum()/branchload,
        np.log1p(np.sum(y[SL])), np.log1p(np.sum(y[SL,mask])),
        float((sat>.95).mean()),float(satmask.mean()) if satmask.size else 0.,
        ds.sum()/energy,ds[mask].sum()/branchload,dt.sum()/cap,dt[mask].sum()/branchload,
        np.count_nonzero((x[U,mask]>.5)!=(y[U,mask]>.5))/max(1.,mask.sum()*nt),
        np.sum(c.st[mask][:,[BE,PE]])/branchload,
        (x[T].sum()-y[T].sum())/energy,
        (q[0]-p[0])/max(abs(p[0]),1.),
        (p[5][1].sum()-p[5][0].sum())/energy,
        np.log1p(c.costs[1]),np.log1p(c.costs[12])
    ],dtype=float)
    assert np.all(np.isfinite(out))
    physical=float((ds[mask].sum()+dt[mask].sum())/branchload)
    return out,physical

def run(net,recipes,rank,ck,r):
    t0=perf_counter()
    with ec.capture() as raw:
        data,c,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
    base,bm=tr.tail(data,c,q)
    before=perf_counter()
    x,score=features(c,raw[0][2],base)
    feat_time=perf_counter()-before
    before=perf_counter()
    with ec.reuse(raw[0]):
        with tr.echo(base,"joint_branch"):
            data2,c2,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
    fine,fm=tr.tail(data2,c2,q)
    stock=float(np.max(np.abs(fine[2][[Q,PQ],:,-1]-base[2][[Q,PQ],:,-1])))
    accept=tr.allowed(fm,bm,fine,base) and stock<1.e-6
    end=perf_counter()
    return dict(feature=x.tolist(),physical=score,feature_s=feat_time,feedback_s=end-before,
        baseline_s=before-t0-feat_time,base=bm,feedback=fm if accept else bm,accepted=int(accept))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",required=True,type=Path,nargs="+")
    for k in ("checkpoint","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cases=[]
    for p in opt.cohort:cases.extend(json.loads(p.read_bytes())["test"])
    assert len({r["scenario_id"] for r in cases})==len(cases)
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[x["scenario_id"] for x in cases],
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[]
    for i,it in enumerate(cases):
        record=opt.out/(it["scenario_id"]+".json")
        if record.exists():rows.append(json.loads(record.read_bytes()));continue
        row=dict(run(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"])),scenario_id=it["scenario_id"])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,row["accepted"],round(row["base"]["eur"]-row["feedback"]["eur"]),flush=True)
    ans=dict(n=len(rows),accept=sum(r["accepted"] for r in rows),total=sum(r["base"]["eur"]-r["feedback"]["eur"] for r in rows))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2));print(ans,flush=True)

if __name__=="__main__":
    main()
