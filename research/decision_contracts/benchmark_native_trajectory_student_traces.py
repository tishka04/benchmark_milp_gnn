"""Solver-free request-level teacher traces. Only development inputs are admitted."""
from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import benchmark_native_trajectory_echo_cache as ec
from .benchmark_native_decoder import T,U,O,C,B,P,PD,Q,PQ,SL,TC,BP,PP
tr=ec.tr
m=ec.m
e=ec.e


def features(c,raw,y):
    # Reconstructible from the initial frozen predictor and decoder alone.
    n,nt,channels=y.shape
    scale=1000.
    a=raw[2]
    phys=np.stack([a[T]/scale, a[U], a[O]/scale, a[SL]/scale,
                   (a[C]-a[B])/scale,(a[P]-a[PD])/scale],axis=-1)
    static=np.broadcast_to(c.st[:,None,[TC,BP,PP]]/scale,(n,nt,3))
    tm=np.broadcast_to(np.arange(nt)[None,:,None]/max(1,nt-1),(n,nt,1))
    own=np.concatenate((np.asarray(y),c.x,phys,static,tm),axis=-1)
    # Share context over a whole root branch while keeping variable zone counts.
    root=int(c.topology[-1,0])
    parent={int(v):int(p) for v,p,*_ in c.topology}
    branch=[]
    for u in range(n):
        while parent[u]>=0 and parent[u]!=root:
            u=parent[u]
        branch.append(u)
    ids=np.array(branch,dtype=int)
    pool=np.empty_like(own)
    for k in np.unique(ids):
        mask=ids==k
        pool[mask]=own[mask].mean(axis=0)
    x=np.concatenate((own,pool,np.broadcast_to(own.mean(axis=0,keepdims=True),own.shape)),axis=-1)
    assert np.isfinite(x).all()
    return x


@contextmanager
def record_dispatch():
    original=m.a.d.dispatch
    first=[]
    def traced(c,y):
        if not first:
            first.append((c,np.asarray(y).copy()))
        return original(c,y)
    m.a.d.dispatch=traced
    try:
        yield first
    finally:
        m.a.d.dispatch=original


def run(net,recipes,rank,ck,r):
    with ec.capture() as raw:
        data,c,_,p,_,_=e.replay(net,recipes,rank,ck,r,[])
    assert len(raw)==1
    base,bm=tr.tail(data,c,p)
    d0,c0,q0,y0,_=raw[0]
    with ec.reuse(raw[0]),record_dispatch() as inp,tr.echo(base,"joint_branch"):
        d2,c2,_,p2,_,_=e.replay(net,recipes,rank,ck,r,[])
    assert len(inp)==1 and inp[0][0] is c0
    y2=inp[0][1]
    assert np.array_equal(y0[...,4:],y2[...,4:])
    assert np.isfinite(y2).all()
    p2,s=tr.tail(d2,c2,p2)
    stock=float(np.max(np.abs(p2[2][[Q,PQ],:,-1]-base[2][[Q,PQ],:,-1])))
    accept=tr.allowed(s,bm,p2,base) and stock<1.e-6
    residual=np.asarray(y2[...,:4],dtype=np.float64)-np.asarray(y0[...,:4],dtype=np.float64)
    assert np.any(residual) or not accept
    return dict(x=features(c0,q0,y0),raw_request=y0,teacher_residual=residual,
                target=residual if accept else np.zeros_like(residual),accepted=bool(accept),
                savings=float(bm["eur"]-s["eur"]),co2_saving=float(bm["direct_co2_t"]-s["direct_co2_t"]),
                ens_saving=float(bm["ens"]-s["ens"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",required=True,nargs="+",type=Path)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    opt=parser.parse_args()
    # Hard separation: these are the already-designated development seeds.
    allowed={"cohort_871693","cohort_871694","cohort_871695"}
    assert all(p.parent.name in allowed for p in opt.cohort)
    cases=[row for p in opt.cohort for row in json.loads(p.read_bytes())["test"]]
    ids=[r["scenario_id"] for r in cases]
    assert len(set(ids))==len(ids)
    opt.out.mkdir(exist_ok=True,parents=True)
    spec=dict(ids=ids, code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              checkpoint=hashlib.sha256(opt.checkpoint.read_bytes()).hexdigest(),
              labels="audited arithmetic feedback only")
    protocol=opt.out/"protocol.json"
    if protocol.exists():
        assert json.loads(protocol.read_bytes())==spec
    else:
        protocol.write_text(json.dumps(spec,indent=2))
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    accepted=0
    for i,r in enumerate(cases,1):
        output=opt.out/(r["scenario_id"]+".npz")
        if output.exists():
            with np.load(output) as old:
                accepted+=int(old["accepted"])
            continue
        row=run(net,recipes,rank,ck,dict(file=r["path"],uuid=r["scenario_id"]))
        tmp=output.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez_compressed(file,**row)
        tmp.replace(output)
        accepted+=int(row["accepted"])
        print(i, "accepted" if row["accepted"] else "rejected", round(row["savings"]),flush=True)
    (opt.out/"summary.json").write_text(json.dumps(dict(n=len(cases),accepted=accepted),indent=2))


if __name__=="__main__":
    main()
