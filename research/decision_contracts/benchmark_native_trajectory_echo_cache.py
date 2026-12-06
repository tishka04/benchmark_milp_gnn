"""Reuse frozen neural proposal inputs instead of reloading them for feedback."""
import argparse,hashlib,json
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_trajectory_trust_precision as tr
from .benchmark_native_decoder import Q,PQ
m=tr.m
e=tr.e

@contextmanager
def capture():
    original=m.a.d.base
    snapshots=[]
    def invoke(net,r):
        b=original(net,r)
        d,c,q,y,t=b
        # The edited request is copied inside echo; snapshot original arrays
        # before later proposal stages can repurpose them.
        qc=tuple(v.copy() if isinstance(v,np.ndarray) else v for v in q)
        snapshots.append((d,c,qc,y.copy(),t))
        return b
    m.a.d.base=invoke
    try:yield snapshots
    finally:m.a.d.base=original

@contextmanager
def reuse(snapshot):
    original=m.a.d.base
    def saved(net,r):
        if r["scenario_id"]!=snapshot[0].scenario_id:raise ValueError("wrong scenario")
        return snapshot
    m.a.d.base=saved
    try:yield
    finally:m.a.d.base=original

def test(net,recipes,rank,ck,r,cached):
    start=perf_counter()
    if cached:
        with capture() as src:
            data,c,_,raw,_,_=e.replay(net,recipes,rank,ck,r,[])
        assert len(src)==1
    else:
        data,c,_,raw,_,_=e.replay(net,recipes,rank,ck,r,[])
    base,bm=tr.tail(data,c,raw)
    first=perf_counter()
    if cached:
        with reuse(src[0]):
            with tr.echo(base,"joint_branch") as changes:
                data2,c2,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
    else:
        with tr.echo(base,"joint_branch") as changes:
            data2,c2,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
    p,s=tr.tail(data2,c2,q)
    stock=float(np.max(np.abs(p[2][[Q,PQ],:,-1]-base[2][[Q,PQ],:,-1])))
    accept=tr.allowed(s,bm,p,base) and stock<1.e-6
    end=perf_counter()
    h=hashlib.sha256()
    for a in p[2:]:h.update(a.tobytes())
    return dict(s if accept else bm,e2e=end-start,replay=end-first,anchor=first-start,accepted=int(accept),
                raw_eur=s["eur"]-bm["eur"],raw_co2=s["direct_co2_t"]-bm["direct_co2_t"],raw_digest=h.hexdigest())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[x["scenario_id"] for x in cases],
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[]
    for i,it in enumerate(cases):
        record=opt.out/(it["scenario_id"]+".json")
        if record.exists():rows.append(json.loads(record.read_bytes()));continue
        row={};times={}
        r=dict(file=it["path"],uuid=it["scenario_id"])
        for rep in range(3):
            for a in ((False,True) if (i+rep)%2==0 else (True,False)):
                name="cached" if a else "original"
                z=test(net,recipes,rank,ck,r,a);row[name]=z
                times.setdefault(name,[]).append(z)
        assert row["cached"]["raw_digest"]==row["original"]["raw_digest"], i
        for k in ("accepted","eur","ens","direct_co2_t","raw_eur","raw_co2"):
            assert row["cached"][k]==row["original"][k],(i,k)
        for a,t in times.items():
            for k in ("e2e","replay","anchor"):row[a][k]=median(x[k] for x in t[1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,round((row["cached"]["e2e"]-row["original"]["e2e"])*1000),row["cached"]["accepted"],flush=True)
    ans=dict(n=len(rows),same=sum(r["cached"]["raw_digest"]==r["original"]["raw_digest"] for r in rows))
    for k in ("e2e","replay","anchor","eur","ens","direct_co2_t"):
        d=np.array([r["cached"][k]-r["original"][k] for r in rows])
        ans[k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
            lower=int((d< -1.e-6).sum()),higher=int((d>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2));print(ans,flush=True)

if __name__=="__main__":
    main()
