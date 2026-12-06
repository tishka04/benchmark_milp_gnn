"""Skip expensive tail exactly when invariant constraints already fail."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from . import benchmark_native_trajectory_echo_cache as ec
from .benchmark_native_decoder import Q,PQ,SL
tr=ec.tr
m=ec.m
e=ec.e

def test(net,recipes,rank,ck,r,screen):
    start=perf_counter()
    with ec.capture() as src:
        data,c,_,raw,_,_=e.replay(net,recipes,rank,ck,r,[])
    base,bm=tr.tail(data,c,raw)
    first=perf_counter()
    with ec.reuse(src[0]):
        with tr.echo(base,"joint_branch"):
            data2,c2,_,q,_,_=e.replay(net,recipes,rank,ck,r,[])
    service=bool(np.any(q[2][SL]>base[2][SL]+1.e-7))
    stock=float(np.max(np.abs(q[2][[Q,PQ],:,-1]-base[2][[Q,PQ],:,-1])))
    reject=service or stock>=1.e-6
    if screen and reject:
        accept=False;p=base;s=bm
    else:
        z,s0=tr.tail(data2,c2,q)
        # Each operation in tail must leave the pre-screened quantities exact.
        assert np.array_equal(z[2][[Q,PQ],:,-1],q[2][[Q,PQ],:,-1])
        assert np.array_equal(z[2][SL],q[2][SL])
        accept=tr.allowed(s0,bm,z,base) and stock<1.e-6
        if accept:
            assert not reject
            p=z;s=s0
        else:p=base;s=bm
    end=perf_counter()
    h=hashlib.sha256()
    for a in p[2:]:h.update(a.tobytes())
    return dict(s,e2e=end-start,replay=end-first,anchor=first-start,accepted=int(accept),
                service_failed=int(service),stock_failed=int(stock>=1.e-6),skip=int(reject),
                final_digest=h.hexdigest())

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
                name="screen" if a else "original"
                z=test(net,recipes,rank,ck,r,a);row[name]=z
                times.setdefault(name,[]).append(z)
        assert row["screen"]["final_digest"]==row["original"]["final_digest"], i
        for k in ("accepted","eur","ens","direct_co2_t","skip"):
            assert row["screen"][k]==row["original"][k],(i,k)
        for a,t in times.items():
            for k in ("e2e","replay","anchor"):row[a][k]=median(x[k] for x in t[1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,round((row["screen"]["e2e"]-row["original"]["e2e"])*1000),row["screen"]["skip"],flush=True)
    ans=dict(n=len(rows),same=sum(r["screen"]["final_digest"]==r["original"]["final_digest"] for r in rows),
             skipped=sum(r["screen"]["skip"] for r in rows),service=sum(r["screen"]["service_failed"] for r in rows),
             stock=sum(r["screen"]["stock_failed"] for r in rows),wins=sum(r["screen"]["accepted"] for r in rows))
    for k in ("e2e","replay","anchor","eur","ens","direct_co2_t"):
        d=np.array([r["screen"][k]-r["original"][k] for r in rows])
        ans[k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
            lower=int((d< -1.e-6).sum()),higher=int((d>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2));print(ans,flush=True)

if __name__=="__main__":
    main()
