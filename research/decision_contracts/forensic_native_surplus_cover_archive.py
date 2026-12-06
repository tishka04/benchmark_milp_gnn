"""Offline cost-reference replay for the guarded surplus ranking."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from . import benchmark_native_clean_donor_cover_rank as d
m=d.m

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("archive","prior","checkpoint","out"):
        parser.add_argument("--"+n,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    net,recipes=m.a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    m.clean_offers=d.offers_sparse
    ids=json.loads((opt.archive/"protocol.json").read_bytes())["ids"]
    rows=[]
    for uid in ids:
        prior=opt.prior/(uid+".json")
        if not prior.exists():continue
        r=json.loads((opt.archive/(uid+".json")).read_bytes())
        h=json.loads(prior.read_bytes())
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            assert r["family"]==h["family"] and r["reference_cost"]==h["ref"]
            data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=r["file"],uuid=uid),[],m.CAP)
            p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
            paths=m.prepare(c,14)
            p,_=m.run(c,p,"fill",paths,8)
            base=m.a.verify(data,c,p)
            for k in ("eur","ens","direct_co2_t"):
                assert np.isclose(base[k],h["di"][k],rtol=1.e-10,atol=.001),(uid,k,base[k],h["di"][k])
            s,_=d.rerank(c,p,"old",paths,8)
            z,_=d.rerank(c,p,"cover",paths,8)
            assert np.array_equal(s[2][m.SL],p[2][m.SL]) and np.array_equal(z[2][m.SL],p[2][m.SL])
            a=m.a.verify(data,c,s);b=m.a.verify(data,c,z)
            assert all(y["eur"]<=base["eur"]+1.e-5 and y["direct_co2_t"]<=base["direct_co2_t"]+1.e-5 for y in (a,b))
            use=(b["eur"]<a["eur"]-1.e-6 and b["direct_co2_t"]<=a["direct_co2_t"]+1.e-6)
            row=dict(family=h["family"],ref=h["ref"],bound=h["bound"],proven=h["proven"],
                     base=base,old=a,cover=b,guard=b if use else a,use=use)
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        if len(rows)%10==0:print(len(rows),row["family"],flush=True)
    report={}
    for fam in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==fam]
        c=report[fam]=dict(n=len(rr),proven=sum(r["proven"] for r in rr),guard_uses_cover=sum(r["use"] for r in rr))
        for arm in ("base","old","cover","guard"):
            de=np.array([100*(r[arm]["eur"]-r["ref"])/abs(r["ref"]) for r in rr if abs(r["ref"])>1.])
            ds=np.array([100*(r[arm]["eur"]-r["bound"])/abs(r["bound"]) for r in rr
                         if r["bound"] is not None and np.isfinite(r["bound"]) and abs(r["bound"])>1.])
            c[arm]=dict(gap_med=float(np.median(de)),gap_p90=float(np.quantile(de,.9)),within5=int(sum(de<=5.)),
                        bounds=len(ds),bounded_within5=int(sum(ds<=5.)))
        for arm,base in (("old","base"),("cover","old"),("guard","old"),("guard","base")):
            c[arm+"_vs_"+base]={}
            for k in ("eur","direct_co2_t","ens"):
                v=np.array([r[arm][k]-r[base][k] for r in rr])
                c[arm+"_vs_"+base][k]=dict(med=float(np.median(v)),total=float(sum(v)),wins=int(sum(v< -1.e-6)),losses=int(sum(v>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()