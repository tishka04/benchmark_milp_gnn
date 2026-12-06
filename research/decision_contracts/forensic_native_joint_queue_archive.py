"""Quality-only replay of matched single and batched shutdowns against saved reference."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from . import benchmark_native_joint_queue_batch as e


def replay(net,recipes,rank,ck,r):
    data,c,memo,p,q=e.prefixes(net,recipes,rank,ck,r,"stacked")
    metrics=lambda z:e.a.d.metrics(c,z,0.)
    prefix,baseline,bm=e.selection(c,memo,p,q,metrics)
    with e.install(memo):
        rd,rb=e.cover.prepare(c,14),e.cover.prepare(c,8)
        menu=e.fast_menu(c,prefix,*rd,False)
    one=batch=prefix
    for act in menu:
        cand,*_=e.trial(c,prefix,act,rd,rb,False)
        if cand[0]<one[0]-e.EPS:one=cand
        cand,*_=e.trial(c,batch,act,rd,rb,False)
        if cand[0]<batch[0]-e.EPS:batch=cand
    best_plan=baseline
    scores=dict(strong=e.a.verify(data,c,baseline))
    for label,q in (("single",one),("batch",batch)):
        scores[label]=scores["strong"]
        if q is prefix:continue
        w=e.finish(c,q,memo)
        wm=e.a.verify(data,c,w)
        if e.dominates(w,wm,baseline,bm) and wm["eur"]<bm["eur"]-e.EPS:
            scores[label]=wm
            step=(best_plan,scores.get("guarded_both",scores["strong"]))
            if e.dominates(w,wm,*step) and wm["eur"]<step[1]["eur"]-e.EPS:
                best_plan=w
                scores["guarded_both"]=wm
    return dict(scores,guarded_both=scores.get("guarded_both",scores["strong"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","expected","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    net,recipes=e.a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=e.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    ids=json.loads((opt.archive/"protocol.json").read_bytes())["ids"]
    rows=[]
    for uid in ids:
        r=json.loads((opt.archive/(uid+".json")).read_bytes())
        if r["family"] not in ("high_criticality_scenarios","persona_mathematician_scenarios"):
            continue
        dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            exp=json.loads((opt.expected/(uid+".json")).read_bytes())
            arms=replay(net,recipes,rank,ck,r)
            assert abs(arms["strong"]["eur"]-r["reference_cost"]-exp["eur"])<.001
            row=dict(family=r["family"],uuid=uid,proven=r["reference_certified"],ref=r["reference_cost"],**arms)
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        if len(rows)%10==0:print(len(rows),row["family"],flush=True)
    report={}
    for f in sorted({r["family"] for r in rows}):
        rr=[r for r in rows if r["family"]==f]
        ans=report[f]=dict(n=len(rr),proven=sum(r["proven"] for r in rr))
        for arm in ("strong","single","batch","guarded_both"):
            d=ans[arm]={}
            g=np.array([100*(r[arm]["eur"]-r["ref"])/abs(r["ref"]) for r in rr if abs(r["ref"])>1.])
            d["gap_median_pct"]=float(np.median(g))
            d["gap_p90_pct"]=float(np.quantile(g,.9))
            d["within_5pct"]=int(np.count_nonzero(g<=5.))
            for k in ("eur","ens","direct_co2_t"):
                z=np.array([r[arm][k]-r["strong"][k] for r in rr])
                d[k]=dict(med=float(np.median(z)),total=float(z.sum()),lower=int(sum(z< -1.e-6)),higher=int(sum(z>1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()