"""Matched eight early / two full checks: six singles plus two disjoint pairs."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

from . import benchmark_native_anticipation_diverse as d

@d.torch.inference_mode()
def select(c,b,z,tr,m,mu,sd,learned,pairs):
    ref=d.correct(c,b,tr)
    menu,x,s=d.programmed(c,b,False)
    if learned and len(menu):
        s=m((d.torch.tensor(x)-mu)/sd).flatten().numpy()
    order=d.np.argsort(-s,kind="stable")[:d.BUDGET]
    admissible=[]
    def screen(ops,v,kind):
        raw=d.dispatch(c,v)
        q=d.correct(c,raw,tr)
        if q[0]<ref[0]-1.e-7 and d.safe(c,ref,q):
            admissible.append((raw,v,q[0],ops,kind))
    n_singles=max(0,len(order)-2) if pairs else len(order)
    for j in order[:n_singles]:
        k,h0,h1=menu[j]
        v=z.copy()
        v[k,h0:h1,0]=-1.5
        screen(((k,h0,h1),),v,"single")
    proposed=0
    if pairs:
        from itertools import combinations
        cand=[]
        for i,j in combinations(range(len(admissible)),2):
            k,a,e=admissible[i][3][0]
            l,f,g=admissible[j][3][0]
            if k!=l and (e<=f or g<=a):
                cand.append((admissible[i][2]+admissible[j][2],i,j))
        for _,i,j in sorted(cand)[:len(order)-n_singles]:
            ops=admissible[i][3]+admissible[j][3]
            v=z.copy()
            for k,h0,h1 in ops:
                v[k,h0:h1,0]=-1.5
            screen(ops,v,"pair")
            proposed+=1
        for j in order[n_singles+proposed:]:
            k,h0,h1=menu[j]
            v=z.copy()
            v[k,h0:h1,0]=-1.5
            screen(((k,h0,h1),),v,"single")
    if not admissible:
        return [],len(order),proposed
    cheapest=min(range(len(admissible)),key=lambda i:admissible[i][2])
    ix=list(dict.fromkeys((cheapest,0,1 if len(admissible)>1 else 0)))[:2]
    return [admissible[i] for i in ix],len(order),proposed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for a in ("out","cohort","checkpoint"):
        p.add_argument("--"+a,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    d.torch.set_num_threads(1)
    net,recipes=d.get_models()
    ck=d.torch.load(opt.checkpoint,weights_only=True)
    m=d.rank_model()
    m.load_state_dict(ck["weights"])
    m.eval()
    mu,sd=ck["mu"],ck["sd"]
    arms=("physical","learned","physical_pair","learned_pair")
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,b,z,tr=d.base(net,r)
        builder=d.build_uc_model(data)
        rec=dict(r)
        k=i%len(arms)
        for arm in arms[k:]+arms[:k]:
            ts=[]
            for _ in range(4):
                t=perf_counter()
                _,c,b,z,tr=d.base(net,r)
                ref=d.tail(c,b,z,recipes,tr)
                q=ref
                chosen,n,npair=select(c,b,z,tr,m,mu,sd,arm.startswith("learned"),arm.endswith("_pair"))
                winner="base"
                for raw,v,_,ops,kind in chosen:
                    candidate=d.tail(c,raw,v,recipes,tr)
                    if candidate[0]<q[0]-1.e-7 and d.safe(c,ref,candidate):
                        q=candidate
                        winner=kind
                ts.append(perf_counter()-t)
            rec[arm]=dict(d.metrics(c,q,float(d.np.median(ts[1:]))),
                          audit=d.audit_physical(data,q,model=builder),
                          proposals=n,pairs=npair,replayed=len(chosen),winner=winner)
        assert len({rec[a]["proposals"] for a in arms})==1
        tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        print(i+1,[(a,rec[a]["winner"],rec[a]["pairs"]) for a in arms],flush=True)
        rows.append(rec)
    rep={"n":len(rows),"max_audit":max(r[a]["audit"] for r in rows for a in arms)}
    for a,b in (("physical_pair","physical"),("learned_pair","learned"),("learned_pair","physical_pair")):
        ab=rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            x=d.np.array([r[a][k]-r[b][k] for r in rows])
            ab[k]=dict(med=float(d.np.median(x)),p90=float(d.np.quantile(x,.9)),
                       wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
        ab["winning_pairs"]=sum(r[a]["winner"]=="pair" for r in rows)
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
