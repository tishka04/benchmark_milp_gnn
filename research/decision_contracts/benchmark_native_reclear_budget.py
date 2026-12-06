"""Schedule all-hour reclears at the same two-hour proposal budget."""
import numpy as np
from .benchmark_native_storage_cycle_menu import menus_fast
from .benchmark_native_storage_cycle_group import m,e,reroute,apply_tree,advance,SL,U,V,BM,PM,Q,PQ
from .native_merit_stack_external_pooled import apply_pooled
from .benchmark_native_decoder import T,O,N,WW,SW,NC,TF,NK
from .benchmark_native_merit_stack_alternating import bands

def choose(c,p,arm):
    x=p[2]
    nt=x.shape[2]
    assert nt==24
    if arm=="early_late":
        return [(h,h+12) for h in range(12)]
    if arm=="alternate":
        return [(h*2,h*2+1) for h in range(12)]
    # Marginal proxy from feasible fossil down room, stranded supply, and scope
    # to change market exchange. Loaded label or LP results are never used.
    th,nu=bands(c,x,0)
    market=p[5][0]-p[5][1]
    fossil=(x[T]-th[0]).sum(0)
    spill=(x[O]+x[WW]+x[SW]).sum(0)
    slack=(nu[1]-x[N]).sum(0)
    score=np.minimum(fossil,spill+slack)*np.mean(c.st[:,TF])+spill*c.costs[4]
    importance=score+np.minimum(fossil,c.costs[12]+market)*max(0.,c.costs[1]-np.mean(c.st[:,TF]))
    rank=np.argsort(-importance,kind="stable")
    if arm=="rank_adjacent":
        return [(int(rank[j]),int(rank[j+1])) for j in range(0,nt,2)]
    return [(int(rank[j]),int(rank[-j-1])) for j in range(12)]

def reclear(c,p,arm):
    if arm=="no_cycle":
        return advance(c,p,menus_fast(c,p,12),"no_cycle")
    pairs=choose(c,p,arm)
    zero=np.zeros(p[2][SL].shape)
    tries=gains=0
    for i,j in pairs:
        assert i!=j
        tries+=1
        trial,ok=apply_pooled(c,p,(i,j),zero)
        if ok and trial[0]<p[0]-1.e-6:
            p=trial;gains+=1
    return p,tries,gains,0.,0

EPS=1.e-7
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[x["scenario_id"] for x in cohort],
        code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=12))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("no_cycle","early_late","alternate","rank_adjacent","rank_spread")
    for i,it in enumerate(cohort):
        record=opt.out/(it["scenario_id"]+".json")
        if record.exists():rows.append(json.loads(record.read_bytes()));continue
        data,c,_,q,_,_=e.replay(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[])
        route=m.prepare(c,14)
        qh,*_=reroute(c,q,("thermal",),route)
        qc,*_=reroute(c,q,("cancel_screened","thermal"),route)
        bm=m.a.verify(data,c,qh); cm=m.a.verify(data,c,qc)
        if cm["eur"]<bm["eur"]-EPS and cm["direct_co2_t"]<=bm["direct_co2_t"]+EPS and np.array_equal(qc[2][SL],qh[2][SL]):
            qh=qc
        p,*_=apply_tree(c,qh,False)
        base=m.a.verify(data,c,p)
        row={"base":dict(base,stage_seconds=0.,tries=0,moved=0.,gains=0,grouped=0)}
        times={a:[] for a in arms}
        for rep in range(3):
            k=(i+rep)%len(arms)
            for a in arms[k:]+arms[:k]:
                t=perf_counter()
                got,tries,gains,vol,grouped=reclear(c,p,a)
                assert np.array_equal(got[2][[U,V,SL,BM,PM]],p[2][[U,V,SL,BM,PM]])
                assert np.array_equal(got[2][[Q,PQ],:,-1],p[2][[Q,PQ],:,-1])
                audit=m.a.verify(data,c,got)
                accepted=(audit["eur"]<base["eur"]-EPS and audit["direct_co2_t"]<=base["direct_co2_t"]+EPS)
                times[a].append(perf_counter()-t)
                row[a]=dict(audit if accepted else base,tries=tries,gains=gains,moved=vol,grouped=grouped,n_candidates=12)
        for a in arms:row[a]["stage_seconds"]=median(times[a][1:])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["base"]["eur"]),row[a]["tries"],row[a]["gains"],row[a]["grouped"]) for a in arms],flush=True)
    summary=dict(n=len(rows))
    for a,b in tuple((a,"base") for a in arms)+tuple((a,"no_cycle") for a in arms[1:]):
        z=summary[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","stage_seconds","tries","moved","grouped"):
            d=np.array([r[a][k]-r[b][k] for r in rows])
            z[k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
                lower=int((d< -1e-6).sum()),higher=int((d>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
