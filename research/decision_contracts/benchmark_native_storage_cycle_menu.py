"""Exact top-four per-asset cycle enumeration, tested against scalar menus."""
from numba import njit
import numpy as np
from .benchmark_native_storage_cycle_group import ASSETS,prices,EPS

@njit(cache=True)
def local_top(x,st,par,band,asset):
    cc,dd,soc,mode,cap_p,cap_e,ret,cy,ec,ed=asset
    nt=x.shape[2];n=len(st)
    out=np.zeros((n,4,4))
    out[:,:,0]=np.inf
    dt=par[0];eta_c=par[ec];eta_d=par[ed]
    for z in range(n):
        en=st[z,cap_e];power=st[z,cap_p];rho=st[z,ret]
        if en<=EPS or power<=EPS or not 0.<rho<=1.:continue
        for i in range(nt-1):
            if x[mode,z,i]<.5:continue
            plus=np.inf;minus=np.inf
            for j in range(i+1,nt):
                scale=dt*eta_c*rho**(j-i-1)
                plus=min(plus,(en-x[soc,z,j-1])/scale)
                minus=min(minus,x[soc,z,j-1]/scale)
                if x[mode,z,j]>.5:continue
                rate=eta_c*eta_d*rho**(j-i)
                if rate<=EPS:continue
                for sg in (-1,1):
                    u=sg*(rate*band[z,j]-band[z,i]-(1.+rate)*st[z,cy])
                    if u<=EPS:continue
                    if sg>0:
                        q=min(power-x[cc,z,i],(power-x[dd,z,j])/rate,plus)
                    else:
                        q=min(x[cc,z,i],x[dd,z,j]/rate,minus)
                    if q<.1:continue
                    score=-q*u
                    for k in range(4):
                        if score>=out[z,k,0]:continue
                        for t in range(3,k,-1):
                            out[z,t]=out[z,t-1]
                        out[z,k,0]=score;out[z,k,1]=i;out[z,k,2]=j;out[z,k,3]=sg
                        break
    return out

def menus_fast(c,p,budget):
    band=prices(c,p)
    x=p[2]
    parent={int(z):int(pa) for z,pa,*_ in c.topology}
    root=int(c.topology[-1,0])
    def branch(z):
        k=z
        while parent[k]>=0 and parent[k]!=root:k=parent[k]
        return k
    menus={}
    for a,asset in enumerate(ASSETS):
        all_opts=local_top(x,c.st,c.costs,band,asset)
        for z,local in enumerate(all_opts):
            for neg,c0,d0,sign in local:
                if not np.isfinite(neg):break
                key=(int(c0),int(d0),branch(z))
                menus.setdefault(key,[]).append((float(neg),z,a,int(sign)))
    output=[]
    for key,v in menus.items():
        seen=set();opts=[]
        for neg,z,a,sg in sorted(v):
            if z in seen:continue
            seen.add(z);opts.append((neg,z,a,sg))
            if len(opts)==4:break
        output.append((sum(x[0] for x in opts),key,opts))
    return sorted(output)[:budget]

from .benchmark_native_storage_cycle_group import m,e,reroute,apply_tree,menus,advance,SL,U,V,BM,PM,Q,PQ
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
    rows=[];arms=("no_cycle","single","fast_single")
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
                opts=menus_fast(c,p,12) if a=="fast_single" else menus(c,p,12)
                got,tries,gains,vol,grouped=advance(c,p,opts,"single" if a=="fast_single" else a)
                assert np.array_equal(got[2][[U,V,SL,BM,PM]],p[2][[U,V,SL,BM,PM]])
                assert np.array_equal(got[2][[Q,PQ],:,-1],p[2][[Q,PQ],:,-1])
                audit=m.a.verify(data,c,got)
                accepted=(audit["eur"]<base["eur"]-EPS and audit["direct_co2_t"]<=base["direct_co2_t"]+EPS)
                times[a].append(perf_counter()-t)
                row[a]=dict(audit if accepted else base,tries=tries,gains=gains,moved=vol,grouped=grouped,n_candidates=len(opts))
        for a in arms:row[a]["stage_seconds"]=median(times[a][1:])
        before=menus(c,p,12);after=menus_fast(c,p,12)
        signature=lambda v: [(key,[u[1:] for u in vals]) for _,key,vals in v]
        row["menu_equal"]=signature(before)==signature(after)
        for key in ("eur","ens","direct_co2_t","tries","moved","gains"):
            assert abs(row["single"][key]-row["fast_single"][key])<1.e-6, (key,it["scenario_id"],row["menu_equal"])
        tmp=record.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(record);rows.append(row)
        print(i+1,[(a,round(row[a]["eur"]-row["base"]["eur"]),row[a]["tries"],row[a]["gains"],row[a]["grouped"]) for a in arms],flush=True)
    summary=dict(n=len(rows),menu_equal=sum(r["menu_equal"] for r in rows))
    for a,b in tuple((a,"base") for a in arms)+(("fast_single","single"),("fast_single","no_cycle"),("single","no_cycle")):
        z=summary[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","stage_seconds","tries","moved","grouped"):
            d=np.array([r[a][k]-r[b][k] for r in rows])
            z[k]=dict(med=float(np.median(d)),p90=float(np.quantile(d,.9)),total=float(d.sum()),
                lower=int((d< -1e-6).sum()),higher=int((d>1e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
