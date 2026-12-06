"""Joint full-day fossil status and routed nuclear replacement on a signed tree."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_ramp_adjacent_pair_budget import a,build,CAP,finish,apply_bounded,prepare,room_path,send_path
from .benchmark_native_decoder import T,U,V,N,TM,TR,TS,TD,TP,TU,TF,TK,NC,NK,SL
EPS=1.e-7


from .benchmark_native_routed_nuclear_diversify import run as diverse
from .benchmark_native_export_nuclear import nuclear_headroom

@njit(cache=True)
def route_export(c_top,x0,f0,m0,st,pa,mode):
    x,f,m=x0.copy(),f0.copy(),m0.copy()
    n,H=x[N].shape
    parent=np.empty(n,np.int64);line=np.empty(n,np.int64)
    sign=np.empty(n);cap=np.empty(n)
    for k,j,l,s,c in c_top:
        i=int(k);parent[i]=int(j);line[i]=int(l);sign[i]=s;cap[i]=c
    border=pa[12]
    price=-pa[2]
    shift=np.zeros((n,H))
    order=np.argsort(st[:,NK])
    amount=0.;gain=0.;offers=0
    for z in order:
        if st[z,NC]<=EPS or st[z,NK]>=price-EPS:continue
        offers+=1
        ramp=.5*st[z,NC]
        d=shift[z]
        for h in range(H):
            limit=min(st[z,NC]-x[N,z,h],border+m[0,h]-m[1,h])
            k=z
            while parent[k]>=0:
                limit=min(limit,cap[k]-sign[k]*f[line[k],h]);k=parent[k]
            if mode==0:limit=min(limit,nuclear_headroom(x,st,z,h))
            d[h]=max(0.,limit)
        if mode==1:
            for h in range(1,H):
                d[h]=min(d[h],d[h-1]+max(0.,ramp+x[N,z,h-1]-x[N,z,h]))
            for h in range(H-2,-1,-1):
                d[h]=min(d[h],d[h+1]+max(0.,ramp+x[N,z,h+1]-x[N,z,h]))
        for h in range(H):
            if d[h]<=EPS:continue
            val=d[h];x[N,z,h]+=val;amount+=val
            gain+=val*(price-st[z,NK])*pa[0]
            net=m[1,h]-m[0,h]+val
            m[1,h]=max(net,0.);m[0,h]=max(-net,0.)
            m[2,h]=net<0.
            k=z
            while parent[k]>=0:
                f[line[k],h]+=sign[k]*val;k=parent[k]
    return x,f,m,gain,amount*pa[0],offers

def run(c,p,arm,paths,budget):
    if arm=="old" or abs(c.costs[1]+c.costs[2])>1.e-7:
        return p,dict(checks=0,accepted=0,mwh=0.,off=0)
    x,f,m,g,v,offers=route_export(c.topology,p[2],p[4],p[5],c.st,c.costs,int(arm=="day"))
    return (p[0]-g,p[1],x,p[3],f,m),dict(checks=offers,accepted=int(v>EPS),mwh=v,off=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("cohort","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    ck=torch.load(opt.checkpoint,weights_only=True)
    torch.set_num_threads(1)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=a.d.get_models()
    cohort=json.loads(opt.cohort.read_bytes())["test"]
    protocol=dict(ids=[p["scenario_id"] for p in cohort],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=8,depth=14)
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol))
    rows=[]
    arms=("old","hour","day")
    for i,it in enumerate(cohort):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
                    p=finish(c,p)
                    p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=prepare(c,protocol["depth"])
                    p,_=diverse(c,p,"fill",paths,protocol["budget"])
                    zz,info=run(c,p,arm,paths,protocol["budget"])
                    assert np.array_equal(zz[2][SL],p[2][SL])
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["old"]["eur"]+1.e-5 for k in arms[1:])
            assert all(row[k]["direct_co2_t"]<=row["old"]["direct_co2_t"]+1.e-5 for k in arms[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["old"]["eur"]),row[k]["accepted"],row[k]["off"]) for k in arms[1:]],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("hour","old"),("day","old"),("day","hour")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","checks","accepted","off","gross_exports","gross_imports"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
