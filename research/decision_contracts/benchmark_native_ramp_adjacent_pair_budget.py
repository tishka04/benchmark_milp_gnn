"""Compare exact single- and two-hour nuclear substitution at a common eight-hour budget."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
from numba import njit
import torch

from .benchmark_native_whole_day_clean_commitment import a,build,CAP
from .benchmark_native_merit_stack_tree import finish
from .native_merit_stack_bracket_kernel import apply_bounded
from .benchmark_native_residual_long_surplus import prepare
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import T,U,N,TM,TR,TP,TU,TF,NC,NK,SL

EPS=1.e-7

@njit(cache=True)
def block_capacity(x,f,st,path,k,j,left,right):
    # All internal transitions are unaffected by the common MW shift.
    # An anchor's startup/shutdown limits only get easier when reducing.
    H=x.shape[2];val=1.e12
    for h in range(left,right):
        if x[U,k,h]<.5:return 0.
        val=min(val,x[T,k,h]-st[k,TM],st[j,NC]-x[N,j,h],room_path(f,path,h))
    prev=st[k,TP] if left==0 else x[T,k,left-1]
    prev_on=st[k,TU] if left==0 else x[U,k,left-1]
    if prev_on>.5:val=min(val,x[T,k,left]-prev+st[k,TR])
    if right<H and x[U,k,right]>.5:
        val=min(val,x[T,k,right-1]-x[T,k,right]+st[k,TR])
    nr=.5*st[j,NC]
    if left>0:val=min(val,x[N,j,left-1]+nr-x[N,j,left])
    if right<H:val=min(val,x[N,j,right]+nr-x[N,j,right-1])
    return max(0.,val)

@njit(cache=True)
def compute(x,f,st,rr,ix,dt,max_size):
    H=x.shape[2]
    values=np.zeros((H,2))
    donors=np.full((H,2,2),-1)
    pairs_only=0
    arcs=0
    for k in range(len(st)):
        if st[k,TF]<=0.:continue
        for ri in ix[k]:
            if ri<0:break
            path=rr[ri];j=int(path[0,0])
            gain=st[k,TF]-st[j,NK]
            if st[j,NC]<=EPS or gain<=EPS:continue
            for h in range(H):
                for size in range(1,max_size+1):
                    end=h+size
                    if end>H:continue
                    cap=block_capacity(x,f,st,path,k,j,h,end)
                    arcs+=1
                    if cap<=EPS:continue
                    if size==2 and block_capacity(x,f,st,path,k,j,h,h+1)<=EPS and block_capacity(x,f,st,path,k,j,h+1,h+2)<=EPS:
                        pairs_only+=1
                    v=cap*dt*gain*size
                    if v>values[h,size-1]+EPS:
                        values[h,size-1]=v
                        donors[h,size-1,0]=k;donors[h,size-1,1]=ri
    return values,donors,pairs_only,arcs

@njit(cache=True)
def select(values,maximum,slots):
    # Exact weighted interval selection of 1/2-hour disjoint offers.
    H=len(values)
    value=np.zeros((H+1,slots+1))
    take=np.zeros((H+1,slots+1),np.int64)
    for h in range(H-1,-1,-1):
        for k in range(1,slots+1):
            value[h,k]=value[h+1,k]
            for w in range(1,min(maximum,k,H-h)+1):
                v0=values[h,w-1]
                expr=v0+value[h+w,k-w]
                if v0>EPS and expr>value[h,k]+EPS:
                    value[h,k]=expr;take[h,k]=w
    selected=[]
    h=0;k=slots
    while h<H and k>0:
        w=take[h,k]
        if w==0:h+=1
        else:
            selected.append((h,w));h+=w;k-=w
    return selected

def correction_blocks(c,p,width,paths,slots):
    x=p[2].copy();f=p[4].copy()
    rr,ix=paths
    pairs_only=0
    # Compute the same candidate menu for both arms. One may use adjacent
    # blocks, the other only single-hour moves; both count a block twice.
    values,donors,pairs_only,scored=compute(x,f,c.st,rr,ix,c.costs[0],2)
    decision=select(values,width,slots)
    gain=0.;shift=0.;ticks=0;pairs=0
    for left,w in decision:
        k,ri=donors[left,w-1]
        path=rr[ri];j=int(path[0,0])
        cap=block_capacity(x,f,c.st,path,k,j,left,left+w)
        if cap<=EPS:continue
        x[T,k,left:left+w]-=cap
        x[N,j,left:left+w]+=cap
        for h in range(left,left+w):send_path(f,path,h,cap)
        change=cap*w*c.costs[0]
        shift+=change;gain+=change*(c.st[k,TF]-c.st[j,NK])
        ticks+=w;pairs+=(w==2)
    return (p[0]-gain,p[1],x,p[3],f,p[5]),dict(pairs=pairs,slots=ticks,scored=scored,
              only_pairs=pairs_only,mwh=shift)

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
    protocol=dict(ids=[p["scenario_id"] for p in cohort],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),slots=8)
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol))
    rows=[]
    for i,it in enumerate(cohort):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in ("base","single","paired")}
            for repeat in range(3):
                arms=("base","single","paired");j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
                    p=finish(c,p)
                    p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=prepare(c,4)
                    zz,info=(p,dict(pairs=0,slots=0,scored=0,only_pairs=0,mwh=0.)) if arm=="base" else correction_blocks(c,p,1 if arm=="single" else 2,paths,8)
                    assert np.array_equal(zz[2][SL],p[2][SL])
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert all(row[k]["eur"]<=row["base"]["eur"]+1.e-5 for k in ("single","paired"))
            assert all(row[k]["direct_co2_t"]<=row["base"]["direct_co2_t"]+1.e-5 for k in ("single","paired"))
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["pairs"],row[k]["only_pairs"]) for k in ("single","paired")],flush=True)
    rep=dict(n=len(rows))
    for arm,base in (("paired","single"),("paired","base"),("single","base")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","mwh","slots","pairs","only_pairs","scored"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
