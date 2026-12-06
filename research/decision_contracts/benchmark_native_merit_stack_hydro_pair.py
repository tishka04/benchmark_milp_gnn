"""Test paired hydro retiming using a cost-clearing tree at the two affected hours."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch

from .native_merit_stack_external import apply_injection,a,build,CAP,finish
from .native_merit_stack_bracket_kernel import apply_bounded
from .benchmark_native_decoder import H,HQ,HC,HE,O,WW,SW,T,N,TF,NK,SL
EPS=1.e-7

def prices(c,p):
    x=p[2]
    band=np.where(x[T]>EPS,c.st[:,TF,None],np.where(x[N]>EPS,c.st[:,NK,None],0.))
    band=np.where(x[WW]+x[SW]>EPS,-c.costs[4],band)
    band=np.where(x[O]>EPS,-c.costs[6],band)
    root=int(c.topology[-1,0])
    band[root]=np.where(p[5][1]<c.costs[12]-EPS,np.maximum(band[root],c.costs[1]),band[root])
    raw=band.copy()
    # Existing signed headroom is a necessary delivery condition. This
    # ranking only; the simultaneous merit trial performs the actual audit.
    for _ in range(2):
        band=raw.copy()
        for z,pa,l,sg,cap in c.topology:
            if pa<0:continue
            z,pa,l=int(z),int(pa),int(l)
            f=sg*p[4][l]
            band[z]=np.maximum(band[z],np.where(cap-f>2.,raw[pa],band[z]))
            band[pa]=np.maximum(band[pa],np.where(cap+f>2.,raw[z],band[pa]))
        raw=band
    return band

def reservoir_slack(c,p,z,source,sink):
    if c.st[z,HE]<=EPS:return 0.
    dt=c.costs[0]
    x=p[2];q=x[HQ,z]
    maxdelta=min(x[H,z,source],c.st[z,HC]-x[H,z,sink])
    if source<sink:
        maxdelta=min(maxdelta,(c.st[z,HE]-q[source:sink].max())/dt)
    elif sink<source:
        maxdelta=min(maxdelta,q[sink:source].min()/dt)
    else:return 0.
    return max(0.,maxdelta)

def menu(c,p,n):
    px=prices(c,p)
    options=[]
    for z in np.flatnonzero(c.st[:,HE]>EPS):
        local=[]
        for source in np.flatnonzero(p[2][H,z]>EPS):
            for sink in np.flatnonzero(px[z]>px[z,source]+EPS):
                if abs(int(source)-int(sink))<2:continue
                delta=reservoir_slack(c,p,z,source,sink)
                if delta<.1:continue
                local.append((-delta*(px[z,sink]-px[z,source]),int(z),int(source),int(sink)))
        options.extend(sorted(local)[:2])
    return sorted(options)[:n]

def retime(c,base,budget,control):
    offers=menu(c,base,budget)
    p=base;trials=0;moved=0.;moves=0
    for _,z,i,j in offers:
        amount=reservoir_slack(c,p,z,i,j)
        if amount<.1:continue
        trials+=1
        if control:continue
        # A joint move: lower release in one hour, raise it equally in
        # another, then find feasible generation & transfers for both.
        extra=np.zeros(p[2][SL].shape);extra[z,i]=-amount;extra[z,j]=amount
        q,ok=apply_injection(c,p,(i,j),extra)
        if not ok or q[0]>=p[0]-EPS:continue
        x=q[2].copy()
        x[H,z,i]-=amount;x[H,z,j]+=amount
        if i<j:x[HQ,z,i:j]+=amount*c.costs[0]
        else:x[HQ,z,j:i]-=amount*c.costs[0]
        assert np.all(x[HQ,z]>=-EPS) and np.all(x[HQ,z]<=c.st[z,HE]+EPS)
        assert np.array_equal(x[HQ,:,-1],base[2][HQ,:,-1])
        p=(q[0],q[1],x,q[3],q[4],q[5])
        moved+=amount*c.costs[0];moves+=1
    return p,dict(trials=trials,mwh=moved,moves=moves)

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
    protocol=dict(ids=[p["scenario_id"] for p in cohort],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),budget=16)
    conf=opt.out/"protocol.json"
    if conf.exists():assert json.loads(conf.read_bytes())==protocol
    else:conf.write_text(json.dumps(protocol))
    rows=[]
    for i,it in enumerate(cohort):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in ("base","coupled")}
            for repeat in range(3):
                order=("base","coupled") if (repeat+i)%2==0 else ("coupled","base")
                for arm in order:
                    t=perf_counter()
                    data,c,p,*_=build(net,recipes,rank,ck,dict(file=it["path"],uuid=uid),[],CAP)
                    p=finish(c,p)
                    p,_=apply_bounded(c,p,[0.,100.,500.,2000.])
                    zz,info=retime(c,p,protocol["budget"],arm=="base")
                    m=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(m,**info)
            for k,tm in ts.items():row[k]["seconds"]=median(tm[1:])
            assert row["coupled"]["eur"]<=row["base"]["eur"]+1.e-5
            assert row["coupled"]["direct_co2_t"]<=row["base"]["direct_co2_t"]+1.e-5
            assert abs(row["coupled"]["ens"]-row["base"]["ens"])<1.e-7
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,round(row["coupled"]["eur"]-row["base"]["eur"]),row["coupled"]["moves"],flush=True)
    rep=dict(n=len(rows))
    for k in ("eur","ens","direct_co2_t","seconds","gross_imports","gross_exports","mwh","moves"):
        v=np.array([r["coupled"][k]-r["base"][k] for r in rows])
        rep[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                    lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
