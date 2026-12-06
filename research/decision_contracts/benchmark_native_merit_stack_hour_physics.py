"""Compare directional physics ranking and a programmed cell at matched hourly budget."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from torch import nn
from .native_merit_stack_distill_features import apply_hours,a,build,CAP,finish,bands
from .benchmark_native_decoder import T,N,O,SW,WW,SL,TF,NK
from .benchmark_native_route_service_tree import route_service
from .benchmark_native_merit_stack_hour_distill import fit as fit_original

EPS=1.e-7

def inputs(c,p):
    x=p[2]
    th,nu=bands(c,x)
    v=x[T]-th[0];nr=nu[1]-x[N]
    excess=x[O]+x[WW]+x[SW]
    l=np.array([edge[4] for edge in c.topology if edge[2]>=0])
    order=np.array([int(edge[2]) for edge in c.topology if edge[2]>=0])
    f=np.abs(p[4][order])
    room=np.maximum(0.,l[:,None]-f)
    clean=nr+excess
    local=np.minimum(v,clean)
    score=(local*(c.st[:,TF,None]-c.st[:,NK,None])).sum(0)
    # Continuous local scoring emphasizes usable cheap supply and rooms
    # rather than time-of-day. Only 8 hours receive the same full correction.
    global_upper=np.minimum(v.sum(0),clean.sum(0))
    score+=.15*global_upper*np.maximum(0.,c.st[0,TF]-c.st[0,NK])
    hz=x.shape[2];t=np.arange(hz)
    vals=[v.sum(0),nr.sum(0),excess.sum(0),x[O].sum(0),x[T].sum(0),x[N].sum(0),
          f.sum(0),room.sum(0),local.sum(0),global_upper,np.minimum(v,excess).sum(0),
          np.minimum(nr,x[O]).sum(0), x[SL].sum(0),p[5][0],p[5][1],score]
    feats=np.column_stack([np.log1p(np.maximum(0,z)) for z in vals]+
                          [np.sin(t*2*np.pi/hz),np.cos(t*2*np.pi/hz)])
    return feats.astype(np.float32),score

def directional(c,p,fixed):
    x=p[2]
    th,nu=bands(c,x)
    v=x[T]-th[0]
    nr=nu[1]-x[N]
    q=np.zeros_like(x)
    q[O]=x[O]+x[WW]+x[SW]+nr
    q[SL]=v
    adjusted,_,_,_=route_service(q,p[4],c.topology,c.costs,fixed)
    take=v-adjusted[SL]
    return np.sum(take*np.maximum(0.,c.st[:,TF,None]-c.st[:,NK,None]),axis=0)

def model():
    return nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

def get(path):
    return json.loads(path.read_bytes())["test"]

def make(run,it):
    data,c,p,*_=run(dict(file=it["path"],uuid=it["scenario_id"]))
    return data,c,finish(c,p)

def fit(run,rr,out):
    dst=out/"ranker.pt"
    m=model()
    if dst.exists():
        ad=torch.load(dst,weights_only=True);m.load_state_dict(ad["weights"])
        return m.eval(),ad["mean"],ad["std"]
    xx=[];yy=[];vs=[]
    for i,it in enumerate(rr):
        _,c,p=make(run,it)
        feats,_=inputs(c,p)
        _,g=apply_hours(c,p,range(p[2].shape[2]))
        xx.append(feats);yy.append(g);vs.append(np.full(len(g),i%5==0))
    x=torch.from_numpy(np.concatenate(xx));y=torch.tensor(np.log1p(np.concatenate(yy)),dtype=torch.float32)
    va=torch.tensor(np.concatenate(vs));tr=~va
    mean=x[tr].mean(0);std=x[tr].std(0).clamp_min(.01);x=(x-mean)/std
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.03)
    best=float("inf");state=None
    for _ in range(160):
        opt.zero_grad()
        outv=m(x[tr]).flatten()
        loss=nn.functional.smooth_l1_loss(outv,y[tr]);loss.backward();opt.step()
        with torch.no_grad():s=float(nn.functional.smooth_l1_loss(m(x[va]).flatten(),y[va]))
        if s<best:
            best=s;state={k:v.detach().clone() for k,v in m.state_dict().items()}
    assert state
    m.load_state_dict(state)
    torch.save(dict(weights=state,mean=mean,std=std),dst)
    (out/"training.json").write_text(json.dumps(dict(n=len(y),positive=int((y>0).sum()),validation=best)))
    return m.eval(),mean,std

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("train","test","checkpoint","out","prior"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.manual_seed(871666)
    net,recipes=a.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    run=lambda r:build(net,recipes,rank,ck,r,[],CAP)
    train,test=get(opt.train),get(opt.test)
    assert not {r["scenario_id"] for r in train}&{r["scenario_id"] for r in test}
    protocol={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in
              dict(train=opt.train,test=opt.test,checkpoint=opt.checkpoint,code=Path(__file__)).items()}
    fn=opt.out/"protocol.json"
    if fn.exists():assert json.loads(fn.read_bytes())==protocol
    else:fn.write_text(json.dumps(protocol))
    m,mean,std=fit_original(run,train,opt.prior)
    arms=("physics","fixed","learned")
    rows=[]
    for i,it in enumerate(test):
        uid=it["scenario_id"];dst=opt.out/(uid+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};ts={arm:[] for arm in arms}
            for h in range(3):
                j=(i+h)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter()
                    data,c,p=make(run,it)
                    hz=p[2].shape[2]
                    if arm=="learned":
                        fe,_=inputs(c,p)
                        with torch.no_grad():s=m((torch.from_numpy(fe)-mean)/std).flatten().numpy()
                    else:s=directional(c,p,arm=="fixed")
                    chosen=sorted(np.argsort(-s,kind="stable")[:8].tolist())
                    zz,g=apply_hours(c,p,chosen)
                    mtr=a.verify(data,c,zz)
                    ts[arm].append(perf_counter()-t)
                    row[arm]=dict(mtr,chosen=chosen,gain=float(g.sum()),hours=len(chosen))
            for arm,tm in ts.items():row[arm]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["gain"])) for k in arms],flush=True)
    report=dict(n=len(rows))
    for arm,base in (("learned","physics"),("fixed","physics")):
        d=report[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","gain","hours"):
            x=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),total=float(x.sum()),
                      lower=int((x< -1.e-6).sum()),higher=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    main()
