"""Day-ahead thermal commitment menu: physics vs learned choice, same decoder, no labels from MILP."""
from .benchmark_native_spill_tree import tree,graph_layer,get_models,build_uc_model,audit_physical
from .benchmark_native_storage import ROOT,metrics
from .benchmark_native_service import run_rank
from .benchmark_native_decoder import pack,dispatch,D,S,W,R,TC,TM,TR,NC,NM,TF,TK,BP,PP,HC,SL,T,U,O
from src.milp.scenario_loader import load_scenario_data
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn

MENU=((.12,1),(.24,1),(.42,1),(.12,3),(.24,3),(.42,3),(.12,5),(.24,5),(.42,5))
EPS=1.e-7

def base(net,r):
    d=load_scenario_data(Path(r["path"])); assert d.scenario_id==r["scenario_id"]
    c=pack(d); assert c.costs[0]==1.
    b,_,y=run_rank(c,net,"net_point",return_signals=True)
    return d,c,b,y,tree(c.topology)

def correct(c,b,tr):
    q,f=b[2].copy(),b[4].copy()
    margin=c.costs[6]-c.costs[4]
    x=graph_layer(q,f,*tr,True) if margin>0. else 0.
    return (b[0]-max(margin,0.)*x,b[1],q,b[3],f,b[5])

def signals(c,b):
    # All arms see the full day, including the same local and one-hop forecast.
    f=c.dyn; a=c.st; th=a[:,TC,None]
    r=f[:,:,D]-f[:,:,S]-f[:,:,W]-f[:,:,R]-a[:,NM,None]
    surplus=np.maximum(-r,0)
    shared=np.zeros_like(surplus)
    caps={ (int(j),int(k)):cp for j,k,l,sg,cp in c.topology if l>=0 }
    for j,k in zip(c.src,c.dst):
        cap=caps.get((int(j),int(k)),caps.get((int(k),int(j)),0.))
        shared[k]+=np.minimum(cap,surplus[j])*.35
    need=np.maximum(0.,r-shared)
    if not np.any(th>0): th=np.zeros_like(th)
    return need,th,shared

def candidates(c,b,y):
    need,th,shared=signals(c,b); p=b[2]
    A=[]
    vals=[]; scores=[]
    finite=th>EPS
    nightsp=np.mean(p[O])
    for fraction,span in MENU:
        v=np.pad(need,((0,0),(span,span)),mode="edge")
        peak=np.lib.stride_tricks.sliding_window_view(v,2*span+1,axis=1).max(axis=-1)
        low=(peak<=fraction*th)&finite
        z=y.copy();z[:,:,0]=np.where(low,-1.5,z[:,:,0])
        baseon=(p[U]>.5)&low
        wrong=need
        scale=max(c.scale,1.)
        fuel=np.sum(p[T]*c.st[:,TF,None]*baseon)
        avoided=np.sum(p[O]*c.costs[6]*baseon)
        deficit=np.sum(np.minimum(p[T],wrong)*baseon)
        possible=np.sum(p[T]*baseon)
        # Opportunity minus uncushioned residual exposure and approximate restart premium.
        # Full-day physics rule chooses one from the identical menu before decoding.
        changes=(baseon[:,1:]!=baseon[:,:-1])
        starts=np.sum(changes*c.st[:,TK,None])*.5
        score=(fuel+.5*avoided-max(0.,c.costs[1])*deficit-starts)/scale
        feat=np.array([fraction,span/5.,low.mean(),baseon.mean(),fuel/scale,avoided/scale,
            deficit/max(1.,c.dyn[:,:,D].sum()),possible/max(1.,p[T].sum()),starts/scale,
            score, np.log1p(nightsp),np.log1p(np.mean(need)),np.log1p(np.mean(shared)),
            np.log1p(c.costs[1]),np.log1p(c.costs[6]), np.log1p(len(th))],dtype=np.float32)
        A.append(z);vals.append(feat);scores.append(score)
    return A,np.asarray(vals),np.asarray(scores)

def safe(c,ref,p):
    return p[0]<=ref[0]+EPS and np.all(p[2][SL]<=ref[2][SL]+EPS) and p[2][T].sum()<=ref[2][T].sum()+EPS

def evaluate(c,ref,y,tr):
    p=correct(c,dispatch(c,y),tr)
    return p if safe(c,ref,p) else ref

def model():
    return nn.Sequential(nn.Linear(16,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

def train(rows,net):
    x=[];y=[]
    for j,r in enumerate(rows):
        _,c,b,z,tr=base(net,r);ref=correct(c,b,tr)
        menu,f,_=candidates(c,b,z)
        val=np.array([max(0.,ref[0]-evaluate(c,ref,v,tr)[0])/c.scale for v in menu])
        y.append(np.log1p(100*val));x.append(f)
        print("train",j+1,round(val.max()*c.scale),flush=True)
    x=torch.tensor(np.concatenate(x));y=torch.tensor(np.concatenate(y),dtype=torch.float32)
    mean=x.mean(0);sd=x.std(0).clamp_min(.005);x=(x-mean)/sd
    m=model();o=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
    for _ in range(160):
        for ix in torch.randperm(len(x)).split(64):
            p=m(x[ix]).flatten();loss=nn.functional.smooth_l1_loss(p,y[ix])
            o.zero_grad();loss.backward();o.step()
    return m.eval(),mean,sd

def forward(which,c,b,z,tr,m,mean,sd):
    ref=correct(c,b,tr)
    if which=="base":return ref,-1
    menu,f,phy=candidates(c,b,z)
    if which=="physical":pick=int(np.argmax(phy)) if np.max(phy)>0. else -1
    else:
        with torch.inference_mode():
            gains=m((torch.tensor(f)-mean)/sd).flatten().numpy()
        pick=int(np.argmax(gains)) if np.max(gains)>0. else -1
    if pick<0:return ref,-1
    return evaluate(c,ref,menu[pick],tr),pick

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=ROOT/"native_ramp_v1/cohort.json")
    a.add_argument("--checkpoint",type=Path)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.manual_seed(9841);torch.set_num_threads(1);net,_=get_models()
    ck=opt.checkpoint or opt.out/"checkpoint.pt"
    if ck.exists():
        r=torch.load(ck,weights_only=True);m=model();m.load_state_dict(r["weights"]);m.eval()
        mean,sd=r["mean"],r["sd"]
    else:
        trainrows=json.loads((ROOT/"native_ramp_v1/cohort.json").read_bytes())["dev"]
        m,mean,sd=train(trainrows,net);torch.save(dict(weights=m.state_dict(),mean=mean,sd=sd),ck)
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        p=opt.out/(r["scenario_id"]+".json")
        if p.exists():rows.append(json.loads(p.read_bytes()));continue
        t=perf_counter();d,c,b,z,tr=base(net,r);shared_elapsed=perf_counter()-t
        model0=build_uc_model(d);rec=dict(r,common_one_pass_seconds=shared_elapsed)
        for k in (("base","physical","learned") if i%2==0 else ("learned","physical","base")):
            ts=[]
            for _ in range(4):
                t=perf_counter();answer,pick=forward(k,c,b,z,tr,m,mean,sd);ts.append(perf_counter()-t)
            rec[k]=dict(metrics(c,answer,float(np.median(ts[1:]))),choice=pick,
                        thermal_on_hours=float(answer[2][U].sum()),audit=audit_physical(d,answer,model=model0))
        tmp=p.with_suffix(".tmp"); tmp.write_text(json.dumps(rec));tmp.replace(p)
        print("test",i+1,[(k,round(rec[k]["eur"]-rec["base"]["eur"]),rec[k]["choice"]) for k in ("physical","learned")],flush=True)
        rows.append(rec)
    rep=dict(n=len(rows),max_audit=max(r[k]["audit"] for r in rows for k in ("base","physical","learned")))
    for a,b in (("physical","base"),("learned","base"),("learned","physical")):
        rep[a+"__"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","thermal_on_hours"):
            x=np.array([r[a][k]-r[b][k] for r in rows])
            rep[a+"__"+b][k]=dict(med=float(np.median(x)),p90=float(np.quantile(x,.9)),
                wins=int((x< -1.e-6).sum()),losses=int((x>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2));print(rep,flush=True)

if __name__=="__main__":main()

