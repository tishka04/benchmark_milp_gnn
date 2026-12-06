"""Learn a gate between orderings from complete programmed rollouts, not MILP."""
import argparse,json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from numba import njit
from . import benchmark_native_commit_prune as p
from . import benchmark_native_fixed_substitution as r
from .benchmark_native_weight_programmed import setup,execute,fixed_move

@njit(cache=True)
def score_arrays(q,f,st,routes,ix,original):
    t=q.shape[2]
    attrs=np.zeros((len(original),5))
    for i,idx in enumerate(original):
        k,h=idx//t,idx%t
        head=r.down_room(q,st,k,h,h+1)
        possible=0.
        for ri in ix[k]:
            if ri<0:break
            rr=routes[ri]; j=int(rr[0,0])
            src=q[r.O,j,h]+q[r.WW,j,h]+q[r.SW,j,h]
            possible+=min(src,max(0.,r.room_path(f,rr,h)))
        power=min(head,possible)
        attrs[i,0]=head
        attrs[i,1]=power
        attrs[i,2]=power*st[k,r.TF]
        attrs[i,3]=possible
        attrs[i,4]=h
    return attrs

def menus(c,plan,routes,ix,order):
    feat=score_arrays(plan[2],plan[4],c.st,routes,ix,order)
    products=[]
    for key in (-feat[:,2],-feat[:,1],(-feat[:,2])*(1+.25*(24-feat[:,4])/24)):
        products.append(order[np.argsort(key,kind="stable")])
    count=len(order)
    valid=feat[:,1]>1.e-8
    split=feat[:,4]>=12
    x=np.array([np.log1p(count),np.mean(valid) if count else 0,
        np.log1p(feat[:,1].sum()),np.log1p(feat[:,2].sum()),
        np.log1p(feat[:128,2].sum()),np.log1p(feat[split,2].sum()),
        np.log1p(np.count_nonzero(valid&split)),len(c.st)/200.])
    return x,(order,*products)

def pipeline(net,recipes,row):
    d,c,_,b=p.anchor(net,Path(row["path"]))
    assert d.scenario_id==row["scenario_id"]
    route=p.paths(c)
    ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
    incoming=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
    for i,k in enumerate(ids):
        order=np.argsort(np.where(route[k,2]<0,0,np.where(route[k,5]<0,1,2)),kind="stable")
        incoming[i,:len(k)]=k[order]
    base=min((p.redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
    base=p.variant(c,base,route,incoming,False)[0]
    base=p.variant(c,base,route,incoming,True)[0]
    f,flow,s,_,_=p.hydro_move(base[2],base[4],c.st,c.costs,route,False)
    base=(base[0]-s,f[r.SL].sum()*c.costs[0],f,base[3],flow,base[5])
    base=p.demand_move(c,base,route,incoming)[0]
    return (d,c,*setup(c,base,route,incoming))

def collect(net,recipes,rows,folder,split,choose=None):
    records=[]
    for i,row in enumerate(rows):
        dest=folder/(split+"_"+row["scenario_id"]+".json")
        if dest.exists():
            rec=json.loads(dest.read_bytes())
        else:
            d,c,plan,routes,ix,order=pipeline(net,recipes,row)
            tm=perf_counter(); x,orders=menus(c,plan,routes,ix,order)
            choice=int(choose(x)) if choose else None
            menu_ms=1000*(perf_counter()-tm)
            metrics={}
            for j in (range(4) if i%2==0 else range(3,-1,-1)):
                start=perf_counter()
                q,info=execute(fixed_move,c,plan,routes,ix,orders[j])
                elapsed=perf_counter()-start
                metrics[j]=dict(p.metrics(c,q,elapsed),**info)
                if j==choice:metrics[j]["audit"]=p.audit_physical(d,q)
            rec=dict(id=row["scenario_id"],x=x.tolist(),metrics=[metrics[j] for j in range(4)],chosen=choice,menu_ms=menu_ms)
            tmp=dest.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(dest)
        records.append(rec);print(split,i+1,rec["id"],[round(m["eur"]-rec["metrics"][0]["eur"]) for m in rec["metrics"]],flush=True)
    return records

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(297)
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    pool=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())
    assert not {x["scenario_id"] for x in pool["dev"]}&{x["scenario_id"] for x in pool["test"]}
    tr=collect(net,recipes,pool["dev"],args.out,"train")
    xx=np.array([t["x"] for t in tr])
    v=np.array([[m["eur"] for m in t["metrics"]] for t in tr])
    y=(v-v[:,:1])/1.e5
    fixed=int(np.argmin(y.mean(axis=0)))
    mu=xx.mean(axis=0); sd=np.maximum(.1,xx.std(axis=0))
    tx=torch.tensor(np.clip((xx-mu)/sd,-5,5),dtype=torch.float32)
    ty=torch.tensor(y[:,1:],dtype=torch.float32)
    gate=nn.Sequential(nn.Linear(xx.shape[1],8),nn.Tanh(),nn.Linear(8,3))
    opt=torch.optim.AdamW(gate.parameters(),lr=.015,weight_decay=.08)
    for _ in range(150):
        opt.zero_grad()
        loss=nn.functional.smooth_l1_loss(gate(tx),ty)
        loss.backward();opt.step()
    gate.eval()
    torch.save(dict(state=gate.state_dict(),mean=mu.tolist(),std=sd.tolist(),fixed=fixed),args.out/"gate.pt")
    def choose(x):
        with torch.no_grad():s=gate(torch.tensor(np.clip((x-mu)/sd,-5,5),dtype=torch.float32)).numpy()
        return np.argmin(np.r_[0.,s])
    ev=collect(net,recipes,pool["test"],args.out,"development",choose)
    res=dict(n_train=len(tr),n_development=len(ev),fixed=fixed,train_average=y.mean(axis=0).tolist(),
       chose=[int(x["chosen"]) for x in ev],paired={})
    for j in range(4):
        stats={}
        for k in ("eur","ens","direct_co2_t","seconds","targets"):
            a=np.array([x["metrics"][x["chosen"]][k]-x["metrics"][j][k] for x in ev])
            stats[k]=dict(median=float(np.median(a)),p90=float(np.quantile(a,.9)),
                          mean=float(a.mean()),wins=int(np.sum(a<-1.e-6)),ties=int(np.sum(np.abs(a)<=1.e-6)))
        res["paired"][j]=stats
    res["max_audit"]=max(x["metrics"][x["chosen"]]["audit"] for x in ev)
    res["menu_ms"]=float(np.median([x["menu_ms"] for x in ev]))
    (args.out/"summary.json").write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2),flush=True)

if __name__=="__main__":main()
