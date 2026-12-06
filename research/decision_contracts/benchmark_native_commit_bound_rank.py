"""Learn a four-link candidate ranking from own feasible edit returns."""
import json
from pathlib import Path
import sys
import numpy as np
from numba import njit
import torch
from torch import nn
from . import benchmark_native_commit_prune as p
from .benchmark_native_commit_route import attempt_path, room_path
from .benchmark_native_commit_route_fast import extend_compiled
from .benchmark_native_commit_bound import arm, kernel
from .benchmark_native_decoder import T,U,V,N,O,WW,SW,SL,TC,TF,TK,NC,NK

OUT=p.ROOT/"native_commit_bound_rank_v1"
MODEL=OUT/"rank.pt"

@njit(cache=True)
def feat(q,f,st,r,ix,edits):
    x=np.zeros((len(edits),11),np.float32)
    for i,(k,a,b) in enumerate(edits):
        lo,avg,green,imports=4.,0.,0.,0.
        amount=0.
        for h in range(a,b):
            target=q[T,k,h]
            amount+=target
            ren,tot,nr=0.,0.,0.
            for ri in ix[k]:
                if ri<0:break
                rr=r[ri];j=int(rr[0,0]);room=max(0.,room_path(f,rr,h))
                free=q[O,j,h]+q[WW,j,h]+q[SW,j,h]
                cap=free
                if st[j,NK]<=st[k,TF]+1e-10:cap+=max(0.,st[j,NC]-q[N,j,h])
                if j!=k and q[U,j,h]>.5 and st[j,TF]<=st[k,TF]+1e-10:cap+=max(0.,st[j,TC]-q[T,j,h])
                ren+=min(free,room)
                tot+=min(cap,room)
                if j!=k:nr+=min(cap,room)
            ratio=min(4.,tot/max(1.,target))
            lo=min(lo,ratio);avg+=ratio
            green+=min(4.,ren/max(1.,target))
            imports+=min(4.,nr/max(1.,target))
        gross=amount*st[k,TF]
        start=st[k,TK]*(q[V,k,a:b].sum()-(q[U,k,b]-q[V,k,b] if b<q.shape[2] else 0.))
        x[i]=np.array([np.log1p(max(0.,gross)/1.e4), np.log1p(amount), st[k,TF]/100.,
            (b-a)/24., a/24., b/24., lo, avg/(b-a),green/(b-a),
            imports/(b-a),max(-2.,min(2.,start/1.e5))])
    return x

def predictor():
    return nn.Sequential(nn.Linear(11,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))

def train():
    torch.set_num_threads(1);torch.manual_seed(12424)
    OUT.mkdir(exist_ok=True,parents=True)
    trainrows=json.loads((p.ROOT/"native_hydro_v1/cohort.json").read_bytes())["test"]
    dev=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())["test"]
    trainids={z["scenario_id"] for z in trainrows}
    assert not trainids&{z["scenario_id"] for z in dev}
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    xs,ys,weights=[],[],[]
    for z in trainrows:
        d,c,_,b=p.anchor(net,Path(z["path"]))
        assert d.scenario_id==z["scenario_id"]
        route=p.paths(c)
        ids=[np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
        inc=np.full((len(ids),max(map(len,ids))),-1,dtype=np.int64)
        for i,k in enumerate(ids):
            order=np.argsort(np.where(route[k,2]<0,0,np.where(route[k,5]<0,1,2)),kind="stable")
            inc[i,:len(k)]=k[order]
        base=min((p.redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
        base=p.variant(c,base,route,inc,False)[0];base=p.variant(c,base,route,inc,True)[0]
        f,flow,s,_,_=p.hydro_move(base[2],base[4],c.st,c.costs,route,False)
        base=p.demand_move(c,(base[0]-s,f[SL].sum()*c.costs[0],f,base[3],flow,base[5]),route,inc)[0]
        q,f=base[2],base[4];r,ix=extend_compiled(c.topology,route,inc,4)
        edits=np.asarray(p.candidate_list(c,q,True),dtype=np.int64).reshape(-1,3)
        if not len(edits):continue
        X=feat(q,f,c.st,r,ix,edits)
        y=[]
        for k,a,b in edits:
            ok,d=attempt_path(q.copy(),f.copy(),k,a,b,c.st,c.costs,r,ix)
            y.append(np.log1p(-d/10000.) if ok else 0.)
        xs.append(X);ys.extend(y);weights.extend([1./len(y)]*len(y))
        print(z["scenario_id"],len(y),sum(v>0 for v in y),flush=True)
    x=torch.from_numpy(np.concatenate(xs));y=torch.tensor(ys,dtype=torch.float32)
    w=torch.tensor(weights,dtype=torch.float32);center=x.mean(0);scale=x.std(0).clamp_min(.01)
    x=(x-center)/scale;model=predictor();opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(120):
        opt.zero_grad();loss=(w*(model(x).squeeze(1)-y).square()).sum()/w.sum()
        loss.backward();opt.step()
    torch.save(dict(state=model.state_dict(),center=center,scale=scale,train_ids=sorted(trainids),
                    targets=len(y),positive=int(sum(g>0 for g in ys))),MODEL)
    print("rollouts",len(y),"positive",sum(g>0 for g in ys),"loss",float(loss.detach()),flush=True)

def ordered(c,base,route,inc,model,cfg):
    q,f=base[2],base[4];r,ix=extend_compiled(c.topology,route,inc,4)
    edits=np.asarray(p.candidate_list(c,q,True),dtype=np.int64).reshape(-1,3)
    x=feat(q,f,c.st,r,ix,edits)
    if model is None:
        score=x[:,0]*np.minimum(1.,x[:,6])
    else:
        with torch.no_grad():
            score=model((torch.from_numpy(x)-cfg["center"])/cfg["scale"]).squeeze(1).numpy()
    order=np.argsort(-score,kind="stable")
    q,f,delta,accepted,spent,skipped=kernel(q,f,edits[order],c.st,c.costs,r,ix,2)
    assert np.array_equal(q[SL],base[2][SL])
    return (base[0]+delta,base[1],q,base[3],f,base[5]),dict(accepted=accepted,eligible=len(edits),spent=spent,skipped=skipped)

if __name__=="__main__":
    if sys.argv[1:]==["train"]:train()
    else:
        cfg=torch.load(MODEL,weights_only=True)
        model=predictor();model.load_state_dict(cfg["state"]);model.eval()
        p.main(additional={"refill4":lambda c,b,r,i:arm(c,b,r,i,2),
                           "physical_order":lambda c,b,r,i:ordered(c,b,r,i,None,cfg),
                           "learned_order":lambda c,b,r,i:ordered(c,b,r,i,model,cfg)})
