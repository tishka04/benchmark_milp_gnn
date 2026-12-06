"""Write ReLU weights for ramp-constrained thermal dispatch, then verify exact parity."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from .coupled_grid import (Plan, centered, commitment, deliverable_reserve,
                           line_imports, reserve_headroom, slices, validate)
from .coupled_pilot import scenarios
from .coupled_reserve_headroom import transfer_grid
from .wsp_compiled import compile_weights, forward, scores


class Linear:
    """Symbolic affine feature; compilation only, never used in inference."""
    def __init__(self,src=None,bias=0.):
        self.src={} if src is None else src
        self.bias=float(bias)

    def __add__(self,other):
        if not isinstance(other,Linear):
            other=Linear(bias=other)
        src=dict(self.src)
        for k,v in other.src.items():
            src[k]=src.get(k,0.)+v
        return Linear({k:v for k,v in src.items() if v!=0.}, self.bias+other.bias)

    __radd__=__add__

    def __mul__(self,other):
        return Linear({k:v*other for k,v in self.src.items()},self.bias*other)

    __rmul__=__mul__

    def __sub__(self,other):
        return self+(-1.*other)

    def __rsub__(self,other):
        return -1.*self+other


class Compiler:
    def __init__(self,inputs):
        self.inputs=inputs
        self.depth=[0]*inputs
        self.nodes=[]

    def relu(self,v):
        self.nodes.append(v)
        dep=max((self.depth[k] for k in v.src),default=0)+1
        self.depth.append(dep)
        return Linear({len(self.depth)-1:1})

    def maximum(self,a,b):
        return self.relu(a-b)+b

    def minimum(self,a,b):
        return a-self.relu(a-b)

    def matrices(self,out):
        def arrays(nodes):
            use=sorted(set(k for q in nodes for k in q.src))
            m=np.zeros((len(nodes),len(use)))
            idx={k:i for i,k in enumerate(use)}
            for i,q in enumerate(nodes):
                for k,v in q.src.items():
                    m[i,idx[k]]=v
            return np.array(use,dtype=int),m,np.array([q.bias for q in nodes])
        layers=[]
        dr=np.array(self.depth[self.inputs:])
        for dep in sorted(set(dr)):
            ind=np.flatnonzero(dr==dep)
            r=arrays([self.nodes[i] for i in ind])
            layers.append((ind+self.inputs,*r))
        return len(self.depth),tuple(layers),arrays(out)


def write_thermal(g,t):
    """Compile backward shutdown envelopes and forward ramp/merit recurrence."""
    n=len(g.plants)
    dp=Compiler((g.zones+n)*t)
    net=[[Linear({z*t+k:1.}) for k in range(t)] for z in range(g.zones)]
    on=[[Linear({(g.zones+i)*t+k:1.}) for k in range(t)] for i in range(n)]
    upper=[[None]*t for i in range(n)]
    for i,pl in enumerate(g.plants):
        next_upper=Linear(bias=pl.capacity)
        for k in reversed(range(t)):
            next_upper=dp.minimum(pl.capacity*on[i][k],next_upper+pl.down)
            upper[i][k]=next_upper
    last=[Linear() for _ in range(n)]
    out=[[None]*t for i in range(n)]
    for k in range(t):
        lo=[dp.maximum(prev-pl.down,0.) for prev,pl in zip(last,g.plants,strict=True)]
        hi=[dp.maximum(a,dp.minimum(ub[k],prev+pl.up))
            for a,ub,prev,pl in zip(lo,upper,last,g.plants,strict=True)]
        for z in range(g.zones):
            order=sorted([i for i,pl in enumerate(g.plants) if pl.zone==z],
                         key=lambda i:(g.plants[i].fuel,i))
            remain=dp.maximum(net[z][k]-sum(lo[i] for i in order),0.)
            for i in order:
                margin=dp.minimum(remain,hi[i]-lo[i])
                out[i][k]=lo[i]+margin
                last[i]=out[i][k]
                remain=remain-margin
    return dp.matrices([q for p in out for q in p])


def thermal(w,net,on):
    size,layers,(idx,a,b)=w
    vals=np.empty(size)
    n=net.size
    vals[:n]=net.ravel()
    vals[n:n+on.size]=on.ravel()
    for dest,indices,weights,bias in layers:
        vals[dest]=np.maximum(weights@vals[indices]+bias,0.)
    return (a@vals[idx]+b).reshape(on.shape)


def programmed_plan(g,x,head,thermal_weights):
    """Thermal amounts are from authored neural weights, not a call to dispatch."""
    t,z=x.T,g.zones
    hidden,weight,bias=head
    raw=weight@np.maximum(hidden@x.features(),0.)+bias
    n=len(g.plants)*t
    on=commitment(g,(raw[:n]>0.).astype(int).reshape(-1,t))
    ctl=np.clip(raw[n:],0.,1.)
    _,re,sto,dr,lf,rc,wire=[ctl[q] for q in slices(g,t)]
    sto,dr=sto.reshape(z,t),dr.reshape(z,t)
    soc=np.zeros((z,t+1)); soc[:,0]=x.start_soc
    debt=np.zeros((z,t+1))
    for k in range(t-1):
        left=t-k-1
        e=soc[:,k]
        lo=np.maximum(np.maximum(0.,e-g.battery_power/g.eta),x.start_soc-left*g.eta*g.battery_power)
        hi=np.minimum(np.minimum(g.battery_energy,e+g.eta*g.battery_power),x.start_soc+left*g.battery_power/g.eta)
        soc[:,k+1]=centered(lo,hi,e,sto[:,k])
        d=debt[:,k]
        lo=np.maximum(0.,d-g.dr_recovery)
        hi=np.minimum(np.minimum(d+np.minimum(g.dr_cap,.3*x.demand[:,k]),g.dr_backlog),left*g.dr_recovery)
        debt[:,k+1]=centered(lo,hi,d,dr[:,k])
    soc[:,-1]=x.start_soc
    ds=np.diff(soc,axis=1)
    charge,discharge=np.maximum(ds,0.)/g.eta,np.maximum(-ds,0.)*g.eta
    ds=np.diff(debt,axis=1)
    deferred,recovered=np.maximum(ds,0.),np.maximum(-ds,0.)
    caps=np.array([v[2] for v in g.lines])[:,None]
    flow=(2.*lf.reshape(len(g.lines),t)-1.)*caps
    residual=x.demand-deferred+recovered+charge-discharge-line_imports(g,flow,t)
    p=thermal(thermal_weights,residual-x.renewable,on)
    generated=np.zeros((z,t))
    for i,pl in enumerate(g.plants):
        generated[pl.zone]+=p[i]
    needed=residual-generated
    used=np.minimum(x.renewable,np.maximum(0.,needed))*re.reshape(z,t)
    shortage=needed-used
    av=reserve_headroom(g,on,p)
    target=g.reserve_fraction*x.demand
    ratios=np.zeros_like(av)
    for i,u in enumerate(g.plants):
        local=np.minimum(av[i],target[u.zone])
        target[u.zone]-=local
        v=np.divide(local,av[i],out=np.zeros(t),where=av[i]>0.)
        ratios[i]=centered(0.,1.,v,rc.reshape(len(g.plants),t)[i])
    r,rf,df=deliverable_reserve(g,x,on,p,flow,ratios,wire.reshape(len(g.lines),t))
    return Plan(on,p,used,flow,soc,charge,discharge,debt,deferred,recovered,
                np.maximum(shortage,0.),np.maximum(-shortage,0.),r,rf,df)


def run(seed,n,z=2,t=8):
    g=transfer_grid(z)
    h,w=compile_weights(g,t),write_thermal(g,t)
    a=[];b=[];stats=[];err=0.
    for j,x in enumerate(scenarios(z,t,n,np.random.SeedSequence(seed),"thermal")):
        f=(lambda: programmed_plan(g,x,h,w),lambda: forward(g,x,h))
        r=[]
        plans=[]
        for i in ((0,1) if j%2==0 else (1,0)):
            st=perf_counter_ns()
            p=f[i]()
            r.append((i,(perf_counter_ns()-st)/1.e6))
            plans.append((i,p))
        d=dict(r)
        a.append(d[0]); b.append(d[1])
        a_plan,b_plan=(p for i,p in sorted(plans,key=lambda x:x[0]))
        assert validate(g,x,a_plan)
        for field in a_plan.__dataclass_fields__:
            d,e=getattr(a_plan,field),getattr(b_plan,field)
            np.testing.assert_allclose(d,e,rtol=0.,atol=2.e-10)
            err=max(err,float(np.max(np.abs(d-e),initial=0.)))
        stats.append(scores(g,a_plan))
    return dict(seed=seed,n=n,zones=z,hours=t,max_plan_abs_error=err,all_valid=True,
                p50_ms_programmed=median(a),p50_ms_literal=median(b),
                p95_ms_programmed=float(np.percentile(a,95)),p95_ms_literal=float(np.percentile(b,95)),
                mean_score=np.mean(stats,0).tolist(),
                relu_activations=w[0]-(g.zones+len(g.plants))*t,stages=len(w[1]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[837159,846539])
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--zones",type=int,default=2)
    p.add_argument("--hours",type=int,default=8)
    a=p.parse_args()
    res=[run(s,a.n,a.zones,a.hours) for s in a.seeds]
    a.out.write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(json.dumps(res),flush=True)

