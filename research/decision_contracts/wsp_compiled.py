"""Analytic weight-space programming of a full dispatch-control head."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from .coupled_grid import decode, operating_cost, slices, validate, widths
from .coupled_anticipatory import neutral
from .coupled_multicycle import options_plan
from .coupled_network_merit import dispatch_controls, reserve_controls
from .coupled_pilot import scenarios
from .coupled_residual_pilot import reference_commands
from .coupled_reserve_headroom import transfer_grid


def compile_weights(g,t,edited=True):
    """Allocate semantic neurons, then install explicit coefficients, without examples."""
    z=g.zones
    n,m=widths(g,type("Horizon",(),{"T":t}))
    size=2*z*t+z
    eta=1. if edited else 0.
    h=np.zeros((4*z*t,size))
    for j in range(z):
        for k in range(t):
            a=j*t+k
            # Net load and its opposite allow exact signed arithmetic through ReLU.
            h[2*a,a],h[2*a,z*t+a]=1.,-1.
            h[2*a+1]=-h[2*a]
    for j in range(z):
        for k in range(t):
            a=j*t+k
            # Contrast to the local mean over the forecast horizon.
            h[2*z*t+2*a]=h[2*a]-sum(h[2*(j*t+q)] for q in range(t))/t
            h[2*z*t+2*a+1]=-h[2*z*t+2*a]
    out=np.zeros((n+m,len(h)))
    bias=np.r_[np.ones(n),np.full(m,.5)]
    sl=slices(g,t)
    bias[n+sl[1].start:n+sl[1].stop]=1.
    for j in range(z):
        for k in range(t):
            a=j*t+k
            fast=(2*j+1)*t+k
            pl=g.plants[2*j]
            p=j*t+min(t-1,k+1)
            # Peak logits compare current/next average load to the slow unit's
            # ramp-limited capability, leaving a 5 MW reserve margin.
            for f in (a,p):
                out[fast,2*f]+=.5*eta
                out[fast,2*f+1]-=.5*eta
            if edited:
                bias[fast]=5.-min(pl.capacity,pl.up*(k+1))
            ch=n+sl[2].start+a
            out[ch,2*z*t+2*a]=-eta/55.
            out[ch,2*z*t+2*a+1]=eta/55.
            dr=n+sl[3].start+a
            out[dr,2*z*t+2*a]=eta/65.
            out[dr,2*z*t+2*a+1]=-eta/65.
    for ell,(a,b,cap) in enumerate(g.lines):
        for k in range(t):
            row=n+sl[4].start+ell*t+k
            for z0, sign in ((a,-1.),(b,1.)):
                f=z0*t+k
                out[row,2*f]=eta*sign/(5*cap)
                out[row,2*f+1]=-eta*sign/(5*cap)
    return h,out,bias


def forward(g,x,w):
    h,out,b=w
    u=out@np.maximum(h@x.features(),0.)+b
    n=len(g.plants)*x.T
    return decode(g,x,(u[:n]>0.).astype(int),u[n:],residual=True)


def plain(g,x,edited):
    """Independent literal rule mirroring the programmed network, for exact parity."""
    t=x.T
    sl=slices(g,t)
    ctl=np.full(widths(g,x)[1],.5)
    ctl[sl[1]]=1.
    bits=np.ones((len(g.plants),t),dtype=int)
    if edited:
        net=x.demand-x.renewable
        peak=.5*(net+np.c_[net[:,1:],net[:,-1]])+5.
        for j in range(g.zones):
            pl=g.plants[2*j]
            bits[2*j+1]=peak[j]>np.minimum(pl.capacity,pl.up*np.arange(1,t+1))
        gap=net.mean(1,keepdims=True)-net
        ctl[sl[2]]=(.5+gap/55.).ravel()
        ctl[sl[3]]=(.5-gap/65.).ravel()
        for ell,(a,b,cap) in enumerate(g.lines):
            ctl[sl[4].start+ell*t:sl[4].start+(ell+1)*t]=.5+(net[b]-net[a])/(5*cap)
    return decode(g,x,bits,ctl,residual=True)


def merit_plan(g,x):
    bits=reference_commands(g,x)
    ctl,_=dispatch_controls(g,x,bits,usable=.9)
    return reserve_controls(g,x,bits,ctl)


def scores(g,p):
    return [operating_cost(g,p), float(p.reserve_shortfall.sum()),float(p.backup.sum()),
            float(p.on[1::2].sum()),float(p.charge.sum())]


def run(seed,n,repeat):
    g=transfer_grid(2)
    xs=scenarios(2,8,n,np.random.SeedSequence(seed),"wsp")
    wei=compile_weights(g,8); base=compile_weights(g,8,False)
    h,w,b=wei
    rg=np.random.default_rng(seed+17)
    rw=np.zeros_like(w)
    # Row-wise random rotation has the same patch norm and retains intended biases.
    for j in np.flatnonzero(np.linalg.norm(w,axis=1)):
        line=rg.normal(size=w.shape[1])
        rw[j]=line*np.linalg.norm(w[j])/np.linalg.norm(line)
    f={"wsp":lambda x:forward(g,x,wei),"wsp_base":lambda x:forward(g,x,base),
       "norm_matched_random":lambda x:forward(g,x,(h,rw,b)),
       "literal_rule":lambda x:plain(g,x,True),"network_merit":lambda x:merit_plan(g,x), "multicycle":lambda x:options_plan(g,x,neutral(g,x),(1,8,1.),fixed_anchor_commitment=True)}
    rows=[]
    for x in xs:
        times={k:[] for k in f}
        plans={}
        for i in range(repeat):
            for k in list(f)[::(-1 if i%2 else 1)]:
                t=perf_counter_ns()
                p=f[k](x)
                times[k].append((perf_counter_ns()-t)/1e6)
                if i==0:
                    plans[k]=p
        assert all(validate(g,x,p) for p in plans.values())
        for field in plans["wsp"].__dataclass_fields__:
            np.testing.assert_allclose(getattr(plans["wsp"],field),getattr(plans["literal_rule"],field),atol=1.e-10)
        rows.append(dict(id=x.id,times_ms=times,score={k:scores(g,p) for k,p in plans.items()}))
    val={k:np.asarray([i["score"][k] for i in rows]) for k in f}
    summ={k:dict(mean=val[k].mean(0).tolist(),
        p50_ms=median(v for r in rows for v in r["times_ms"][k]),
        p95_ms=float(np.percentile([v for r in rows for v in r["times_ms"][k]],95))) for k in f}
    dd={}
    for k in ("wsp_base","norm_matched_random","network_merit","multicycle"):
        d=val["wsp"]-val[k]
        bs=d[rg.integers(0,n,(5000,n))].mean(1)
        dd[k]=dict(mean=d.mean(0).tolist(),ci95=np.quantile(bs,[.025,.975],axis=0).T.tolist())
    return dict(seed=seed,n=n,repeat=repeat,order=["cost","reserve_deficit","backup","peaker_hours","charge"],
                summaries=summ,delta_vs=dd,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[190919,683117])
    p.add_argument("--n",type=int,default=128)
    p.add_argument("--repeat",type=int,default=5)
    a=p.parse_args()
    res=[run(s,a.n,a.repeat) for s in a.seeds]
    a.out.write_text(json.dumps(res,indent=2),encoding="utf-8")
    print(json.dumps([{k:v for k,v in r.items() if k!="rows"} for r in res]),flush=True)




