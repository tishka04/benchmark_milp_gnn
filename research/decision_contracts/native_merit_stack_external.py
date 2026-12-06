"""Bracket the exact hourly fossil limit with continuous merit-stack schedules."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
from .native_merit_stack_compiled import clear_compiled
from time import perf_counter
import numpy as np
import torch

from .benchmark_native_whole_day_clean_commitment import a,build,CAP,correction,renewable_cover,prepare
from .benchmark_native_decoder import (
    T,U,V,N,SO,SW,WI,WW,O,SL,NK,NM,NC,TC,TM,TR,TS,TD,TP,TU,TF,S,W)
EPS=1.e-7

def box(old,lo,hi,ramp):
    diff=np.diff(old,axis=1)
    margin=np.maximum(0.,ramp[:,None]-np.abs(diff))
    slack=np.full_like(old,np.inf)
    slack[:,:-1]=.5*margin
    slack[:,1:]=np.minimum(slack[:,1:],.5*margin)
    return np.maximum(lo,old-slack),np.minimum(hi,old+slack)

def bands(c,x):
    st=c.st; p=x[T]; u=x[U];on=u>.5
    lo=st[:,TM,None]*on;hi=st[:,TC,None]*on
    prev=np.c_[st[:,TU],u[:,:-1]]>.5
    hi=np.where(on&~prev,np.minimum(hi,st[:,TS,None]),hi)
    hi[:,:-1]=np.where(on[:,:-1]&~on[:,1:],np.minimum(hi[:,:-1],st[:,TD,None]),hi[:,:-1])
    hi[:,0]=np.where(on[:,0]&prev[:,0],np.minimum(hi[:,0],st[:,TP]+st[:,TR]),hi[:,0])
    lo[:,0]=np.where(on[:,0]&prev[:,0],np.maximum(lo[:,0],st[:,TP]-st[:,TR]),lo[:,0])
    # Terminal and startup/shutdown boxes already protect transitions where
    # either endpoint is off; suppress artificial margin reductions there.
    diff=np.abs(np.diff(p,axis=1))
    elastic=np.where(on[:,1:]&on[:,:-1],np.maximum(0.,st[:,TR,None]-diff)*.5,np.inf)
    slack=np.full_like(p,np.inf)
    slack[:,:-1]=elastic;slack[:,1:]=np.minimum(slack[:,1:],elastic)
    th=(np.maximum(lo,p-slack),np.minimum(hi,p+slack))
    nu=box(x[N],st[:,NM,None],st[:,NC,None],.5*st[:,NC])
    return th,nu

def trim(stack,qty,take,values):
    # All marginals sorted cheap-to-expensive. Remove exactly qty from
    # the cheap head (commit it) or the expensive tail (discard it).
    while qty>EPS and stack:
        j=0 if take else -1
        price,z,k,available=stack[j]
        used=min(qty,available)
        if take:values[z,k]+=used
        qty-=used;available-=used
        if available<=EPS:stack.pop(j)
        else:stack[j]=(price,z,k,available)
    return qty<=1.e-5

def clear_hour(c,net,lo,hi,prices):
    # Subtree export as a convex merit stack. Start at its lowest
    # injection, merge offers, and enforce signed line limits before
    # it can offer any extra energy to the parent.
    n=len(net)
    values=lo.copy()
    floor=net+values.sum(1)
    stacks=[[] for _ in range(n)]
    for z in range(n):
        stacks[z]=[(prices[z,k],z,k,hi[z,k]-lo[z,k])
                   for k in range(lo.shape[1]) if hi[z,k]-lo[z,k]>EPS]
    for node,parent,line,sg,cap in c.topology:
        z=int(node);p=int(parent)
        lower,upper=(-cap,cap) if p>=0 else (0.,0.)
        stack=stacks[z]; stack.sort()
        minimum=floor[z]
        if minimum<lower:
            if not trim(stack,lower-minimum,True,values):return None
            minimum=lower
        if minimum>upper+1.e-5:return None
        maximum=minimum+sum(w[3] for w in stack)
        if maximum>upper:
            trim(stack,maximum-upper,False,values)
        if p>=0:
            floor[p]+=minimum;stacks[p].extend(stack)
    return values

def apply_injection(c,base,hours,extra):
    x=base[2]; dt=c.costs[0]
    cap=c.costs[12];root=int(c.topology[-1,0])
    buy,sell=c.costs[1],-c.costs[2]
    if abs(buy-sell)>EPS:return base,False
    f=base[4]
    th,nu=bands(c,x)
    result=x.copy();newflows=f.copy();market=base[5].copy()
    cost=base[0];gains=np.zeros(x.shape[2])
    links=np.zeros(len(c.st))
    for j,p,l,sg,cp in c.topology:
        if p<0:links[int(j)]+=cap
        else:links[int(j)]+=cp;links[int(p)]+=cp
    for h in hours:
        old=np.column_stack((x[T,:,h],x[N,:,h],x[SO,:,h],x[WI,:,h],-x[O,:,h],np.zeros(len(links))))
        old[root,5]=market[0,h]-market[1,h]
        # Fixed injection at the actual baseline rather than duplicate
        # storage, renewable-loss and demand-response balance definitions.
        realized=np.zeros(len(links))
        for j,p,l,sg,cp in c.topology:
            if p<0:continue
            val=sg*f[int(l),h]
            realized[int(j)]+=val;realized[int(p)]-=val
        fixed=realized-old.sum(1)+extra[:,h]
        lo=np.column_stack((th[0][:,h],nu[0][:,h],np.zeros(len(links)),np.zeros(len(links)),
                            -(x[O,:,h]+links+c.st[:,TC]+c.st[:,NC]+c.dyn[:,h,S]+c.dyn[:,h,W]+1.),
                            np.zeros(len(links))))
        hi=np.column_stack((th[1][:,h],nu[1][:,h],c.dyn[:,h,S],c.dyn[:,h,W],
                            np.zeros(len(links)),np.zeros(len(links))))
        lo[root,5]=-cap;hi[root,5]=cap
        assert np.all(old>=lo-1.e-5) and np.all(old<=hi+1.e-5)
        prices=np.column_stack((c.st[:,TF],c.st[:,NK],np.full(len(links),-c.costs[4]),
                                np.full(len(links),-c.costs[4]),np.full(len(links),-c.costs[6]),
                                np.full(len(links),buy)))
        old_obj=float(np.sum(prices*old))
        chosen=None;new_obj=float("inf")
        cap_fossil=float(old[:,0].sum())
        # Native fossil units share one marginal cost. Merit changes for
        # fossil versus every other offer occur at these price differences.
        # Build both sides at exact slopes. Extreme tie order is induced by
        # a microprice, while evaluation uses actual unperturbed prices.
        if np.ptp(prices[:,0])<=EPS:
            critical=np.unique(prices[:,1:]-prices[0,0])
            critical=[k for k in critical if k>EPS]
            fees=[0.]
            for k in critical:
                fees.extend((max(0.,k-1.e-6),k+1.e-6))
        else:
            fees=(0.,100.,500.,2000.)
        prev=None
        for co2_penalty in fees:
            weight=prices.copy();weight[:,0]+=co2_penalty
            ok,option=clear_compiled(c.topology,fixed,lo,hi,weight)
            if not ok:continue
            f0=float(option[:,0].sum())
            if prev is not None and prev[0]>cap_fossil+EPS and f0<cap_fossil-EPS:
                w=(cap_fossil-f0)/(prev[0]-f0)
                mix=w*prev[1]+(1.-w)*option
                val=float(np.sum(prices*mix))
                if val<new_obj-EPS:chosen=mix;new_obj=val
            prev=(f0,option)
            if f0>cap_fossil+EPS:continue
            obj=float(np.sum(prices*option))
            if obj<new_obj-EPS:chosen=option;new_obj=obj
        if chosen is None:return base,False
        z=fixed+chosen.sum(1)
        for k,p,l,sg,cp in c.topology:
            k,p,l=int(k),int(p),int(l)
            if p<0:
                assert abs(z[k])<1.e-5
                continue
            assert abs(z[k])<=cp+1.e-5
            newflows[l,h]=sg*z[k]
            z[p]+=z[k]
        result[T,:,h]=chosen[:,0];result[N,:,h]=chosen[:,1]
        result[SO,:,h]=chosen[:,2];result[SW,:,h]=c.dyn[:,h,S]-chosen[:,2]
        result[WI,:,h]=chosen[:,3];result[WW,:,h]=c.dyn[:,h,W]-chosen[:,3]
        result[O,:,h]=-chosen[:,4]
        trade=chosen[root,5]
        market[0,h]=max(0.,trade);market[1,h]=max(0.,-trade)
        market[2,h]=trade>EPS
        gains[h]=dt*(old_obj-new_obj);cost-=gains[h]
    return (cost,base[1],result,base[3],newflows,market),True

def finish(c,p):
    supply=renewable_cover(p[2],p[4],c.topology)
    merit=(np.minimum(p[2][T],supply)*(c.st[:,TF,None]+max(0.,c.costs[4]))).sum(1)
    units=[int(k) for k in np.argsort(-merit,kind="stable") if merit[k]>EPS][:16]
    return correction(c,p,prepare(c,14),units,True)[0]

