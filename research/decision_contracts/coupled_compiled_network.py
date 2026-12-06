"""CPU-compiled execution of the unchanged direct complete policy."""
from math import erf,sqrt
import numpy as np
from numba import njit
from .coupled_compiled_baseline import parameters
from .coupled_grid import Plan


@njit(cache=True)
def affine_act(w,b,x):
    y=w@x+b
    for i in range(len(y)):
        y[i]=.5*y[i]*(1.+erf(y[i]/sqrt(2.)))
    return y


def prep(g,ck):
    state=ck["models"]["outcome"]
    key=("core.0.weight","core.0.bias","core.2.weight","core.2.bias","b.weight","b.bias","c.weight","c.bias")
    ws=tuple(np.ascontiguousarray(state[k].cpu().numpy(),np.float64) for k in key)
    return parameters(g),ws,np.ascontiguousarray(ck["mu"],np.float64),np.ascontiguousarray(ck["sd"],np.float64)


@njit(cache=True)
def ctr(lo,hi,n,c):
    mid=min(hi,max(lo,n))
    s=2*c-1.
    return mid+s*((mid-lo) if s<0. else (hi-mid))


@njit(cache=True)
def deliver(d,re,s0,u,c,b,a):
    T=d.shape[1];nz=2;ng=4
    cap,e,pwr,eta,dc,de,dp,dprice,bprice,sprice,frac,window,rprice,shortprice=c
    t0=ng*T;t1=t0+2*T;t2=t1+2*T;t3=t2+2*T;t4=t3+T;t5=t4+ng*T
    on=np.zeros((4,T),np.int64)
    soc=np.zeros((2,T+1));debt=soc.copy()
    ch=np.zeros((2,T));ds=ch.copy();df=ch.copy();rc=ch.copy()
    flow=np.zeros((1,T));rf=flow.copy()
    p=np.zeros((4,T));res=p.copy(); envelope=p.copy()
    used=ch.copy();backup=ch.copy();spill=ch.copy();rdef=ch.copy()
    for i in range(4):
        left=0
        mins=int(u[i,6])
        for h in range(T):
            was=(h>0 and on[i,h-1]==1)
            if left>0 or (b[i*T+h]>=0 and (was or T-h>=mins)):
                on[i,h]=1
                if not was:left=mins
            left=max(0,left-1)
        nxt=T+100
        for h in range(T-1,-1,-1):
            if on[i,h]==0:nxt=h
            else:envelope[i,h]=min(u[i,0],(nxt-h)*u[i,2])
        for h in range(T):
            prev=p[i,h-1] if h else 0.
            lo=max(0.,prev-u[i,2]);hi=min(envelope[i,h],prev+u[i,1])
            p[i,h]=lo+min(1.,max(0.,a[i*T+h]))*max(0.,hi-lo)
            res[i,h]=max(0.,min(u[i,0]*on[i,h]-p[i,h],u[i,1]*window))*min(1.,max(0.,a[t4+i*T+h]))
    for z in range(nz):
        soc[z,0]=s0[z]
        for h in range(T):
            left=T-h-1
            q=soc[z,h]
            lo=max(0.,q-pwr/eta,s0[z]-left*pwr*eta)
            hi=min(e,q+pwr*eta,s0[z]+left*pwr/eta)
            soc[z,h+1]=ctr(lo,hi,q,min(1.,max(0.,a[t1+z*T+h]))) if left else s0[z]
            g=debt[z,h]
            lo=max(0.,g-dp);hi=min(g+min(dc,.3*d[z,h]),de,left*dp)
            debt[z,h+1]=ctr(lo,hi,g,min(1.,max(0.,a[t2+z*T+h]))) if left else 0.
            delta=soc[z,h+1]-q; dd=debt[z,h+1]-g
            ch[z,h]=max(0.,delta)/eta; ds[z,h]=max(0.,-delta)*eta
            df[z,h]=max(0.,dd); rc[z,h]=max(0.,-dd)
    for h in range(T):
        f=(2*min(1.,max(0.,a[t3+h]))-1.)*cap
        flow[0,h]=f
        sr0=res[0,h]+res[1,h]; sr1=res[2,h]+res[3,h]
        room=cap-abs(f); w=2*min(1.,max(0.,a[t5+h]))-1.
        rr=w*min(room,sr0 if w>=0 else sr1)
        rf[0,h]=rr
        for z in range(2):
            g=d[z,h]-df[z,h]+rc[z,h]+ch[z,h]-ds[z,h]-p[2*z,h]-p[2*z+1,h]+(f if z==0 else -f)
            used[z,h]=min(re[z,h],max(0.,g))*min(1.,max(0.,a[t0+z*T+h]))
            backup[z,h]=max(0.,g-used[z,h]);spill[z,h]=max(0.,used[z,h]-g)
            rdef[z,h]=max(0.,d[z,h]*frac-(sr0-rr if z==0 else sr1+rr))
    return (on,p,used,flow,soc,ch,ds,debt,df,rc,backup,spill,res,rf,rdef)


@njit(cache=True)
def forward(d,r,s,u,c,ws,mu,sd):
    f=np.concatenate((d.ravel(),r.ravel(),(d-r).ravel(),s))
    f=(f-mu)/sd
    h=affine_act(ws[0],ws[1],f)
    h=affine_act(ws[2],ws[3],h)
    b=ws[4]@h+ws[5]
    a=ws[6]@h+ws[7]+.5
    return deliver(d,r,s,u,c,b,a)


def infer(x,loaded):
    (u,c),ws,mu,sd=loaded
    return Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,ws,mu,sd))

