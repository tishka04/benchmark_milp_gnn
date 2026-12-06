"""End-to-end compiled clearing kernel for the existing merit-stack rule."""
import numpy as np
from numba import njit
from .native_merit_stack_rank_reuse import clear_compiled_ranked
from .benchmark_native_merit_stack_tree import bands
from .benchmark_native_decoder import T,N,SO,SW,WI,WW,O,NK,NC,TC,TF,S,W

EPS=1.e-7

@njit(cache=True)
def clear_bounded(dyn,st,topo,par,x,f,m,tlo,thi,nlo,nhi,fuel_penalties):
    if abs(par[1]+par[2])>EPS:return x,f,m,0.,0
    n=x.shape[1];H=x.shape[2];root=int(topo[-1,0])
    result=x.copy();newflows=f.copy();market=m.copy()
    cap=par[12]
    cost_delta=0.;changed=0
    links=np.zeros(n)
    balance=np.zeros((n,H))
    for k in range(n):
        node,parent,line,sg,cp=topo[k]
        node,parent,line=int(node),int(parent),int(line)
        links[node]+=cp
        if parent>=0:
            links[parent]+=cp
            for h in range(H):
                v=sg*f[line,h]
                balance[node,h]+=v
                balance[parent,h]-=v
    prices=np.empty((n,6))
    for z in range(n):
        prices[z,0]=st[z,TF];prices[z,1]=st[z,NK]
        prices[z,2]=-par[4];prices[z,3]=-par[4]
        prices[z,4]=-par[6];prices[z,5]=par[1]
    ranks=np.empty((len(fuel_penalties),n*6),dtype=np.int64)
    for i,fee in enumerate(fuel_penalties):
        weight=prices.copy()
        weight[:,0]=prices[:,0]+fee
        order=np.argsort(weight.ravel(),kind="mergesort")
        for j,k in enumerate(order):ranks[i,k]=j
    old=np.empty((n,6))
    lo=np.empty_like(old);hi=np.empty_like(old)
    fixed=np.empty(n)
    for h in range(H):
        for z in range(n):
            old[z,0]=x[T,z,h];old[z,1]=x[N,z,h]
            old[z,2]=x[SO,z,h];old[z,3]=x[WI,z,h];old[z,4]=-x[O,z,h]
            old[z,5]=m[0,h]-m[1,h] if z==root else 0.
            lo[z,0]=tlo[z,h];lo[z,1]=nlo[z,h];lo[z,2]=0.;lo[z,3]=0.
            lo[z,4]=-(x[O,z,h]+links[z]+st[z,TC]+st[z,NC]+dyn[z,h,S]+dyn[z,h,W]+1.)
            lo[z,5]=-cap if z==root else 0.
            hi[z,0]=thi[z,h];hi[z,1]=nhi[z,h]
            hi[z,2]=dyn[z,h,S];hi[z,3]=dyn[z,h,W];hi[z,4]=0.;hi[z,5]=cap if z==root else 0.
            fixed[z]=balance[z,h]
            for k in range(6):
                assert lo[z,k]-1.e-5<=old[z,k]<=hi[z,k]+1.e-5
                fixed[z]-=old[z,k]
        old_obj=np.sum(prices*old)
        old_fuel=old[:,0].sum()
        chosen=old.copy();selected=False;new_obj=old_obj
        previous=old.copy();prev_fuel=0.;have=False
        for i in range(len(fuel_penalties)):
            ok,option=clear_compiled_ranked(topo,fixed,lo,hi,ranks[i])
            if not ok:continue
            f0=option[:,0].sum()
            if have and prev_fuel>old_fuel+EPS and f0<old_fuel-EPS:
                w=(old_fuel-f0)/(prev_fuel-f0)
                mix=w*previous+(1.-w)*option
                val=np.sum(prices*mix)
                if val<new_obj-EPS:
                    new_obj=val;chosen=mix;selected=True
            previous=option;prev_fuel=f0;have=True
            if f0<=old_fuel+EPS:
                val=np.sum(prices*option)
                if val<new_obj-EPS:
                    new_obj=val;chosen=option;selected=True
        if not selected:continue
        zval=fixed+chosen.sum(1)
        for k in range(n):
            node,parent,line,sg,cp=topo[k]
            node,parent,line=int(node),int(parent),int(line)
            if parent<0:
                assert abs(zval[node])<1.e-5
                continue
            assert abs(zval[node])<=cp+1.e-5
            newflows[line,h]=sg*zval[node]
            zval[parent]+=zval[node]
        for z in range(n):
            result[T,z,h]=chosen[z,0];result[N,z,h]=chosen[z,1]
            result[SO,z,h]=chosen[z,2];result[SW,z,h]=dyn[z,h,S]-chosen[z,2]
            result[WI,z,h]=chosen[z,3];result[WW,z,h]=dyn[z,h,W]-chosen[z,3]
            result[O,z,h]=-chosen[z,4]
        trade=chosen[root,5]
        market[0,h]=max(0.,trade);market[1,h]=max(0.,-trade)
        market[2,h]=trade>EPS
        cost_delta+=par[0]*(new_obj-old_obj)
        changed+=1
    return result,newflows,market,cost_delta,changed

def apply_bounded(c,p,prices):
    if np.ptp(c.st[:,TF])<=EPS:
        pool=np.unique(np.r_[c.st[:,NK],-c.costs[4],-c.costs[6],c.costs[1]]-c.st[0,TF])
        fees=[0.]
        for k in pool:
            if k>EPS:fees.extend((k-1.e-6,k+1.e-6))
    else:fees=prices
    th,nu=bands(c,p[2])
    x,f,market,delta,n=clear_bounded(c.dyn,c.st,c.topology,c.costs,p[2],p[4],p[5],
                                th[0],th[1],nu[0],nu[1],np.asarray(fees,dtype=float))
    return (p[0]+delta,p[1],x,p[3],f,market),n
