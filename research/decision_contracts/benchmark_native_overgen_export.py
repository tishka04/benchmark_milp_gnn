"""Send previously discarded power to the market node on the native tree."""
import numpy as np
from numba import njit
from .benchmark_native_commit_mixed import mixed128
from .benchmark_native_commit_prune import main
from .benchmark_native_decoder import O,WI,WW,SO,SW,SL,T

@njit(cache=True)
def export_surplus(q0, f0, market0, topo, par, renewables):
    q,f,m=q0.copy(),f0.copy(),market0.copy()
    dt, imp_cost, exp_cost = par[:3]
    exp_cap = par[12]
    nz=q.shape[1]
    src=np.empty(nz,np.int64)
    parent=np.empty(nz,np.int64)
    line=np.empty(nz,np.int64)
    sign=np.empty(nz)
    cap=np.empty(nz)
    for i in range(nz):
        j,p,l,sg,cp=topo[i]
        j=int(j)
        src[i]=j
        parent[j]=int(p)
        line[j]=int(l)
        sign[j]=sg
        cap[j]=cp
    total=0.
    moves=0
    for t in range(q.shape[2]):
        for kind in range(3 if renewables else 1):
            channel=O if kind==0 else WW if kind==1 else SW
            spill_cost=par[6] if kind==0 else par[4]
            for i in range(nz-1,-1,-1):
                j=src[i]
                old_import,old_export=m[0,t],m[1,t]
                cancel=m[0,t] if imp_cost+spill_cost > 1.e-9 else 0.
                new_export=max(0.,exp_cap-old_export) if spill_cost-exp_cost>1.e-9 else 0.
                if old_import>1.e-8 and cancel<=1.e-8:
                    new_export=0.
                x=min(q[channel,j,t],cancel+new_export)
                k=j
                while x>.05 and parent[k]>=0:
                    x=min(x,cap[k]-sign[k]*f[line[k],t])
                    k=parent[k]
                if x<=.05:
                    continue
                a=min(x,cancel)
                b=x-a
                m[0,t]=old_import-a
                m[1,t]=old_export+b
                m[2,t]=1. if m[0,t]>1.e-12 else 0.
                q[channel,j,t]-=x
                if kind==1:
                    q[WI,j,t]+=x
                elif kind==2:
                    q[SO,j,t]+=x
                k=j
                while parent[k]>=0:
                    f[line[k],t]+=sign[k]*x
                    k=parent[k]
                total+=a*imp_cost-b*exp_cost+x*spill_cost
                moves+=1
    return q,f,m,total,moves

def variant(c, base, route, incoming, renewables):
    anchor,stat=mixed128(c,base,route,incoming)
    q,f,m,saving,moves=export_surplus(anchor[2],anchor[4],anchor[5],c.topology,c.costs,renewables)
    assert np.array_equal(q[SL],anchor[2][SL]) and np.array_equal(q[T],anchor[2][T])
    return (anchor[0]-saving,anchor[1],q,anchor[3],f,m),dict(accepted=moves,eligible=stat["eligible"])

if __name__=="__main__":
    main(additional={"mixed128":mixed128,
        "export_overgen":lambda c,b,r,i:variant(c,b,r,i,False),
        "export_plus_renewables":lambda c,b,r,i:variant(c,b,r,i,True)})
