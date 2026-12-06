"""Fixed-commitment thermal substitution by deliverable wasted electricity."""
import numpy as np
from numba import njit
from .benchmark_native_commit_bound import arm
from .benchmark_native_commit_prune import main, BUDGET
from .benchmark_native_commit_route import room_path, send_path
from .benchmark_native_commit_route_fast import extend_compiled
from .benchmark_native_decoder import T,U,V,O,SW,WW,SO,WI,SL,TM,TP,TU,TR,TS,TD,TF

@njit(cache=True)
def down_room(q,st,k,a,b):
    # Constant decrement on [a,b): internal differences are unchanged.
    lim=1.e12
    for h in range(a,b):
        if q[U,k,h]<.5:
            return 0.
        lim=min(lim,q[T,k,h]-st[k,TM]*q[U,k,h])
    pin=st[k,TP] if a==0 else q[T,k,a-1]
    uin=st[k,TU] if a==0 else q[U,k,a-1]
    lim=min(lim,q[T,k,a]-pin+st[k,TR]*q[U,k,a]+st[k,TD]*(uin-q[U,k,a]+q[V,k,a]))
    if b<q.shape[2]:
        lim=min(lim,q[T,k,b-1]-q[T,k,b]+st[k,TR]*q[U,k,b-1]+st[k,TS]*q[V,k,b])
    return max(0.,lim)

@njit(cache=True)
def move(q,f,st,cost,r,ix,order,width):
    delta,accepted,mwh=0.,0,0.
    htotal=q.shape[2]
    targets=0
    for idx in order:
        k,a=idx//htotal,idx%htotal
        b=a+width
        if b>htotal or down_room(q,st,k,a,b)<=1.e-8:
            continue
        targets+=1
        for ri in ix[k]:
            if ri<0:break
            rr=r[ri]
            j=int(rr[0,0])
            x=down_room(q,st,k,a,b)
            if x<=1.e-8: break
            for h in range(a,b):
                x=min(x,q[O,j,h]+q[WW,j,h]+q[SW,j,h],room_path(f,rr,h))
            if x<=1.e-8: continue
            d=-st[k,TF]*x*width
            for h in range(a,b):
                o=min(x,q[O,j,h]); w=min(x-o,q[WW,j,h]); s=x-o-w
                d-=o*cost[6]+(w+s)*cost[4]
            if d>=-1.e-8: continue
            for h in range(a,b):
                o=min(x,q[O,j,h]); w=min(x-o,q[WW,j,h]); s=x-o-w
                q[O,j,h]-=o; q[WW,j,h]-=w; q[SW,j,h]-=s
                q[WI,j,h]+=w; q[SO,j,h]+=s
                q[T,k,h]-=x
                send_path(f,rr,h,x)
            accepted+=1
            delta+=d
            mwh+=x*width
        if targets>=BUDGET:
            break
    return delta,accepted,targets,mwh

def pilot(c,base,road,incoming,width):
    start,info=arm(c,base,road,incoming,2)
    if not width:return start,info
    q=start[2].copy()
    f=start[4].copy()
    r,ix=extend_compiled(c.topology,road,incoming,4)
    head=np.maximum(0.,q[T]-c.st[:,TM,None]*q[U])
    windows=np.lib.stride_tricks.sliding_window_view(head,width,axis=1).min(axis=-1)
    score=np.zeros_like(head)
    score[:,:windows.shape[1]]=windows*c.st[:,TF,None]*width
    order=np.argsort(-score.ravel(),kind="stable")
    order=order[score.ravel()[order]>1.e-8]
    d,ok,targets,energy=move(q,f,c.st,c.costs,r,ix,order,width)
    assert np.array_equal(q[[SL,U,V]],start[2][[SL,U,V]])
    return (start[0]+d,start[1],q,start[3],f,start[5]),dict(
      accepted=ok,eligible=len(order),targets=targets,swapped=energy)

if __name__=="__main__":
    main(additional={name:(lambda c,b,r,i,w=w:pilot(c,b,r,i,w))
        for name,w in (("refill4",0),("subpoint",1),("subblock",3))})
