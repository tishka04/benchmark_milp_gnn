"""Allow already-available dispatchable replacement in solver-free thermal cuts.""" 
import numpy as np
from numba import njit
from .benchmark_native_commit_prune import BUDGET, candidate_list, main
from .benchmark_native_decoder import T,U,V,N,SO,SW,WI,WW,O,SL,TC,TF,TK,TR,TS,TD,TP,TU,NC,NK
from .benchmark_native_storage import route_room, send

@njit(cache=True)
def attempt_mixed(q,f,k,a,b,st,par,route,incoming):
    """Remove [a,b), transactionally. Existing flows, output outside and ENS stay fixed unless explicitly rebalanced."""
    if a>=b or not np.all(q[U,k,a:b] > .5):
        return False,0.
    uprev=st[k,TU] if a==0 else q[U,k,a-1]
    pprev=st[k,TP] if a==0 else q[T,k,a-1]
    if pprev > st[k,TD]*uprev+1.e-8:
        return False,0.
    if b<q.shape[2] and q[T,k,b] > st[k,TS]*q[U,k,b]+1.e-8:
        return False,0.
    # A moved startup at b may cost money; compare actual net objective.
    delta=-st[k,TK]*q[V,k,a:b].sum()
    if b<q.shape[2]:
        delta+=st[k,TK]*(q[U,k,b]-q[V,k,b])
    for h in range(a,b):
        left=q[T,k,h]
        delta-=st[k,TF]*left
        for ri in incoming[k]:
            if ri<0 or left<=1.e-8:
                break
            rr=route[ri]
            j=int(rr[0])
            over,cw,cs=q[O,j,h],q[WW,j,h],q[SW,j,h]
            x=min(left,over+cw+cs,max(0.,route_room(f,rr,h)))
            if x<=1.e-10:
                continue
            o=min(x,over)
            w=min(x-o,cw)
            s=min(cs,max(0.,x-o-w))
            x=o+w+s
            q[O,j,h]-=o
            q[WW,j,h]-=w
            q[WI,j,h]+=w
            q[SW,j,h]-=s
            q[SO,j,h]+=s
            send(f,rr,h,x)
            delta-=o*par[6]+(w+s)*par[4]
            left-=x
        # Remaining output can come from an already-on cheaper unit.
        # Increasing one hour requires checking only the incoming up-ramp
        # and outgoing down-ramp; later hours see earlier accepted changes.
        for mode in range(2):
            for ri in incoming[k]:
                if ri<0 or left<=1.e-8:
                    break
                rr=route[ri]
                j=int(rr[0])
                room=max(0.,route_room(f,rr,h))
                if mode==0:
                    channel=N
                    cost=st[j,NK]
                    ramp=.5*st[j,NC]
                    cap=st[j,NC]
                    if h>0:
                        cap=min(cap,q[N,j,h-1]+ramp)
                    if h+1<q.shape[2]:
                        cap=min(cap,q[N,j,h+1]+ramp)
                else:
                    if j==k or q[U,j,h]<.5:
                        continue
                    channel=T
                    cost=st[j,TF]
                    pin=st[j,TP] if h==0 else q[T,j,h-1]
                    uin=st[j,TU] if h==0 else q[U,j,h-1]
                    cap=min(st[j,TC],pin+st[j,TR]*uin+st[j,TS]*q[V,j,h])
                    if h+1<q.shape[2]:
                        on=q[U,j,h+1]
                        shut=q[U,j,h]-on+q[V,j,h+1]
                        cap=min(cap,q[T,j,h+1]+st[j,TR]*on+st[j,TD]*shut)
                if cost>st[k,TF]+1.e-10:
                    continue
                x=min(left,room,max(0.,cap-q[channel,j,h]))
                if x<=1.e-10:
                    continue
                q[channel,j,h]+=x
                send(f,rr,h,x)
                delta+=cost*x
                left-=x
        if left>1.e-8:
            return False,0.
        q[T,k,h]=0.
        q[U,k,h]=0.
        q[V,k,h]=0.
    if b<q.shape[2]:
        q[V,k,b]=q[U,k,b]
    return delta < -1.e-7,delta

def mixed128(c, base, route, incoming):
    q,f=base[2],base[4]
    candidates=candidate_list(c,q,True)
    delta=0.
    accepted=0
    for k,a,b in candidates[:BUDGET]:
        trial,flow=q.copy(),f.copy()
        ok,d=attempt_mixed(trial,flow,k,a,b,c.st,c.costs,route,incoming)
        if ok:
            q,f=trial,flow
            delta+=d
            accepted+=1
    assert np.array_equal(q[SL],base[2][SL])
    assert q[T].sum() <= base[2][T].sum()+1.e-7
    return (base[0]+delta,base[1],q,base[3],f,base[5]),dict(accepted=accepted,eligible=len(candidates))


if __name__=="__main__":
    main(additional={"mixed128":mixed128})
