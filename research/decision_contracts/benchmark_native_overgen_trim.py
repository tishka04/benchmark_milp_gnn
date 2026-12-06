"""Test local multi-hour undo of simultaneously produced and dumped power."""
import numpy as np
from numba import njit
from .benchmark_native_commit_mixed import mixed128
from .benchmark_native_commit_prune import main
from .benchmark_native_decoder import T,U,V,N,O,SL,TM,TR,TS,TD,TP,TU,TF,NM,NC,NK

@njit(cache=True)
def trim(q0, st, overcost, blocks):
    q=q0.copy()
    saving=0.
    moves=0
    nt=q.shape[2]
    for ch in (T,N):
        for span in (8,4,2,1):
            if span>nt or (span>1 and not blocks):
                continue
            for j in range(q.shape[1]):
                s=st[j]
                rate=(s[TF] if ch==T else s[NK])+overcost
                if rate<=1.e-9:
                    continue
                for a in range(nt-span+1):
                    b=a+span
                    room=1.e20
                    for t in range(a,b):
                        lo=s[TM]*q[U,j,t] if ch==T else s[NM]
                        room=min(room,q[ch,j,t]-lo,q[O,j,t])
                    if room<.05:
                        continue
                    if ch==T:
                        u=q[U,j,a]
                        prev=s[TP] if a==0 else q[T,j,a-1]
                        prev_u=s[TU] if a==0 else q[U,j,a-1]
                        shut=prev_u-u+q[V,j,a]
                        room=min(room,q[T,j,a]-prev+s[TR]*u+s[TD]*shut)
                        if b<nt:
                            room=min(room,q[T,j,b-1]-q[T,j,b]
                                     +s[TR]*q[U,j,b-1]+s[TS]*q[V,j,b])
                    else:
                        ramp=.5*s[NC]
                        if a>0:
                            room=min(room,q[N,j,a]-q[N,j,a-1]+ramp)
                        if b<nt:
                            room=min(room,q[N,j,b-1]-q[N,j,b]+ramp)
                    if room<.05:
                        continue
                    for t in range(a,b):
                        q[ch,j,t]-=room
                        q[O,j,t]-=room
                    saving+=span*room*rate
                    moves+=1
    return q,saving,moves

def variant(c, base, route, incoming, blocks):
    anchor,stat=mixed128(c,base,route,incoming)
    q,saving,moves=trim(anchor[2],c.st,c.costs[6],blocks)
    assert np.array_equal(q[SL],anchor[2][SL])
    assert np.all(q[T]<=anchor[2][T]+1.e-8)
    return (anchor[0]-saving,anchor[1],q,anchor[3],anchor[4],anchor[5]),dict(
        accepted=moves,eligible=stat["eligible"])

if __name__=="__main__":
    main(additional={"mixed128":mixed128,
        "trim_point":lambda c,b,r,i:variant(c,b,r,i,False),
        "trim_blocks":lambda c,b,r,i:variant(c,b,r,i,True)})
