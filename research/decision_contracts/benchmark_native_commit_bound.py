"""Use a conservative deliverability bound to screen four-link thermal edits."""
import numpy as np
from numba import njit
from .benchmark_native_commit_route import attempt_path, room_path
from .benchmark_native_commit_route_fast import extend_compiled
from .benchmark_native_commit_prune import BUDGET, candidate_list, main
from .benchmark_native_decoder import T,U,N,O,WW,SW,SL,TC,TF,NC,NK


@njit(cache=True)
def impossible(q,f,k,a,b,st,r,ix):
    """For each hour, overestimate all supply possible before this edit.

    Ramps and competition downstream are relaxed. Sources are unique on
    the tree. Each active route only sends toward the root of the local
    receiving tree, so along a shared edge residual headroom cannot
    increase within that hour. Earlier hours do not alter this hour.
    """
    for h in range(a,b):
        target = q[T,k,h]
        if target <= 1.e-8:
            continue
        supply = 0.
        for ri in ix[k]:
            if ri < 0:
                break
            rr = r[ri]
            j = int(rr[0,0])
            src = q[O,j,h]+q[WW,j,h]+q[SW,j,h]
            if st[j,NK] <= st[k,TF]+1.e-10:
                src += max(0.,st[j,NC]-q[N,j,h])
            if j != k and q[U,j,h] >= .5 and st[j,TF] <= st[k,TF]+1.e-10:
                src += max(0.,st[j,TC]-q[T,j,h])
            supply += min(src,max(0.,room_path(f,rr,h)))
            if supply >= target-1.e-7:
                break
        if supply < target-1.e-7*(1.+abs(target)):
            return True
    return False


@njit(cache=True)
def kernel(q,f,cand,st,par,r,ix,mode):
    spent, skipped, accepted = 0,0,0
    delta = 0.
    for i in range(len(cand)):
        if (mode != 2 and i >= BUDGET) or spent >= BUDGET:
            break
        k,a,b = cand[i]
        if mode and impossible(q,f,k,a,b,st,r,ix):
            skipped += 1
            continue
        trial,flow=q.copy(),f.copy()
        ok,d=attempt_path(trial,flow,k,a,b,st,par,r,ix)
        spent += 1
        if ok:
            q,f=trial,flow
            delta+=d
            accepted+=1
    return q,f,delta,accepted,spent,skipped


def arm(c,base,route,incoming,mode):
    r,ix=extend_compiled(c.topology,route,incoming,4)
    q,f=base[2],base[4]
    cand=np.asarray(candidate_list(c,q,True),dtype=np.int64).reshape(-1,3)
    q,f,delta,accepted,spent,skipped=kernel(q,f,cand,c.st,c.costs,r,ix,mode)
    assert np.array_equal(q[SL],base[2][SL])
    assert q[T].sum()<=base[2][T].sum()+1.e-7
    return (base[0]+delta,base[1],q,base[3],f,base[5]),dict(
        accepted=accepted,eligible=len(cand),routes=len(r),spent=spent,skipped=skipped)


if __name__=="__main__":
    main(additional={
        "base4":lambda c,b,r,i:arm(c,b,r,i,0),
        "screen4":lambda c,b,r,i:arm(c,b,r,i,1),
        "refill4":lambda c,b,r,i:arm(c,b,r,i,2),
    })
