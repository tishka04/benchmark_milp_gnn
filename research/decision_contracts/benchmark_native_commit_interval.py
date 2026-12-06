"""Local paired thermal trimming: fixed versus flexible adjacent dispatch."""
import numpy as np
from numba import njit
from .benchmark_native_commit_prune import BUDGET, candidate_list, main, prune
from .benchmark_native_decoder import T,U,V,SO,SW,WI,WW,O,SL,TF,TK,TS,TD,TP,TU,TC,TM,TR

@njit(cache=True)
def trajectory(q, st, k, a, b, pad):
    """Maximal feasible power for this shutdown window; no unnecessary ramp cuts."""
    nt=q.shape[2]
    first=max(0,a-pad)
    end=min(nt,b+pad)
    n=end-first+int(end<nt)
    high=np.empty(n)
    low=np.empty(n)
    up=np.empty(n)
    down=np.empty(n)
    on=np.empty(n)
    prev=st[k,TP] if first==0 else q[T,k,first-1]
    prevon=st[k,TU] if first==0 else q[U,k,first-1]
    lo=hi=prev
    for i in range(n):
        t=first+i
        on[i]=0. if a<=t<b else q[U,k,t]
        up[i]=st[k,TR]*prevon+st[k,TS]*max(0.,on[i]-prevon)
        down[i]=st[k,TR]*on[i]+st[k,TD]*max(0.,prevon-on[i])
        p=q[T,k,t]
        if t==end:
            # fixed right boundary still has to be reachable under the changed on-state.
            lb=ub=p
        else:
            avail=q[O,k,t]+q[WW,k,t]+q[SW,k,t]
            lb=max(on[i]*st[k,TM],p-avail)
            ub=min(on[i]*st[k,TC],p)
        lo=max(lb,lo-down[i])
        hi=min(ub,hi+up[i])
        if lo>hi+1.e-8:
            return False,first,end,high,on
        low[i]=lo
        high[i]=hi
        prevon=on[i]
    for i in range(n-2,-1,-1):
        high[i]=min(high[i],high[i+1]+down[i+1])
        if high[i]<low[i]-1.e-8 or high[i]<high[i+1]-up[i+1]-1.e-8:
            return False,first,end,high,on
    return True,first,end,high,on

@njit(cache=True)
def apply_local(q,k,a,b,pad,st,par):
    if not np.all(q[U,k,a:b]>.5):
        return False,0.
    ok,l,r,p,on=trajectory(q,st,k,a,b,pad)
    if not ok:
        return False,0.
    saving=0.
    u0=st[k,TU] if l==0 else q[U,k,l-1]
    for t in range(l,min(q.shape[2],r+1)):
        i=t-l
        v=max(0.,on[i]-u0)
        saving+=st[k,TK]*(q[V,k,t]-v)
        q[U,k,t]=on[i]
        q[V,k,t]=v
        u0=on[i]
        if t==r:
            continue
        x=max(0.,q[T,k,t]-max(0.,p[i]))
        o=min(x,q[O,k,t]); w=min(x-o,q[WW,k,t]); s=min(max(0.,x-o-w),q[SW,k,t])
        q[O,k,t]-=o; q[WW,k,t]-=w; q[WI,k,t]+=w; q[SW,k,t]-=s; q[SO,k,t]+=s
        q[T,k,t]-=o+w+s
        saving+=(o+w+s)*st[k,TF]+o*par[6]+(w+s)*par[4]
    return saving>1.e-7,saving

def local(c,base,route,incoming,pad):
    # Both neighbors arms start with exactly the same post-pruning plan and candidate list.
    prior,_=prune(c,base,route,incoming,True)
    q=prior[2]
    candidates=candidate_list(c,q,True,check_boundary=False)
    save=0.
    accepted=0
    for k,a,b in candidates[:BUDGET]:
        trial=q.copy()
        ok,s=apply_local(trial,k,a,b,pad,c.st,c.costs)
        if ok:
            q=trial
            save+=s
            accepted+=1
    assert np.array_equal(q[SL],base[2][SL])
    return (prior[0]-save,prior[1],q,prior[3],prior[4],prior[5]),dict(accepted=accepted,eligible=len(candidates))

def smoke():
    q=np.zeros((25,1,3))
    st=np.zeros((1,31))
    st[0,[TC,TM,TR,TS,TD,TP,TU]]=[9,2,3,6,3,6,1]
    q[T,0,:]=6.
    q[U,0,:]=1.
    q[WW,0,:]=[0.,3.,6.]
    assert not trajectory(q,st,0,2,3,0)[0]
    ok,start,stop,y,_=trajectory(q,st,0,2,3,1)
    assert ok and start==1 and stop==3 and np.array_equal(y,[3.,0.])
    q[WW,0,1]=2.
    assert not trajectory(q,st,0,2,3,1)[0]
    print("Fixed init, early shutdown and infeasible replacement verified",flush=True)

if __name__=="__main__":
    smoke()
    main(additional={"local0":lambda c,b,r,i:local(c,b,r,i,0),
                     "local2":lambda c,b,r,i:local(c,b,r,i,2)})

