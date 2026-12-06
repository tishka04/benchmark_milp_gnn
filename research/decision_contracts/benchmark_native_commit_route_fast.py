"""Compile four-hop route setup without changing any edit or path order."""
import numpy as np
from numba import njit
from .benchmark_native_commit_route import attempt_path, run
from .benchmark_native_commit_prune import BUDGET, candidate_list, main
from .benchmark_native_decoder import SL, T

@njit(cache=True)
def extend_compiled(topo, route, incoming, depth):
    nz=len(topo)
    nei=np.full((nz,nz),-1,np.int64)
    line=np.empty((nz,nz),np.int64)
    sign=np.empty((nz,nz))
    cap=np.empty((nz,nz))
    deg=np.zeros(nz,np.int64)
    for row in topo:
        j,p,l,sg,cp=row
        if l<0:continue
        j,p,l=int(j),int(p),int(l)
        x,y=deg[j],deg[p]
        nei[j,x]=p;line[j,x]=l;sign[j,x]=sg;cap[j,x]=cp
        nei[p,y]=j;line[p,y]=l;sign[p,y]=-sg;cap[p,y]=cp
        deg[j]+=1;deg[p]+=1
    result=np.full((nz*nz,1+depth,3),-1.,dtype=np.float64)
    targets=np.full((nz,nz),-1,np.int64)
    q=np.empty(nz,np.int64)
    level=np.empty(nz,np.int64)
    pred=np.empty(nz,np.int64)
    pl=np.empty(nz,np.int64)
    ps=np.empty(nz)
    pc=np.empty(nz)
    total=0
    for target in range(nz):
        count=0
        for ri in incoming[target]:
            if ri<0:break
            j,_,l,sg,cp,l2,s2,c2=route[ri]
            result[total,0,0]=j
            if l>=0:
                result[total,1,0]=l;result[total,1,1]=sg;result[total,1,2]=cp
            if l2>=0:
                result[total,2,0]=l2;result[total,2,1]=s2;result[total,2,2]=c2
            targets[target,count]=total
            count+=1;total+=1
        q[0]=target
        level[target]=0
        pred[target]=-1
        head,tail=0,1
        while head<tail:
            j=q[head];head+=1
            d=level[j]
            if d>=3:
                result[total,0,0]=j
                k=j
                for pos in range(1,d+1):
                    result[total,pos,0]=pl[k]
                    result[total,pos,1]=ps[k]
                    result[total,pos,2]=pc[k]
                    k=pred[k]
                targets[target,count]=total
                count+=1;total+=1
            if d==depth:continue
            for i in range(deg[j]):
                k=nei[j,i]
                if k==pred[j]:continue
                level[k]=d+1
                pred[k]=j
                pl[k]=line[j,i];ps[k]=-sign[j,i];pc[k]=cap[j,i]
                q[tail]=k;tail+=1
    return result[:total],targets

def fast(c,base,route,incoming):
    r,ix=extend_compiled(c.topology,route,incoming,4)
    q,f=base[2],base[4]
    delta=0.
    accepted=0
    cand=candidate_list(c,q,True)
    for k,a,b in cand[:BUDGET]:
        trial,flow=q.copy(),f.copy()
        ok,d=attempt_path(trial,flow,k,a,b,c.st,c.costs,r,ix)
        if ok:
            q,f=trial,flow
            delta+=d
            accepted+=1
    assert np.array_equal(q[SL],base[2][SL])
    assert q[T].sum()<=base[2][T].sum()+1.e-7
    return (base[0]+delta,base[1],q,base[3],f,base[5]),dict(accepted=accepted,eligible=len(cand),routes=len(r))

if __name__=="__main__":
    main(additional={"route4":lambda c,b,r,i:run(c,b,r,i,4),"route4_fast":fast})
