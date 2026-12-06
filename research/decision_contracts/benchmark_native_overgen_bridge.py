"""Shift discarded local energy into later export headroom, with native storage."""
import numpy as np
from numba import njit
from .benchmark_native_commit_mixed import mixed128
from .benchmark_native_commit_prune import main
from .benchmark_native_decoder import (
    O,WW,SW,WI,SO,T,SL,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,
)

@njit(cache=True)
def bridge(q0,f0,m0,st,topo,par,renewables):
    q,f,m=q0.copy(),f0.copy(),m0.copy()
    dt=par[0]
    ex=par[2]
    nt=q.shape[2]
    nz=q.shape[1]
    saved=0.
    moves=0
    parent=np.empty(nz,np.int64)
    line=np.empty(nz,np.int64)
    sign=np.empty(nz)
    cap=np.empty(nz)
    for row in topo:
        j,s,l,sg,cp=row
        j=int(j)
        parent[j]=int(s)
        line[j]=int(l)
        sign[j]=sg
        cap[j]=cp
    for z in range(nz):
        for kind in range(2):
            if kind==0:
                ch,dis,soc,mode,pi,ei,ci,ri=C,B,Q,BM,BP,BE,BC,BR
                ec,ed=par[7],par[8]
            else:
                ch,dis,soc,mode,pi,ei,ci,ri=P,PD,PQ,PM,PP,PE,PC,PR
                ec,ed=par[9],par[10]
            power,energy,cycle,ret=st[z,pi],st[z,ei],st[z,ci],st[z,ri]
            if power<.05 or energy<.05:
                continue
            for late in range(1,nt):
                if m[0,late]>1.e-10 or q[ch,z,late]>1.e-10:
                    continue
                late_room=min(par[12]-m[1,late],power-q[dis,z,late])
                j=z
                while late_room>.05 and parent[j]>=0:
                    late_room=min(late_room,cap[j]-sign[j]*f[line[j],late])
                    j=parent[j]
                if late_room<.05:
                    continue
                for early in range(late-1,-1,-1):
                    if late_room<.05:
                        break
                    if q[dis,z,early]>1.e-10:
                        continue
                    ratio=ec*ed*ret**(late-early)
                    if ratio<1.e-10:
                        continue
                    room=min(power-q[ch,z,early],late_room/ratio)
                    for t in range(early,late):
                        room=min(room,(energy-q[soc,z,t])/(dt*ec*ret**(t-early)))
                    if room<.05:
                        continue
                    for i in range(3 if renewables else 1):
                        chn=O if i==0 else WW if i==1 else SW
                        gain=(par[6] if i==0 else par[4])-ratio*ex-cycle*(1.+ratio)
                        x=min(room,q[chn,z,early])
                        if gain<=1.e-9 or x<.05:
                            continue
                        y=x*ratio
                        q[chn,z,early]-=x
                        if i==1:
                            q[WI,z,early]+=x
                        elif i==2:
                            q[SO,z,early]+=x
                        q[ch,z,early]+=x
                        q[dis,z,late]+=y
                        q[mode,z,early]=1.
                        q[mode,z,late]=0.
                        for t in range(early,late):
                            q[soc,z,t]+=dt*ec*x*ret**(t-early)
                        j=z
                        while parent[j]>=0:
                            f[line[j],late]+=sign[j]*y
                            j=parent[j]
                        m[1,late]+=y
                        m[2,late]=0.
                        saved+=x*gain
                        moves+=1
                        room-=x
                        late_room-=y
    return q,f,m,saved,moves

def variant(c, base, route, incoming, renewables):
    p,stats=mixed128(c,base,route,incoming)
    q,f,m,gain,n=bridge(p[2],p[4],p[5],c.st,c.topology,c.costs,renewables)
    assert np.array_equal(q[SL],p[2][SL]) and np.array_equal(q[T],p[2][T])
    return (p[0]-gain,p[1],q,p[3],f,m),dict(accepted=n,eligible=stats["eligible"])

if __name__=="__main__":
    main(additional={"mixed128":mixed128,
        "bridge_overgen":lambda c,b,r,i:variant(c,b,r,i,False),
        "bridge_plus_renewables":lambda c,b,r,i:variant(c,b,r,i,True)})
