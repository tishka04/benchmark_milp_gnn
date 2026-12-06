"""Equivalent candidate screening for demand deferral; no rule selection or solver."""
from .benchmark_native_dr_thermal import (
    njit, np, down_room, room_path, send_path, T, U, V, DS, DX, DB, DA,
    SL, O, WI, WW, SO, SW, DM, DR, TF,
)

@njit(cache=True)
def move_screened(q0,f0,b0,st,dyn,par,bc,prices,rr,ix,allow):
    q,f,blocks=q0.copy(),f0.copy(),b0.copy()
    dt,spill,over=par[0],par[4],par[6]
    active=q[DA].sum(axis=1)
    nt=q.shape[2];saved=0.;shifted=0.;edits=0
    by_price=np.argsort(prices)
    by_spill=(O,WW,SW) if over>=spill else (WW,SW,O)
    for t in range(nt-1):
        for k in range(len(st)):
            if down_room(q,st,k,t,t+1)<.05:continue
            for di in ix[k]:
                if di<0:break
                dest=rr[di];j=int(dest[0,0])
                if q[DX,j,t]>1.e-9:continue
                if q[DA,j,t]<.5 and (not allow or active[j]>=st[j,DM]-1.e-9):continue
                cap=dyn[j,t,5];ramp=st[j,DR]
                if t>0:cap=min(cap,q[DS,j,t-1]+ramp)
                cap=min(cap,q[DS,j,t+1]+ramp)
                left=min(cap-q[DS,j,t],down_room(q,st,k,t,t+1),room_path(f,dest,t))
                for late in range(t+1,nt):
                    threshold=.05 if q[DA,j,t]>.5 else .1
                    if left<threshold:break
                    if q[DA,j,late]>.5:continue
                    recovery=max(0.,dyn[j,late,5]*par[11]-q[DX,j,late])
                    if recovery<threshold:continue
                    for si in ix[j]:
                        if si<0 or min(left,recovery)<.05:break
                        src=rr[si];s=int(src[0,0])
                        if q[O,s,late]<.05 and q[WW,s,late]<.05 and q[SW,s,late]<.05:
                            continue
                        room=room_path(f,src,late)
                        if room<.05:continue
                        for waste in by_spill:
                            if q[waste,s,late]<.05:continue
                            for bb in by_price:
                                threshold=.05 if q[DA,j,t]>.5 else .1
                                x=min(left,recovery,q[waste,s,late],room,bc[j,t,bb]-blocks[j,t,bb])
                                gain=st[k,TF]-prices[bb]+(over if waste==O else spill)
                                if x<threshold or gain<=0:continue
                                if q[DA,j,t]<.5:q[DA,j,t]=1.;active[j]+=1.
                                blocks[j,t,bb]+=x
                                q[DS,j,t]+=x;q[DX,j,late]+=x;q[T,k,t]-=x
                                q[waste,s,late]-=x
                                if waste==WW:q[WI,s,late]+=x
                                if waste==SW:q[SO,s,late]+=x
                                for h in range(t,late):q[DB,j,h]+=dt*x
                                send_path(f,dest,t,x);send_path(f,src,late,x)
                                # Re-read after the only write to this hour in this block.
                                room=room_path(f,src,late)
                                saved+=dt*x*gain;shifted+=dt*x;edits+=1
                                left-=x;recovery-=x
                            if min(left,recovery)<.05:break
    return q,f,blocks,saved,shifted,edits

def run_pair(c,base,rr,ix,allow=True,repeat=7,flip=False):
    """Measure only the warm correction, alternating orders on identical inputs."""
    from .benchmark_native_dr_thermal import move, perf_counter
    args=(base[2],base[4],base[3],c.st,c.dyn,c.costs,c.block,c.dr_cost,rr,ix,allow)
    reference=move(*args)
    newer=move_screened(*args)
    assert all(np.array_equal(a,b) for a,b in zip(reference,newer))
    ns=[[],[]]
    fns=(move,move_screened)
    for it in range(repeat):
        for j in ((1,0) if bool(it%2)^flip else (0,1)):
            t=perf_counter()
            result=fns[j](*args)
            ns[j].append(perf_counter()-t)
            assert all(np.array_equal(a,b) for a,b in zip(result,reference))
    return reference, ns
