"""Ablation of learned nodal reserve parameterization and headroom loss."""
import numpy as np
import torch
from numba import njit
from .coupled_full_outcome import center, hard_commit
from .coupled_grid import slices
from .coupled_compiled_network import ctr, affine_act

def score(g,profile,raw,controls,structured,details=False,co_design=False,trace=False):
    d,re,s0=profile
    t=d.shape[-1]
    ctl=controls.clamp(0,1)
    a=[ctl[:,s] for s in slices(g,t)]
    dims=(len(g.plants),g.zones,g.zones,g.zones,len(g.lines),len(g.plants),len(g.lines))
    th,renew,sto,dr,line,res,wires=(c.reshape(len(c),n,t) for n,c in zip(dims,a,strict=True))
    bits=hard_commit(g,raw.reshape(len(raw),len(g.plants),t))
    s=s0
    debt=torch.zeros_like(s0)
    cs=[]; ds=[]; df=[]; rc=[]
    for h in range(t):
        left=t-h-1
        lo=torch.maximum((s-g.battery_power/g.eta).clamp(min=0),s0-left*g.eta*g.battery_power)
        hi=torch.minimum((s+g.eta*g.battery_power).clamp(max=g.battery_energy),
                         s0+left*g.battery_power/g.eta)
        sn=center(lo,hi,s,sto[:,:,h]) if left else s0
        lo=(debt-g.dr_recovery).clamp(min=0)
        hi=(debt+(.30*d[:,:,h]).clamp(max=g.dr_cap)).clamp(max=min(g.dr_backlog,left*g.dr_recovery))
        dn=center(lo,hi,debt,dr[:,:,h]) if left else 0.*debt
        cs.append((sn-s).clamp(min=0)/g.eta)
        ds.append((s-sn).clamp(min=0)*g.eta)
        df.append((dn-debt).clamp(min=0))
        rc.append((debt-dn).clamp(min=0))
        s,debt=sn,dn
    charge,dis,defr,recover=(torch.stack(seq,dim=-1) for seq in (cs,ds,df,rc))
    u=d.new_tensor([v.up for v in g.plants])
    v=d.new_tensor([v.down for v in g.plants])
    c=d.new_tensor([v.capacity for v in g.plants])
    reach=(c/v).ceil().expand_as(bits[:,:,0])
    envelope=[]
    for k in range(t-1,-1,-1):
        reach=torch.where(bits[:,:,k],reach+1,0.)
        envelope.append(torch.minimum(reach*v,c))
    cap=d.new_tensor([l[2] for l in g.lines])
    flow=(2*line-1)*cap[:,None]
    balance0=d-defr+recover+charge-dis+torch.cat([flow,-flow],dim=1)
    usable=re*renew
    target=balance0-usable
    old=torch.zeros_like(envelope[0])
    out=[]
    for h in range(t):
        lo=(old-v).clamp(min=0)
        hi=torch.minimum(old+u,envelope[-1-h])
        hi=torch.maximum(hi,lo)
        l0,l1=lo[:,::2],lo[:,1::2]
        h0,h1=hi[:,::2],hi[:,1::2]
        if co_design:
            # Reserve carve only where it consumes reachable energy
            # capacity. Infeasible latent requests are clipped physically.
            r0=torch.minimum(h0-l0,u[::2]*g.reserve_window)
            r1=torch.minimum(h1-l1,u[1::2]*g.reserve_window)
            req=d[:,:,h]*g.reserve_fraction
            rr=res[:,::2,h]*torch.minimum(req,r0+r1)
            lower=(rr-r1).clamp(min=0)
            upper=torch.minimum(rr,r0)
            p0r=lower+res[:,1::2,h]*(upper-lower)
            h0=h0-p0r
            h1=h1-(rr-p0r)
        l,hmax=l0+l1,h0+h1
        q0=torch.minimum(hmax,torch.maximum(l,target[:,:,h]))
        # First command chooses signed correction, second chooses feasible split.
        corr=.5*(hmax-l)*torch.tanh(2*(controls[:, :4*t].reshape(-1,4,t)[:,::2,h]-.5))
        q=torch.minimum(hmax,torch.maximum(l,q0+corr))
        lower=torch.maximum(l0,q-h1)
        upper=torch.minimum(h0,q-l1)
        p0=lower+th[:,1::2,h]*(upper-lower).clamp(min=0)
        old=torch.stack((p0,q-p0),dim=-1).flatten(1)
        out.append(old)
    p=torch.stack(out,dim=-1)
    gen=torch.stack([p[:,[i for i,v in enumerate(g.plants) if v.zone==z]].sum(1)
                     for z in range(g.zones)],dim=1)
    needed=list((d-defr+recover+charge-dis-gen).unbind(1))
    caps=torch.minimum((c[:,None]*bits-p).clamp(min=0),u[:,None]*g.reserve_window)
    cap_z=caps.reshape(-1,2,2,t).sum(dim=2)
    req_z=d*g.reserve_fraction
    remain=(cap[:,None]-flow.abs()).clamp(min=0)
    shortage=(req_z-cap_z).clamp(min=0)
    surplus=(cap_z-req_z).clamp(min=0)
    spillable=torch.minimum(remain.squeeze(1),torch.minimum(shortage[:,0],surplus[:,1])
                     +torch.minimum(shortage[:,1],surplus[:,0]))
    floor=shortage.sum((1,2))-spillable.sum(1)
    if structured:
        # The network chooses transfer and per-zone total/split. Boxes enforce physics.
        q=2*wires[:,0]-1
        exchange=q*torch.where(q>=0,torch.minimum(remain[:,0],cap_z[:,0]),
                                    torch.minimum(remain[:,0],cap_z[:,1]))
        net_z=torch.stack((exchange,-exchange),dim=1)
        export=net_z.clamp(min=0)
        qz=center(export,cap_z,req_z+net_z,res[:,::2])
        cap0,cap1=caps[:,::2],caps[:,1::2]
        low=(qz-cap1).clamp(min=0)
        high=torch.minimum(cap0,qz)
        r0=low+res[:,1::2]*(high-low).clamp(min=0)
        avail=torch.stack((r0,qz-r0),dim=2).reshape(-1,4,t)
        reserve=list((qz-net_z).unbind(1))
    else:
        avail=caps*res
        reserve=[avail[:,[i for i,v in enumerate(g.plants) if v.zone==z]].sum(1)
                 for z in range(g.zones)]
    free=list(reserve)
    for j,(i,k,capacity) in enumerate(g.lines):
        needed[i]=needed[i]+flow[:,j]
        needed[k]=needed[k]-flow[:,j]
        if not structured:
            room=(capacity-flow[:,j].abs()).clamp(min=0)
            w=2*wires[:,j]-1
            net=w*torch.where(w>=0,torch.minimum(free[i],room),torch.minimum(free[k],room))
            free[i]=free[i]-net.clamp(min=0)
            free[k]=free[k]-(-net).clamp(min=0)
            reserve[i]=reserve[i]-net
            reserve[k]=reserve[k]+net
    lack=(d*g.reserve_fraction-torch.stack(reserve,dim=1)).clamp(min=0)
    req=lack.sum((1,2))
    need=torch.stack(needed,dim=1)
    balance=need-torch.minimum(usable,need.clamp(min=0))
    back=balance.clamp(min=0).sum((1,2))
    spill=(-balance).clamp(min=0).sum((1,2))
    old=torch.cat([torch.zeros_like(bits[:,:,:1]),bits[:,:,:-1]],dim=2)
    ons=bits&~old
    fuels=d.new_tensor([v.fuel for v in g.plants])
    online=d.new_tensor([v.online for v in g.plants])
    startup=d.new_tensor([v.startup for v in g.plants])
    cost=(p*fuels[:,None]+online[:,None]*bits+startup[:,None]*ons).sum((1,2))
    cost=cost+g.dr_price*defr.sum((1,2))+g.backup_price*back+g.spill_price*spill+g.reserve_price*avail.sum((1,2))+g.reserve_shortfall_price*req
    data=torch.stack([cost,req,back,floor],dim=1)
    if trace:
        trajectories=dict(thermal=p,battery=dis-charge,debt=(defr-recover).cumsum(-1),
                          flow=flow,reserve=torch.stack(reserve,dim=1))
        return data,balance.clamp(min=0),lack,trajectories
    return (data,balance.clamp(min=0),lack) if details else data


@njit(cache=True)
def deliver(d,re,s0,u,c,b,a,structured,co_design=False):
    T=d.shape[1];nz=2;ng=4
    cap,e,pwr,eta,dc,de,dp,dprice,bprice,sprice,frac,window,rprice,shortprice=c
    t0=ng*T;t1=t0+2*T;t2=t1+2*T;t3=t2+2*T;t4=t3+T;t5=t4+ng*T
    on=np.zeros((4,T),np.int64)
    soc=np.zeros((2,T+1));debt=soc.copy()
    ch=np.zeros((2,T));ds=ch.copy();df=ch.copy();rc=ch.copy()
    flow=np.zeros((1,T));rf=flow.copy()
    p=np.zeros((4,T));res=p.copy(); envelope=p.copy(); hr=p.copy()
    used=ch.copy();backup=ch.copy();spill=ch.copy();rdef=ch.copy()
    for i in range(4):
        left=0
        mins=int(u[i,6])
        for h in range(T):
            was=(h>0 and on[i,h-1]==1)
            if left>0 or (b[i*T+h]>=0 and (was or T-h>=mins)):
                on[i,h]=1
                if not was:left=mins
            left=max(0,left-1)
        nxt=T+100
        for h in range(T-1,-1,-1):
            if on[i,h]==0:nxt=h
            else:envelope[i,h]=min(u[i,0],(nxt-h)*u[i,2])
    for z in range(nz):
        soc[z,0]=s0[z]
        for h in range(T):
            left=T-h-1
            q=soc[z,h]
            lo=max(0.,q-pwr/eta,s0[z]-left*pwr*eta)
            hi=min(e,q+pwr*eta,s0[z]+left*pwr/eta)
            soc[z,h+1]=ctr(lo,hi,q,min(1.,max(0.,a[t1+z*T+h]))) if left else s0[z]
            g=debt[z,h]
            lo=max(0.,g-dp);hi=min(g+min(dc,.3*d[z,h]),de,left*dp)
            debt[z,h+1]=ctr(lo,hi,g,min(1.,max(0.,a[t2+z*T+h]))) if left else 0.
            delta=soc[z,h+1]-q; dd=debt[z,h+1]-g
            ch[z,h]=max(0.,delta)/eta; ds[z,h]=max(0.,-delta)*eta
            df[z,h]=max(0.,dd); rc[z,h]=max(0.,-dd)
    for h in range(T):
        f=(2*min(1.,max(0.,a[t3+h]))-1.)*cap
        flow[0,h]=f
        for z in range(2):
            i=2*z
            old0=p[i,h-1] if h else 0.
            old1=p[i+1,h-1] if h else 0.
            l0=max(0.,old0-u[i,2]); l1=max(0.,old1-u[i+1,2])
            h0=max(l0,min(envelope[i,h],old0+u[i,1]))
            h1=max(l1,min(envelope[i+1,h],old1+u[i+1,1]))
            if co_design:
                r0=min(h0-l0,u[i,1]*window)
                r1=min(h1-l1,u[i+1,1]*window)
                rr=min(1.,max(0.,a[t4+i*T+h]))*min(d[z,h]*frac,r0+r1)
                low_r=max(0.,rr-r1); high_r=min(rr,r0)
                share_r=min(1.,max(0.,a[t4+(i+1)*T+h]))
                p0r=low_r+share_r*(high_r-low_r)
                h0=h0-p0r; h1=h1-(rr-p0r)
            gg=d[z,h]-df[z,h]+rc[z,h]+ch[z,h]-ds[z,h]+(f if z==0 else -f)
            usable=re[z,h]*min(1.,max(0.,a[t0+z*T+h]))
            aa=min(1.,max(0.,a[i*T+h])); share=min(1.,max(0.,a[(i+1)*T+h]))
            l=l0+l1; high=h0+h1
            mid=min(high,max(l,gg-usable))
            corr=.5*(high-l)*np.tanh(2*(a[i*T+h]-.5))
            q=min(high,max(l,mid+corr))
            lower=max(l0,q-h1); upper=min(h0,q-l1)
            p[i,h]=lower+share*max(0.,upper-lower)
            p[i+1,h]=q-p[i,h]
            gap=gg-p[i,h]-p[i+1,h]
            used[z,h]=min(usable,max(0.,gap))
            backup[z,h]=max(0.,gap-used[z,h])
            spill[z,h]=max(0.,used[z,h]-gap)
            for ii in (i,i+1):
                hr[ii,h]=max(0.,min(u[ii,0]*on[ii,h]-p[ii,h],u[ii,1]*window))
        room=max(0.,cap-abs(f)); w=2*min(1.,max(0.,a[t5+h]))-1.
        if structured:
            c0=hr[0,h]+hr[1,h]; c1=hr[2,h]+hr[3,h]
            rr=w*min(room,c0 if w>=0 else c1)
            for z in range(2):
                i=2*z
                e=rr if z==0 else -rr
                hmax=hr[i,h]+hr[i+1,h]
                q=ctr(max(0.,e),hmax,d[z,h]*frac+e,min(1.,max(0.,a[t4+i*T+h])))
                ll=max(0.,q-hr[i+1,h]); hh=min(hr[i,h],q)
                res[i,h]=ll+min(1.,max(0.,a[t4+(i+1)*T+h]))*max(0.,hh-ll)
                res[i+1,h]=q-res[i,h]
        else:
            for i in range(4):
                res[i,h]=hr[i,h]*min(1.,max(0.,a[t4+i*T+h]))
            rr=w*min(room,(res[0,h]+res[1,h]) if w>=0 else (res[2,h]+res[3,h]))
        sr0=res[0,h]+res[1,h]; sr1=res[2,h]+res[3,h]
        rf[0,h]=rr
        for z in range(2):
            rdef[z,h]=max(0.,d[z,h]*frac-(sr0-rr if z==0 else sr1+rr))
    return (on,p,used,flow,soc,ch,ds,debt,df,rc,backup,spill,res,rf,rdef)



@njit(cache=True)
def forward(d,r,s,u,c,ws,mu,sd,asset,structured,co_design=False):
    f=np.concatenate((d.ravel(),r.ravel(),(d-r).ravel(),s,asset))
    f=(f-mu)/sd
    h=affine_act(ws[0],ws[1],f)
    h=affine_act(ws[2],ws[3],h)
    b=ws[4]@h+ws[5]
    a=ws[6]@h+ws[7]+.5
    return deliver(d,r,s,u,c,b,a,structured,co_design)
