"""Independent compiled staged merit/flex rule for the 2-zone full-plan benchmark."""
import numpy as np
from numba import njit
from .coupled_grid import Plan


def parameters(g):
    u=np.array([[p.capacity,p.up,p.down,p.fuel,p.online,p.startup,p.min_on] for p in g.plants])
    c=np.array([g.lines[0][2],g.battery_energy,g.battery_power,g.eta,g.dr_cap,g.dr_backlog,
                g.dr_recovery,g.dr_price,g.backup_price,g.spill_price,g.reserve_fraction,
                g.reserve_window,g.reserve_price,g.reserve_shortfall_price])
    return u,c


@njit(cache=True)
def balance(d,r,s0,u,c,flex_d,flex_b,advance,margin,line_n,mode):
    t=d.shape[1]; zc=2
    cap,e,pwr,eta,dc,de,dp,dprice,bprice,sprice,frac,window,rprice,shortprice=c
    ss=np.zeros((2,t+1)); debt=np.zeros((2,t+1))
    for z in range(zc):
        ss[z,:]=s0[z]
        best_b=0.; best_d=0.
        ab=0;bb=1;sb=0.;ad=0;bd=1;sd=0.
        for a in range(t-1):
            pa=30.+max(-30.,1.4*(d[z,a]-r[z,a]))+max(0.,d[z,a]-r[z,a]-u[2*z,0])*4
            for b in range(a+1,t):
                pb=30.+max(-30.,1.4*(d[z,b]-r[z,b]))+max(0.,d[z,b]-r[z,b]-u[2*z,0])*4
                v=flex_b*min(pwr*eta,e-s0[z])
                q=(pb*eta*eta-pa)*v
                if q>best_b:
                    best_b=q;ab=a;bb=b;sb=v
                v=flex_b*min(pwr*eta,s0[z])
                q=(pa*eta*eta-pb)*v
                if q>best_b:
                    best_b=q;ab=a;bb=b;sb=-v
                v=flex_d*min(dc,.3*d[z,a],dp,de)
                q=(pa-pb-dprice)*v
                if q>best_d:
                    best_d=q;ad=a;bd=b;sd=v
        for h in range(ab+1,bb+1): ss[z,h]+=sb
        for h in range(ad+1,bd+1): debt[z,h]+=sd
    ch=np.zeros((2,t)); dis=ch.copy(); defer=ch.copy(); rec=ch.copy()
    net=ch.copy()
    for z in range(2):
        for h in range(t):
            ds=ss[z,h+1]-ss[z,h];dd=debt[z,h+1]-debt[z,h]
            ch[z,h]=max(0.,ds)/eta;dis[z,h]=max(0.,-ds)*eta
            defer[z,h]=max(0.,dd);rec[z,h]=max(0.,-dd)
            net[z,h]=d[z,h]+ch[z,h]-dis[z,h]-defer[z,h]+rec[z,h]
    on=np.zeros((4,t),np.int64)
    for z in range(2):
        on[2*z,:]=1
        left=0
        mins=int(u[2*z+1,6])
        for h in range(t):
            demand_h=net[z,h]-r[z,h]+frac*d[z,h]+margin
            k=min(t-1,h+advance)
            demand_k=net[z,k]-r[z,k]+frac*d[z,k]+margin
            reach_h=min(u[2*z,0],u[2*z,1]*(h+1))
            reach_k=min(u[2*z,0],u[2*z,1]*(k+1))
            prev=(h>0 and on[2*z+1,h-1]==1)
            use=(mode==1 or demand_h>reach_h or demand_k>reach_k)
            if left>0 or (use and (prev or h+mins<=t)):
                on[2*z+1,h]=1
                if not prev: left=mins
            left=max(0,left-1)
    env=np.zeros((4,t))
    p=np.zeros((4,t)); renew=np.zeros((2,t));flow=np.zeros((1,t))
    backup=np.zeros((2,t));spill=backup.copy();deficit=backup.copy()
    reserve=p.copy();rf=flow.copy()
    for i in range(4):
        nextoff=t+100
        for h in range(t-1,-1,-1):
            if on[i,h]==0: nextoff=h
            else:env[i,h]=min(u[i,0],(nextoff-h)*u[i,2])
    cost=0.;bs=0.;rs=0.
    lo=np.zeros(4);hi=np.zeros(4)
    pf=np.zeros(4);avail=np.zeros(4);b=np.zeros(2);s=np.zeros(2);re=np.zeros(2)
    sr=np.zeros(2);rreq=np.zeros(2)
    for h in range(t):
        for i in range(4):
            prev=p[i,h-1] if h>0 else 0.
            lo[i]=max(0.,prev-u[i,2]);hi[i]=min(env[i,h],prev+u[i,1])
        best=1.e30
        for j in range(line_n):
            f=0. if line_n==1 else cap*(2*j/(line_n-1)-1.)
            weight=0.
            for z in range(2):
                k=2*z
                need=net[z,h]+(f if z==0 else -f)
                rest=max(0.,need-r[z,h]-lo[k]-lo[k+1])
                pf[k]=lo[k]+min(rest,max(0.,hi[k]-lo[k]))
                pf[k+1]=lo[k+1]+min(max(0.,rest-(pf[k]-lo[k])),max(0.,hi[k+1]-lo[k+1]))
                rem=need-pf[k]-pf[k+1]
                re[z]=min(r[z,h],max(0.,rem))
                b[z]=max(0.,rem-re[z]);s[z]=max(0.,re[z]-rem)
                rreq[z]=frac*d[z,h]
                for i in range(k,k+2):
                    avail[i]=max(0.,min(u[i,0]*on[i,h]-pf[i],u[i,1]*window))
                sr[z]=avail[k]+avail[k+1]
                weight+=b[z]*bprice+s[z]*sprice+pf[k]*u[k,3]+pf[k+1]*u[k+1,3]
            exp=0.
            room=cap-abs(f)
            if sr[0]>rreq[0] and sr[1]<rreq[1]:
                exp=min(room,sr[0]-rreq[0],rreq[1]-sr[1])
            elif sr[1]>rreq[1] and sr[0]<rreq[0]:
                exp=-min(room,sr[1]-rreq[1],rreq[0]-sr[0])
            src0=min(sr[0],rreq[0]+max(0.,exp));src1=min(sr[1],rreq[1]+max(0.,-exp))
            sh0=max(0.,rreq[0]-src0+exp);sh1=max(0.,rreq[1]-src1-exp)
            weight+=(sh0+sh1)*shortprice+(src0+src1)*rprice
            # One-hour dispatch prioritizes true cost; no loss in validity.
            if weight<best:
                best=weight
                p[:,h]=pf
                renew[:,h]=re
                flow[0,h]=f;rf[0,h]=exp
                backup[:,h]=b;spill[:,h]=s
                deficit[0,h]=sh0;deficit[1,h]=sh1
                reserve[0,h]=min(avail[0],src0);reserve[1,h]=src0-reserve[0,h]
                reserve[2,h]=min(avail[2],src1);reserve[3,h]=src1-reserve[2,h]
        cost+=best+dprice*(defer[0,h]+defer[1,h])
        rs+=deficit[0,h]+deficit[1,h];bs+=backup[0,h]+backup[1,h]
        for i in range(4):
            if on[i,h]==1:
                cost+=u[i,4]
                if h==0 or on[i,h-1]==0:cost+=u[i,5]
    return np.array([cost,rs,bs]),(on,p,renew,flow,ss,ch,dis,debt,defer,rec,backup,spill,reserve,rf,deficit)


def proposals():
    # Fixed independent of test outcomes: cheap prefixes precede finer search.
    rows=[(0.,0.,0,0.,1,1)]
    for dr,b in ((0.,0.),(.85,.85),(1.,1.),(.6,1.),(1.,.6),(.6,.6)):
        for adv in (1,0,2):
            for margin in (0.,-5.,5.,12.):
                rows.append((dr,b,adv,margin,9,0))
    return np.array(rows,dtype=float)


@njit(cache=True)
def prefix(d,r,s0,u,c,options,start,end,best,idx):
    # Return two separate precommitted scalarizations of service and cost,
    # retaining the leading candidate in each for future timed stages.
    for j in range(start,end):
        dr,bat,advance,margin,n,mode=options[j]
        m,_=balance(d,r,s0,u,c,dr,bat,int(advance),margin,int(n),int(mode))
        for k in range(len(idx)):
            cw=0. if k==0 else 500.
            bw=0. if k==0 else 500.
            val=m[0]+cw*m[1]+bw*m[2]
            prev=best[k,0]+cw*best[k,1]+bw*best[k,2]
            if idx[k]<0 or val<prev:
                best[k]=m
                idx[k]=j
    return best,idx


def trace(g,x,opts,par):
    from time import perf_counter_ns
    par0,par1=par
    best=np.full((2,3),np.inf)
    idx=np.full(2,-1,dtype=np.int64)
    rows=[]
    t=perf_counter_ns()
    low=0
    ready={}
    for end in (1,8,24,len(opts)):
        best,idx=prefix(x.demand,x.renewable,x.start_soc,par0,par1,opts,low,end,best,idx)
        plans=[]
        for k in idx:
            if k not in ready:
                ready[k]=replay(g,x,opts,par,k)[1]
            plans.append(ready[k])
        dur=(perf_counter_ns()-t)/1e6
        rows.append((dur,best.copy(),idx.copy(),plans))
        low=end
    return rows


def replay(g,x,opts,par,idx):
    dr,bat,adv,m,n,mode=opts[idx]
    score,fields=balance(x.demand,x.renewable,x.start_soc,*par,dr,bat,int(adv),m,int(n),int(mode))
    return score,Plan(*fields)

