"""Two-hour merit adjustment with one carbon budget across both changed hours."""
import numpy as np
from .native_merit_stack_external import bands,clear_compiled
from .benchmark_native_decoder import T,N,SO,SW,WI,WW,O,TF,NK,TC,NC,S,W
EPS=1.e-7

def apply_pooled(c,base,hours,extra):
    x=base[2];dt=c.costs[0]
    cap=c.costs[12];root=int(c.topology[-1,0])
    buy,sell=c.costs[1],-c.costs[2]
    # The exact scalar cap uses the native common fossil direct-CO2 factor.
    if abs(buy-sell)>EPS or np.ptp(c.st[:,TF])>EPS:return base,False
    f=base[4];th,nu=bands(c,x)
    result=x.copy();newflows=f.copy();market=base[5].copy()
    links=np.zeros(len(c.st)); fields=[]
    for j,p,l,sg,cp in c.topology:
        if p<0:links[int(j)]+=cap
        else:links[int(j)]+=cp;links[int(p)]+=cp
    prices=np.column_stack((c.st[:,TF],c.st[:,NK],np.full(len(links),-c.costs[4]),
                            np.full(len(links),-c.costs[4]),np.full(len(links),-c.costs[6]),
                            np.full(len(links),buy)))
    fees=[0.]
    for k in np.unique(prices[:,1:]-prices[0,0]):
        if k>EPS:fees.extend((max(0.,k-1.e-6),k+1.e-6))
    cap_fossil=0.; old_obj=0.
    for h in hours:
        old=np.column_stack((x[T,:,h],x[N,:,h],x[SO,:,h],x[WI,:,h],-x[O,:,h],np.zeros(len(links))))
        old[root,5]=market[0,h]-market[1,h]
        realized=np.zeros(len(links))
        for j,p,l,sg,cp in c.topology:
            if p<0:continue
            val=sg*f[int(l),h]
            realized[int(j)]+=val;realized[int(p)]-=val
        fixed=realized-old.sum(1)+extra[:,h]
        lo=np.column_stack((th[0][:,h],nu[0][:,h],np.zeros(len(links)),np.zeros(len(links)),
                            -(x[O,:,h]+links+c.st[:,TC]+c.st[:,NC]+c.dyn[:,h,S]+c.dyn[:,h,W]+1.),
                            np.zeros(len(links))))
        hi=np.column_stack((th[1][:,h],nu[1][:,h],c.dyn[:,h,S],c.dyn[:,h,W],
                            np.zeros(len(links)),np.zeros(len(links))))
        lo[root,5]=-cap;hi[root,5]=cap
        assert np.all(old>=lo-1.e-5) and np.all(old<=hi+1.e-5)
        cap_fossil+=float(old[:,0].sum())
        old_obj+=float(np.sum(prices*old))
        fields.append((h,fixed,lo,hi))
    prev=None;chosen=None;new_obj=float("inf")
    for fee in fees:
        weight=prices.copy();weight[:,0]+=fee
        opts=[]
        for _,fixed,lo,hi in fields:
            ok,option=clear_compiled(c.topology,fixed,lo,hi,weight)
            if not ok:return base,False
            opts.append(option)
        quantity=sum(float(o[:,0].sum()) for o in opts)
        if prev is not None and prev[0]>cap_fossil+EPS and quantity<cap_fossil-EPS:
            w=(cap_fossil-quantity)/(prev[0]-quantity)
            mix=[w*a+(1.-w)*b for a,b in zip(prev[1],opts)]
            v=sum(float(np.sum(prices*y)) for y in mix)
            if v<new_obj-EPS:chosen=mix;new_obj=v
        prev=(quantity,opts)
        if quantity>cap_fossil+EPS:continue
        v=sum(float(np.sum(prices*y)) for y in opts)
        if v<new_obj-EPS:chosen=opts;new_obj=v
    if chosen is None:return base,False
    assert sum(float(o[:,0].sum()) for o in chosen)<=cap_fossil+1.e-6
    for (h,fixed,_,_),o in zip(fields,chosen):
        z=fixed+o.sum(1)
        for k,p,l,sg,cp in c.topology:
            k,p,l=int(k),int(p),int(l)
            if p<0:
                assert abs(z[k])<1.e-5
                continue
            assert abs(z[k])<=cp+1.e-5
            newflows[l,h]=sg*z[k]
            z[p]+=z[k]
        result[T,:,h]=o[:,0];result[N,:,h]=o[:,1]
        result[SO,:,h]=o[:,2];result[SW,:,h]=c.dyn[:,h,S]-o[:,2]
        result[WI,:,h]=o[:,3];result[WW,:,h]=c.dyn[:,h,W]-o[:,3]
        result[O,:,h]=-o[:,4]
        trade=o[root,5]
        market[0,h]=max(0.,trade);market[1,h]=max(0.,-trade)
        market[2,h]=trade>EPS
    return (base[0]+dt*(new_obj-old_obj),base[1],result,base[3],newflows,market),True
