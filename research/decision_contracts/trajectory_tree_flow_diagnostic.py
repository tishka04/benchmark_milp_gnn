"""Audited relative flow pressure on native lossless transport trees.

This is a diagnostic only: thermal/storage perturbations are isolated while
other injections stay frozen. A positive exceedance is not a claim that the
decoded plan violates a line nor that the intervention caused unserved energy.
"""
import numpy as np


def subtree_cut(topology, delta):
    """Signed line increments, signed root exchange, limits, and cut-side zones."""
    delta=np.asarray(delta,dtype=np.float64)
    acc=delta.copy()
    n,t=acc.shape
    assert len(topology)==n
    flow=np.empty((n-1,t))
    limits=np.empty(n-1)
    zone=np.empty(n-1,dtype=int)
    seen=set()
    used=set()
    root=None
    for v,p,l,sg,cap in topology:
        u,parent,line=int(v),int(p),int(l)
        assert 0<=u<n and u not in seen and cap>=0.
        seen.add(u)
        if parent<0:
            assert root is None and len(seen)==n and line<0
            root,root_cap=acc[u].copy(),float(cap)
        else:
            assert 0<=parent<n and parent not in seen and 0<=line<n-1 and line not in used
            assert sg in (-1.,1.)
            used.add(line)
            flow[line]=sg*acc[u]
            limits[line]=cap
            zone[line]=u
            acc[parent]+=acc[u]
    assert root is not None
    np.testing.assert_allclose(root,delta.sum(0),rtol=0.,atol=1.e-7)
    return flow,root,limits,root_cap,zone


def signed_pressure(topology,base_flow,base_market,delta):
    df,root,cap,root_cap,zone=subtree_cut(topology,delta)
    # Absorb change in net grid injection at the root before interpreting
    # local excesses. Border violations are reported independently.
    base_flow=np.asarray(base_flow,dtype=float)
    base_market=np.asarray(base_market,dtype=float)
    link_want=base_flow+df
    positive=np.maximum(link_want-cap[:,None],0.)
    negative=np.maximum(-cap[:,None]-link_want,0.)
    exceed=positive+negative
    border=np.maximum(np.abs(base_market+root)-root_cap,0.)
    root_ok=border<=1.e-7
    near=exceed>1.e-7
    where=np.unravel_index(int(np.argmax(exceed)),exceed.shape) if exceed.size else None
    return dict(border_bad_hours=int(np.count_nonzero(~root_ok)),
                root_change_max_mw=float(np.max(np.abs(root))),
                border_max_mw=float(np.max(border)),
                line_bad_hours=int(np.count_nonzero(near)),
                balanced_line_bad_hours=int(np.count_nonzero(near[:,root_ok])),
                balanced_excess_mwh_proxy=float(exceed[:,root_ok].sum()),
                max_excess_mw=float(exceed.max(initial=0.)),
                max_excess_line=int(where[0]) if where and exceed[where]>1.e-7 else None,
                max_excess_cut_zone=int(zone[where[0]]) if where and exceed[where]>1.e-7 else None,
                max_excess_hour=int(where[1]) if where and exceed[where]>1.e-7 else None)


def decoded_pressure(c,raw0,raw1):
    """Check both decoded balances, then isolate local T/storage changes."""
    from .benchmark_native_decoder import T,N,SO,WI,H,B,C,PD,P,DS,DX,R,D,SL,O
    for q in (raw0,raw1):
        a=q[2]
        injection=(a[T]+a[N]+a[SO]+a[WI]+a[H]+a[B]-a[C]+a[PD]-a[P]
                   +a[DS]-a[DX]+c.dyn[:,:,R]-c.dyn[:,:,D]+a[SL]-a[O])
        flows,border,*_=subtree_cut(c.topology,injection)
        np.testing.assert_allclose(flows,q[4],rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(border,q[5][1]-q[5][0],rtol=0.,atol=1.e-7)
    a,b=raw0[2],raw1[2]
    phys=(b[T]+b[B]-b[C]+b[PD]-b[P])-(a[T]+a[B]-a[C]+a[PD]-a[P])
    diagnostic=signed_pressure(c.topology,raw0[4],raw0[5][1]-raw0[5][0],phys)
    diagnostic["balanced_excess_mwh_proxy"]*=float(c.costs[0])
    return diagnostic


def _check():
    # Same nodal squared errors and balance, different transfer through cut 0.
    topo=np.array([[2,1,1,-1,10],[3,0,2,1,10],[1,0,0,1,1],[0,-1,-1,1,10]])
    a=np.array([-1,1,1,-1],dtype=float)[:,None]
    b=np.array([-1,1,-1,1],dtype=float)[:,None]
    assert float((a*a).mean())==float((b*b).mean())
    x,root,*_=subtree_cut(topo,a)
    y,r,*_=subtree_cut(topo,b)
    assert x[0,0]==2 and y[0,0]==0 and root[0]==r[0]==0
    assert x[1,0]==-1 and y[1,0]==1
    base=np.array([[.75],[0.],[0.]])
    z=signed_pressure(topo,base,np.zeros(1),a)
    w=signed_pressure(topo,base,np.zeros(1),b)
    assert z["max_excess_mw"]==1.75 and w["max_excess_mw"]==0
    c=np.array([0.,0.,0.,3.])[:,None]
    z=signed_pressure(topo,base,np.array([9.]),c)
    assert z["border_bad_hours"]==1 and z["border_max_mw"]==2
    print("Signed cut reconstruction smoke checks passed")


if __name__=="__main__":
    _check()
