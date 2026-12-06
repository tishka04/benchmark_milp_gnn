"""Projection with scenario-specific replay margins and explicit certification."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
import osqp

from .threshold import Network, augment


@dataclass(frozen=True)
class Trace:
    x: np.ndarray
    h: tuple[int,...]
    u: tuple[int,...]
    a: np.ndarray
    b: np.ndarray


def trace(net,x):
    h,u=net.trace(x)
    return Trace(x,h,u,net.first@augment(x),net.second@augment(h))


def flatten(net):
    return np.r_[net.first.ravel(),net.second.ravel()]


def local_rows(net,t,h,u,kappa):
    out=[]
    for layer,z,target,previous,score in [(net.first, t.x, h,t.h,t.a),
                                          (net.second,h,u,t.u,t.b)]:
        r=augment(z)
        y=np.asarray(target)
        rhs=np.where(y!=previous,kappa,np.minimum(kappa,np.abs(score)/2))
        out.append(((2*y-1)[:,None]*r, rhs))
    return out


def lower_bound(net,current,h,u,kappa):
    val=0.
    for a,(rows,rhs) in zip((net.first,net.second),local_rows(net,current,h,u,kappa),strict=True):
        deficits=np.maximum(0,rhs-np.sum(rows*a,axis=1))
        val+=.5*float(np.sum(deficits**2/np.sum(rows**2,axis=1)))
    return val


def realize_plan(net,current,h,u,anchors,kappa=.1,freeze_hidden=False):
    """Solve for delta, not absolute weights. Return (proposal, cost, status)."""
    blocks=[local_rows(net,current,h,u,kappa)]
    blocks.extend(local_rows(net,t,t.h,t.u,kappa) for _,t in anchors)
    start=1 if freeze_hidden else 0
    mats=[]
    rhs=[]
    theta=flatten(net)[net.first.size if freeze_hidden else 0:]
    for k in range(start,2):
        layer=(net.first,net.second)[k]
        for j in range(len(layer)):
            mats.append(sparse.csc_matrix(np.stack([z[k][0][j] for z in blocks])))
            rhs.extend(z[k][1][j] for z in blocks)
    A=sparse.block_diag(mats,format="csc")
    rhs=np.asarray(rhs)
    if np.min(A@theta-rhs)>=-1e-10:
        flat=theta
    else:
        solver=osqp.OSQP()
        solver.setup(P=sparse.eye(len(theta),format="csc"),q=np.zeros(len(theta)),
                     A=A,l=rhs-A@theta,u=np.full(len(rhs),np.inf),verbose=False,
                     eps_abs=1e-8,eps_rel=1e-8,max_iter=4000,polishing=True)
        ans=solver.solve(raise_error=False)
        if ans.info.status_val!=1 or ans.x is None:
            return None,None,str(ans.info.status)
        flat=theta+ans.x
    if np.min(A@flat-rhs)<-1e-6:
        return None,None,"margin_violation"
    if freeze_hidden:
        proposal=Network(net.first.copy(),flat.reshape(net.second.shape))
    else:
        proposal=Network(flat[:net.first.size].reshape(net.first.shape),
                         flat[net.first.size:].reshape(net.second.shape))
    if proposal.trace(current.x)!=(h,u):
        return None,None,"forward_mismatch"
    if any(proposal.trace(t.x)!=(t.h,t.u) for _,t in anchors):
        return None,None,"anchor_mismatch"
    delta=flat-theta
    return proposal,float(.5*delta@delta),"solved"


def merge_provenance(left,right):
    from .contracts import conjunction
    return conjunction(left,right)

