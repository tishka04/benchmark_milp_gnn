"""Learn integer and continuous decisions from bounded, verified local alternatives."""
from dataclasses import dataclass

import numpy as np

from .joint_dispatch import decode, evaluate
from .joint_contrast import contrast_cutoff, matched_pool


METHODS=("frozen","independent","contracts")
MATCHED=("matched_contracts","contrastive")


@dataclass(frozen=True)
class Policy:
    representation: np.ndarray
    binary: np.ndarray
    continuous: np.ndarray

    def embedding(self,x):
        return np.r_[np.tanh(self.representation@np.r_[x,1.]),1.]

    def action(self,h):
        return (self.binary@h>=0).astype(int),self.continuous@h

    def predict(self,g,s,start,x):
        return decode(g,s,start,*self.action(self.embedding(x)))


def initialize(seed,inputs,bits,controls,width=32):
    rng=np.random.default_rng(seed)
    W=rng.normal(0,.7/np.sqrt(inputs),(width,inputs+1))
    bi=rng.normal(0,.12,(bits,width+1))
    co=rng.normal(0,.045,(controls,width+1))
    co[:,-1]=.55
    return Policy(W,bi,co)


@dataclass(frozen=True)
class Contract:
    scenario_id: str
    bits: np.ndarray
    controls: np.ndarray
    gain: float
    cost: float
    kind: str


def proposals(t,u,a,rng,budget,coalitions):
    """Same evaluation ceiling. Changes affect control coordinates, not LP labels."""
    n=len(u)
    g=n//t
    raw=np.clip(a,0,1)
    singles=[]
    extra=[]
    def single_bit(j):
        v=u.copy(); v[j]^=1
        return v,raw,"bit"
    def single_ctl(j):
        y=raw.copy(); y[j]=rng.choice((0.,.25,.75,1.))
        return u,y,"quantity"
    singles.extend(single_bit(j) for j in rng.permutation(n))
    singles.extend(single_ctl(j) for j in rng.permutation(len(raw)))
    if coalitions:
        for i in range(g):
            for start in range(t):
                for length in (2,3):
                    end=start+length
                    if end>t:
                        continue
                    v=u.copy()
                    v[i*t+start:i*t+end]=1-int(np.mean(u[i*t+start:i*t+end])>=.5)
                    y=raw.copy()
                    y[(i+2)*t-1+start:(i+2)*t-1+end]=float(v[i*t+start])
                    extra.append((v,y,"engagement_and_dispatch"))
        for j in range(len(raw)):
            y=raw.copy()
            other=int(rng.integers(len(y)-1))
            if other>=j:
                other+=1
            y[[j,other]]=rng.choice((0.,.25,.75,1.),2)
            extra.append((u,y,"joint_quantities"))
        for hour in range(t-1):
            v=u.copy()
            y=raw.copy()
            unit=int(rng.integers(g))
            v[unit*t+hour+1]=0
            y[hour]=1.
            if hour+1<t-1:
                y[hour+1]=0.
            extra.append((v,y,"shift_and_switch"))
    seen={(u.tobytes(),raw.tobytes())}
    A=[singles[j] for j in rng.permutation(len(singles))]
    B=[extra[j] for j in rng.permutation(len(extra))]
    chosen=0
    while A or B:
        seq=B if B and (chosen%2 or not A) else A
        v,y,label=seq.pop()
        key=(v.tobytes(),y.tobytes())
        if key in seen:
            continue
        if chosen>=budget:
            break
        seen.add(key)
        chosen+=1
        yield v,y,label


def realize(pol,h,u,a,target,margin=.1):
    """Analytic one-example minimum-norm head move; no LP, QP or relaxation."""
    norm=h@h
    changed=target.bits!=u
    sign=2*target.bits-1
    db=np.where(changed,sign*np.maximum(0,margin-sign*(pol.binary@h)),0.)
    # Unchanged effective controls keep their logits, even if clipped.
    dy=np.where(np.abs(target.controls-np.clip(a,0,1))>1e-10,target.controls-a,0.)
    return (Policy(pol.representation,pol.binary+np.outer(db,h)/norm,
                   pol.continuous+np.outer(dy,h)/norm),
            float((db@db+dy@dy)/(2*norm)))


def train_step(pol,grid,s,start,x,rng,method,budget=40,alternatives=8):
    if method not in METHODS+MATCHED or budget<0 or alternatives<1:
        raise ValueError("Invalid training configuration")
    h=pol.embedding(x)
    u,a=pol.action(h)
    valid,before=evaluate(grid,s,start,decode(grid,s,start,u,a))
    if not valid:
        raise RuntimeError("Initial output violated physical invariants")
    info=dict(id=s.id,method=method,before=before,after=before,
              candidate_evaluations=0,projections=0,accepted=False)
    if method=="frozen":
        return pol,info
    contracts=[]
    minimum=max(1.,.002*abs(before))
    if method in MATCHED:
        stream=proposals(s.T,u,a,rng,max(6*budget,1),True)
        pool,parts=matched_pool(stream,u,a,budget)
        assessed={}
        for key,(v,y,kind) in pool:
            ok,cost=evaluate(grid,s,start,decode(grid,s,start,v,y))
            info["candidate_evaluations"]+=1
            if ok:
                assessed[key]=(v,y,kind,cost)
        cutoff=contrast_cutoff(before,(obj[3] for key,obj in assessed.items() if key not in parts))
        info.update(best_isolated=cutoff,improving_group=0,passed_contrast=0,strict_coalitions=0)
        contrast_by_action={}
        for key,(v,y,kind,cost) in assessed.items():
            if before-cost<minimum:
                continue
            if key in parts:
                info["improving_group"]+=1
                constituent=[assessed[k][3] for k in parts[key] if k in assessed]
                if len(constituent)!=len(parts[key]):
                    raise RuntimeError("Missing feasible isolated counterfactual")
                margin=cutoff-cost
                wins=margin>=minimum
                strict=all(x>=before-1e-8 for x in constituent)
                info["passed_contrast"]+=int(wins)
                info["strict_coalitions"]+=int(strict)
                if method=="contrastive" and not wins:
                    continue
                contrast_by_action[(v.tobytes(),y.tobytes())]=(margin,strict,constituent)
            contracts.append(Contract(s.id,v,y,before-cost,cost,kind))
    else:
        contrast_by_action={}
        for v,y,kind in proposals(s.T,u,a,rng,budget,method=="contracts"):
            valid,cost=evaluate(grid,s,start,decode(grid,s,start,v,y))
            info["candidate_evaluations"]+=1
            if valid and before-cost>=minimum:
                contracts.append(Contract(s.id,v,y,before-cost,cost,kind))
    contracts.sort(key=lambda c:-c.gain)
    ranked=[]
    for c in contracts[:alternatives]:
        proposed,dist=realize(pol,h,u,a,c)
        new_u,new_a=proposed.action(h)
        info["projections"]+=1
        if not (np.array_equal(new_u,c.bits) and
                np.allclose(np.clip(new_a,0,1),c.controls,atol=1e-8,rtol=0.)):
            continue
        ok,cost=evaluate(grid,s,start,decode(grid,s,start,new_u,new_a))
        if ok and abs(cost-c.cost)<1e-5 and before-cost>=minimum-1e-7:
            ranked.append((dist,-c.gain,proposed,c,cost))
    if not ranked:
        return pol,info
    dist,_,new,c,cost=min(ranked,key=lambda a:a[:2])
    info.update(after=cost,accepted=True,kind=c.kind,weight_distance=dist,
                changed_bits=int(np.count_nonzero(c.bits!=u)),
                changed_controls=int(np.count_nonzero(np.abs(c.controls-np.clip(a,0,1))>1e-10)))
    key=(c.bits.tobytes(),c.controls.tobytes())
    if key in contrast_by_action:
        margin,strict,parts=contrast_by_action[key]
        info.update(contrast_margin=margin,strict_coalition=strict,isolated_costs=parts)
    return new,info

