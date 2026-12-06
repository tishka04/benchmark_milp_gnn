"""Fixed calendar banks and context-bound contracts; never read MILP labels."""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product

import numpy as np

from .uc import Witness


def context(problem,scenario):
    return sha256(repr((problem,scenario)).encode()).hexdigest()


@dataclass(frozen=True)
class Candidate:
    context: str
    witness: Witness


@dataclass(frozen=True)
class UCContract:
    candidate: Candidate
    incumbent: tuple[int,...]
    gain: float

    @property
    def target(self):
        return self.candidate.witness.schedule

    @property
    def benefit_id(self):
        return (self.candidate.context,self.target)

    @property
    def changes(self):
        return tuple(j for j,(a,b) in enumerate(zip(self.incumbent,self.target,strict=True)) if a!=b)

    @property
    def preserves(self):
        return tuple(j for j,(a,b) in enumerate(zip(self.incumbent,self.target,strict=True)) if a==b)


def make_contract(candidate,incumbent,expected_context):
    if candidate.context != expected_context:
        raise ValueError("Candidate belongs to another scenario or model")
    return UCContract(candidate,incumbent.schedule,incumbent.cost-candidate.witness.cost)


def bank_schedules(problem,x,rng,size=32):
    t,g=x.T,len(problem.units)
    if not 1<=size<=2**(g*t):
        raise ValueError("Invalid bank size")
    bank={}
    def add(a):
        if len(bank)<size:
            bank.setdefault(tuple(int(i) for i in np.asarray(a).ravel()),None)
    add(np.zeros((g,t)))
    add(np.ones((g,t)))
    for i in range(g):
        a=np.zeros((g,t)); a[i]=1; add(a)
    for price_shift in (0,-15,15):
        for reserve in (0,15,30):
            available=np.maximum(0,np.asarray(x.demand)-np.asarray(x.renewable)-reserve)
            a=np.stack([(available>sum(q.capacity for q in problem.units[:i])) &
                        (np.asarray(x.price)+price_shift>u.variable)
                        for i,u in enumerate(problem.units)])
            add(a)
    blocks=[(i,s,e) for i in range(g) for s in range(t) for e in range(s+1,t+1)]
    for k,j in enumerate(rng.permutation(len(blocks))):
        if len(bank)==size:
            break
        if k%3==0:
            a=np.zeros((g,t))
            i,s,e=blocks[j]; a[i,s:e]=1
            add(a)
        a=np.zeros((g,t))
        for jj in (j,int(rng.integers(len(blocks)))):
            i,s,e=blocks[jj]; a[i,s:e]=1
        add(a)
    while len(bank)<size and len(bank)<2**(g*t)//2:
        add(rng.integers(0,2,size=g*t))
    if len(bank)<size:
        for b in product((0,1),repeat=g*t):
            add(b)
            if len(bank)==size:
                break
    return tuple(bank)


def build_candidate_bank(problem,x,rng,size=32):
    token=context(problem,x)
    return tuple(Candidate(token,problem.evaluate_schedule(x,b))
                 for b in bank_schedules(problem,x,rng,size))

