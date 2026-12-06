"""Unit checks for the fixed-mask ReLU projection on arbitrary small trajectories."""
import itertools
from random import Random
import numpy as np
from .benchmark_native_decoder import TM,TR,TS,TD,TP,TU
from .native_minimum_thermal_trajectory import minimum_ramp_trajectory

def valid(a,mask,lo,hi,s):
    prev=s[TP]
    on=s[TU]>.5
    for p,u,mn,mx in zip(a,mask,lo,hi):
        if p<mn or p>mx:return False
        if u:
            if p<s[TM]:return False
            if on and abs(p-prev)>s[TR]:return False
            if not on and p>s[TS]:return False
        elif p or (on and prev>s[TD]):
            return False
        prev,on=p,u
    return True

def main():
    r=Random(871663)
    n=600;checked=0
    for i in range(n):
        H=4
        s=np.zeros(31)
        s[TM]=1;s[TR]=r.randint(1,3)
        s[TS]=r.randint(1,5);s[TD]=r.randint(1,5)
        s[TP]=r.randint(0,5);s[TU]=s[TP]>0
        old=np.array([r.randint(0,5) for j in range(H)],float)
        spare=np.array([r.randint(0,5) for j in range(H)],float)
        on=np.array([old[j]>0 and r.random()<.67 for j in range(H)],float)
        lo=np.maximum(0.,old-spare).astype(int)
        hi=old.astype(int)
        space=itertools.product(*(range(a,b+1) if u else (0,) for a,b,u in zip(lo,hi,on)))
        brute=[seq for seq in space if valid(seq,on,lo,hi,s)]
        model=[]
        for fixed in (False,True):
            ok,a=minimum_ramp_trajectory(old,old>0,spare,on,s,fixed)
            assert ok==bool(brute),(i,old,spare,on,s,brute,a)
            if ok:
                assert a.sum()==min(sum(seq) for seq in brute)
                if model:assert np.array_equal(a,model[0])
                model.append(a)
        checked+=bool(brute)
    print(f"{n} masks checked against enumeration; {checked} feasible, 0 mismatches.")

if __name__=="__main__":
    main()
