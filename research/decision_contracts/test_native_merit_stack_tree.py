"""Exhaustively check finite tree merit routing without any optimization solver."""
from itertools import product
from random import Random
from types import SimpleNamespace
import numpy as np
from .benchmark_native_merit_stack_tree import clear_hour

def main():
    rng=Random(871665);n=250;feasible=0
    for _ in range(n):
        edges=[]
        for i in range(2):
            parent=rng.randint(i+1,2)
            cap=rng.randint(0,4)
            edges.append([i,parent,i,1.,cap])
        edges.append([2,-1,-1,1.,0.])
        c=SimpleNamespace(topology=np.array(edges,float))
        old=np.asarray([rng.randint(-5,3) for _ in range(3)],float)
        lo=np.asarray([[rng.randint(-1,0) for _ in range(2)] for _ in range(3)],float)
        hi=lo+np.asarray([[rng.randint(0,3) for _ in range(2)] for _ in range(3)],float)
        prices=np.asarray([[rng.randint(-3,6) for _ in range(2)] for _ in range(3)],float)
        choices=product(*(range(int(l),int(h)+1) for l,h in zip(lo.ravel(),hi.ravel())))
        optimum=np.inf
        for seq in choices:
            vals=np.asarray(seq).reshape(lo.shape)
            z=old+vals.sum(1)
            valid=True
            for k,p,_,_,cap in edges:
                if abs(z[k])>cap+1.e-7:
                    valid=False
                    break
                if p>=0:z[p]+=z[k]
            if valid:optimum=min(optimum,float(np.sum(prices*vals)))
        found=clear_hour(c,old,lo,hi,prices)
        assert bool(found is not None)==bool(np.isfinite(optimum)),(edges,old,lo,hi,prices,found,optimum)
        if found is not None:
            feasible+=1
            assert np.sum(prices*found)==optimum
    print(f"{n} integer tree meristacks checked, {feasible} feasible, no mismatch.",flush=True)

if __name__=="__main__":
    main()
