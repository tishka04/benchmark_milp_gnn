"""Compile the fixed-commitment redispatch arithmetic with frozen ReLU weights.

Discrete controller, candidate budget, stable order and upstream anchor
are unchanged. This tests an equivalent implementation, not learning.
"""
import ast
import inspect
from time import perf_counter
import numpy as np
from numba import njit
from . import benchmark_native_fixed_substitution as ref
from .benchmark_native_commit_route import room_path
from .benchmark_native_commit_prune import main

@njit(inline="always")
def fixed_min(a,b):
    # Avoid catastrophic cancellation at the two no-bound sentinels.
    if a==1.e12:return b
    if b==1.e12:return a
    return a-max(0.,a-b)

@njit(inline="always")
def fixed_max(a,b):
    return b+max(0.,a-b)

class Lower(ast.NodeTransformer):
    names={"min":"fixed_min","max":"fixed_max","down_room":"fixed_down",
           "room_path":"fixed_room"}
    def visit_Call(self,n):
        self.generic_visit(n)
        if isinstance(n.func,ast.Name) and n.func.id in self.names:
            old=n.func.id
            if old in ("min","max"):
                ans=n.args[0]
                for arg in n.args[1:]:
                    ans=ast.copy_location(ast.Call(ast.Name(self.names[old],ast.Load()),[ans,arg],[]),n)
                return ans
            n.func.id=self.names[old]
        return n

def lower(dispatcher,name,context):
    tree=Lower().visit(ast.parse(inspect.getsource(dispatcher.py_func)))
    fn=tree.body[0]; fn.name=name; fn.decorator_list=[]
    exec(compile(ast.fix_missing_locations(tree),__file__,"exec"),context)
    out=njit(context[name])
    context[name]=out
    return out

_env=dict(vars(ref),fixed_min=fixed_min,fixed_max=fixed_max)
lower(room_path,"fixed_room",_env)
lower(ref.down_room,"fixed_down",_env)
fixed_move=lower(ref.move,"fixed_move",_env)

def setup(c,base,road,incoming):
    plan,_=ref.arm(c,base,road,incoming,2)
    r,ix=ref.extend_compiled(c.topology,road,incoming,4)
    head=np.maximum(0.,plan[2][ref.T]-c.st[:,ref.TM,None]*plan[2][ref.U])
    score=(head*c.st[:,ref.TF,None]).ravel()
    order=np.argsort(-score,kind="stable")
    return plan,r,ix,order[score[order]>1.e-8]

def execute(move,c,plan,r,ix,order,budget=None):
    q,f=plan[2].copy(),plan[4].copy()
    if budget is None: d,ok,targets,energy=move(q,f,c.st,c.costs,r,ix,order,1)
    else: d,ok,targets,energy=move(q,f,c.st,c.costs,r,ix,order,1,budget)
    assert np.array_equal(q[[ref.SL,ref.U,ref.V]],plan[2][[ref.SL,ref.U,ref.V]])
    return (plan[0]+d,plan[1],q,plan[3],f,plan[5]),dict(
        accepted=ok,eligible=len(order),targets=targets,swapped=energy)

def paired(c,base,road,incoming):
    args=setup(c,base,road,incoming)
    control,ds=execute(ref.move,c,*args)
    result,dd=execute(fixed_move,c,*args)
    for i,(a,b) in enumerate(zip(control,result,strict=True)):
        np.testing.assert_allclose(a,b,rtol=0,atol=1.e-5 if i==0 else 1.e-8,err_msg=f"plan component {i}")
    for key in ("accepted","eligible","targets"):assert ds[key]==dd[key],(ds,dd)
    max_power_error=max(float(np.abs(result[i]-control[i]).max(initial=0)) for i in (2,3,4,5))
    # Alternate after one compile, using identical preprocessed states.
    deltas=[]
    for j in range(10):
        times=[]
        for fun in ((ref.move,fixed_move) if j%2==0 else (fixed_move,ref.move)):
            t=perf_counter(); execute(fun,c,*args); times.append(perf_counter()-t)
        deltas.append((times[1]-times[0])*(1 if j%2==0 else -1)*1000)
    return result,dict(dd,max_power_error=max_power_error,eur_abs_diff=abs(result[0]-control[0]),block_delta_ms=float(np.median(deltas)))

if __name__=="__main__":
    main(additional={"programmed":paired})
