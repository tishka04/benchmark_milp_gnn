"""Compare exact prescreen and original curtailment/rebound cancellation."""
import inspect
import numpy as np
from numba import njit
from . import benchmark_native_dr_cancel as d
from . import benchmark_native_water_dr_interaction as w

def build_screened():
    src = inspect.getsource(d.undo.py_func).split("\n", 1)[1]
    src = src.replace("def undo(", "def undo_screened(")
    src = src.replace("                for ai in ix[z]:", """                backlog=min(q[DB,z,early:late])/dt
                if backlog<eps:continue
                for ai in ix[z]:""")
    src = src.replace("                        if q[wc,j,early]<eps:continue", """                        if min(q[wc,j,early],room_path(f,sr,early),backlog)<eps:continue""")
    src = src.replace("                                        room_path(f,sr,early),reverse_room(f,lr,late))\n                                for h in range(early,late):\n                                    cap=min(cap,q[DB,z,h]/dt)", """                                        room_path(f,sr,early),reverse_room(f,lr,late),backlog)""")
    src = src.replace("                                    cap-=x", """                                    backlog=min(q[DB,z,early:late])/dt
                                    cap-=x""")
    assert "reverse_room(f,lr,late),backlog)" in src and "def undo_screened" in src
    if "cap=min(cap,q[DB,z,h]/dt)" in src:
        raise AssertionError("Prescreen transform failed")
    env=dict(vars(d))
    exec(compile(src,__file__,"exec"),env)
    return njit(env["undo_screened"])

undo_screened=build_screened()
