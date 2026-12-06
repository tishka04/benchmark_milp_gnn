"""Fixed ReLU weights for the hydro student's feasibility clamp.

The candidate generator, learned scorer, masks, paths and state update do
not change. Both arms execute the same proposals, with no teacher fallback.
"""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch import nn
from . import benchmark_native_hydro_retime_distill as v
from .benchmark_native_weight_programmed import fixed_min,fixed_max,lower,Lower

class _DRLower(Lower):
    names={"min":"fixed_min","max":"fixed_max","interval":"w_interval"}

# Use the common lowering on cap and a separate AST pass for the decoder.
import ast,inspect
from numba import njit
env=dict(vars(v),fixed_min=fixed_min,fixed_max=fixed_max)
# Keep path and thermal room calculations unchanged in the cap.
def frozen(dispatcher,name):
    tree=_DRLower().visit(ast.parse(inspect.getsource(dispatcher.py_func)))
    fn=tree.body[0];fn.name=name;fn.decorator_list=[]
    exec(compile(ast.fix_missing_locations(tree),__file__,"exec"),env)
    env[name]=njit(env[name])
    return env[name]
w_interval=frozen(v.interval,"w_interval")
w_decode=frozen(v.decode,"w_decode")

def run():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",required=True,type=Path)
    a.add_argument("--cohort",required=True,type=Path)
    a.add_argument("--student",required=True,type=Path)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    cfg=torch.load(v.p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    recipes=torch.load(v.p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    model=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
    chk=torch.load(opt.student,weights_only=True);model.load_state_dict(chk["state"]);model.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():rows.append(json.loads(dst.read_bytes()));continue
        d,c,base,rr,ix=v.get_ctl(net,recipes,r);args=(base[2],base[4],c.st,c.costs,rr)
        at,x=v.make_atoms(*args,ix)
        cap=np.expm1(x[:,0].astype(np.float64));margin=np.expm1(x[:,1].astype(np.float64))
        with torch.no_grad():zz=model((torch.from_numpy(x)-chk["mean"])/chk["std"])
        qty=np.minimum(cap,np.expm1(np.maximum(zz[:,1].numpy(),0.)))
        learned=qty*margin*torch.sigmoid(zz[:,0]).numpy()
        arms={};m=v.build_uc_model(d)
        for label,score,request in (("learn",learned,qty),("fixed",cap*margin,np.full(len(x),1.e12))):
            sel=v.select(at,rr,np.argsort(-score,kind="stable"),128,len(c.st),base[2].shape[2])
            sel=sel[np.argsort(at[sel,1],kind="stable")]
            aa=(*args,at[sel],request[sel])
            refs=(v.decode(*aa),w_decode(*aa));ts=[[],[]]
            for j in range(9):
                for h in ((1,0) if (j+i)%2 else (0,1)):
                    t=perf_counter();(v.decode,w_decode)[h](*aa);ts[h].append(perf_counter()-t)
            q,f,g,n=refs[1]
            audit=v.p.audit_physical(d,(base[0]-g,base[1],q,base[3],f,base[5]),model=m)
            err=max(float(np.max(np.abs(x-y),initial=0)) for x,y in zip(refs[0][:2],refs[1][:2]))
            arms[label]=dict(move_delta=n-refs[0][3],max_array_delta=err,audit=audit,
                            eur_delta=g-refs[0][2],median_ms=(1000*np.median(ts,axis=1)).tolist())
        out=dict(r,**arms)
        temp=dst.with_suffix(".tmp");temp.write_text(json.dumps(out));temp.replace(dst)
        rows.append(out)
        print(i+1,[(k,arms[k]["max_array_delta"],arms[k]["move_delta"]) for k in arms],flush=True)
    sm={}
    for k in ("learn","fixed"):
        z=np.array([r[k]["median_ms"] for r in rows]);delta=z[:,1]-z[:,0]
        sm[k]=dict(abs_eur_max=max(abs(r[k]["eur_delta"]) for r in rows),
            abs_array_max=max(r[k]["max_array_delta"] for r in rows),
            nonzero_move_delta=sum(r[k]["move_delta"]!=0 for r in rows),
            max_audit=max(r[k]["audit"] for r in rows),
            median_ms=np.median(z,axis=0).tolist(),paired_med_ms=float(np.median(delta)),
            p90_ms=float(np.quantile(delta,.90)),faster=int(np.sum(delta<0)))
    (opt.out/"summary.json").write_text(json.dumps(sm,indent=2));print(json.dumps(sm),flush=True)

if __name__=="__main__":run()
