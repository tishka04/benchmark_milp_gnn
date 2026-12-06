"""Fast descriptors and a physics-matched comparator for neural thermal ranking."""
import numpy as np
from numba import njit
import torch

from .benchmark_native_commit_learnrank import OUT, K, ranker, descriptors
from .benchmark_native_commit_prune import main, candidate_list, attempt
from .benchmark_native_decoder import T,V,O,WW,SW,SL,TC,TF,TK,TS,TD

@njit(cache=True)
def cached_features(st,q,f,route,incoming,edits):
    n,nt=q.shape[1:]
    local=q[O]+q[WW]+q[SW]
    remote=np.zeros_like(local)
    for k in range(n):
        for ri in incoming[k]:
            if ri<0:break
            rr=route[ri]
            j=int(rr[0])
            if j==k or rr[5]>=0:continue
            l=int(rr[2])
            for t in range(nt):
                room=max(0.,rr[4]-rr[3]*f[l,t])
                remote[k,t]+=min(room,local[j,t])
    out=np.empty((len(edits),18),dtype=np.float32)
    for i in range(len(edits)):
        k,a,b=edits[i]
        cap=max(st[k,TC],1.)
        width=b-a
        ps=0.;pm=0.;rs=0.;rm=5.;can=0.;gap=0.;ll=0.;rr=0.;loc=0.;starts=0.
        for t in range(a,b):
            p=q[T,k,t]
            lh=local[k,t]; rh=remote[k,t]
            total=lh+rh
            rt=min(total/max(p,1.),5.)
            ps+=p;pm=max(pm,p)
            rs+=rt;rm=min(rt,rm)
            can+=(1. if total>=p-1.e-7 else 0.)
            gap+=max(p-total,0.)
            ll+=lh;rr+=rh
            loc+=(1. if lh>=p-1.e-7 else 0.)
            starts+=q[V,k,t]
        out[i,0]=a/24;out[i,1]=width/24;out[i,2]=b/24
        out[i,3]=ps/1000;out[i,4]=ps/width/cap;out[i,5]=pm/cap
        out[i,6]=st[k,TF]/200;out[i,7]=st[k,TK]/10000
        out[i,8]=st[k,TS]/cap;out[i,9]=st[k,TD]/cap;out[i,10]=starts
        out[i,11]=rm;out[i,12]=rs/width;out[i,13]=can/width
        out[i,14]=gap/1000;out[i,15]=ll/1000;out[i,16]=rr/1000;out[i,17]=loc/width
    return out

def runner(c,base,route,inc,mode,model,center,scale,budget=K):
    q,f=base[2],base[4]
    edits=candidate_list(c,q,True)
    if edits and mode!="fuel32":
        arr=np.asarray(edits,dtype=np.int64)
        if mode=="neural_slow":
            feat=descriptors(c,q,f,route,inc,edits)
        else:
            feat=cached_features(c.st,q,f,route,inc,arr)
        if mode=="physics32":
            # Use the same observable information, but no training.
            # Ranking by coverage, then potential fuel+start savings.
            potential=feat[:,3]*feat[:,6]*200000 + feat[:,10]*feat[:,7]*10000
            order=np.lexsort((-potential,-feat[:,13],feat[:,14]))
        else:
            with torch.no_grad():
                if mode=="neural_checked":
                    np.testing.assert_allclose(feat,descriptors(c,q,f,route,inc,edits),rtol=2e-6,atol=2e-6)
                score=model((torch.from_numpy(feat)-center)/scale).squeeze(1).numpy()
                order=np.argsort(-score,kind="stable")
        edits=[edits[i] for i in order]
    saving=0.
    accepted=0
    for k,a,b in edits[:budget]:
        trial,flow=q.copy(),f.copy()
        ok,d=attempt(trial,flow,k,a,b,c.st,c.costs,route,inc)
        if ok:
            q,f=trial,flow
            saving-=d
            accepted+=1
    assert np.array_equal(q[SL],base[2][SL])
    return (base[0]-saving,base[1],q,base[3],f,base[5]),dict(accepted=accepted,eligible=len(edits))

if __name__=="__main__":
    import sys
    cfg=torch.load(OUT/"ranker.pt",weights_only=True)
    model=ranker()
    model.load_state_dict(cfg["state"])
    model.eval()
    modes=["fuel32","physics32","neural_fast"]
    if "--verify-cache" in sys.argv:
        sys.argv.remove("--verify-cache")
        modes+=["neural_slow","neural_checked"]
    main(additional={m:(lambda c,b,r,i,m=m:runner(c,b,r,i,m,model,cfg["center"],cfg["scale"])) for m in modes})

