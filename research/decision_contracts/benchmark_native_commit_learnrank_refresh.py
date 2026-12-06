"""Tests whether refreshing learned thermal priorities helps shared resource contention."""
import numpy as np
import torch
from .benchmark_native_commit_learnrank_fast import OUT,main,ranker,cached_features
from .benchmark_native_commit_prune import candidate_list,attempt
from .benchmark_native_decoder import SL,U

BUDGET=64
BATCH=8

def evaluate(c,base,route,inc,refresh,model,center,scale):
    q,f=base[2],base[4]
    remaining=candidate_list(c,q,True)
    accepted=0
    seen=0
    stale=0
    saving=0.
    rank_needed=True
    since=0
    while remaining and seen<BUDGET:
        if rank_needed:
            # Filter stale overlapping edits consistently, then score the same
            # immutable candidate space under the most recent accepted plan.
            live=[]
            for e in remaining:
                k,a,b=e
                if np.all(q[U,k,a:b]>.5):
                    live.append(e)
            stale+=len(remaining)-len(live)
            if not live:
                break
            feat=cached_features(c.st,q,f,route,inc,np.asarray(live,dtype=np.int64))
            with torch.no_grad():
                score=model((torch.from_numpy(feat)-center)/scale).squeeze(1).numpy()
            remaining=[live[i] for i in np.argsort(-score,kind="stable")]
            since=0
            rank_needed=False
        k,a,b=remaining.pop(0)
        if not np.all(q[U,k,a:b]>.5):
            stale+=1
            continue
        seen+=1
        since+=1
        trial,flow=q.copy(),f.copy()
        ok,d=attempt(trial,flow,k,a,b,c.st,c.costs,route,inc)
        if ok:
            q,f=trial,flow
            saving-=d
            accepted+=1
        if refresh and since>=BATCH:
            rank_needed=True
    assert np.array_equal(q[SL],base[2][SL])
    return (base[0]-saving,base[1],q,base[3],f,base[5]),dict(eligible=seen,accepted=accepted,stale=stale)

if __name__=="__main__":
    cfg=torch.load(OUT/"ranker.pt",weights_only=True)
    model=ranker()
    model.load_state_dict(cfg["state"])
    model.eval()
    main(additional={
        m:(lambda c,b,r,i,flag=flag:evaluate(c,b,r,i,flag,model,cfg["center"],cfg["scale"]))
        for m,flag in (("fixed64",False),("adaptive64",True))
    })

