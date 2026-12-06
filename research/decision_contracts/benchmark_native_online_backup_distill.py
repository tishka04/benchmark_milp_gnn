"""Distill rare, feasible online backup moves in a 16-check third pass."""
import argparse
import json
import logging
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as cover
from . import benchmark_native_shutdown_storage_bridge as fwd
from .benchmark_native_shutdown_bridge_reach import run as bridge
from .benchmark_native_shutdown_dr_distill import trial
from .benchmark_native_decoder import U,SL,Q,PQ,DB
from .collect_native_online_backup_trace import features
from .benchmark_native_shutdown_online_backup import attempt,run as online_run


def mlp():
    return torch.nn.Sequential(torch.nn.Linear(17,24),torch.nn.SiLU(),
                               torch.nn.Linear(24,12),torch.nn.SiLU(),torch.nn.Linear(12,1))


def fit(path,dst):
    if dst.exists():
        return torch.load(dst,weights_only=True)
    bs=[]
    for f in sorted(path.glob("*.npz")):
        with np.load(f) as a:
            bs.append((a["x"],a["eur"]))
    assert len(bs)==24
    x=np.concatenate([b[0] for b in bs])
    y=np.concatenate([b[1] for b in bs])
    mu=x.mean(axis=0)
    sigma=np.maximum(.05,x.std(axis=0))
    torch.manual_seed(871652)
    train=torch.as_tensor((x-mu)/sigma)
    label=torch.from_numpy(np.log1p(y/1000.).astype(np.float32))
    net=mlp()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    positives=torch.from_numpy(np.flatnonzero(y>0.))
    assert len(positives)>=20
    for j in range(400):
        ids=torch.cat((torch.randint(len(y),(104,)),positives[torch.randint(len(positives),(24,))]))
        loss=torch.nn.functional.smooth_l1_loss(net(train[ids]).view(-1),label[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
    state=dict(weights=net.state_dict(),avg=torch.from_numpy(mu),scale=torch.from_numpy(sigma),
               examples=len(y),positive=int(sum(y>0.)),seed=871652)
    tmp=dst.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(dst)
    return state


def policy(c,q,way,net,state):
    if way=="physics":
        return online_run(c,q,True,16)
    rd,rb=cover.prepare(c,14),cover.prepare(c,8)
    agenda=fwd.menu(c,q)
    z=q
    checks=moves=reorders=0
    while agenda and checks<16:
        local=[]
        j=0
        while j<len(agenda) and len(local)<4:
            e=agenda[j]; k,a,b=e
            if np.all(z[2][U,k,a:b]>.5):
                local.append(e)
                j+=1
            else:
                agenda.pop(j)
        if not local:
            break
        chosen=0
        if len(local)>1:
            reach=cover.renewable_cover(z[2],z[4],c.topology)
            F=np.stack([features(c,z,e,rd,reach) for e in local])
            if way=="adaptive":
                p=np.expm1(F[:,5])
                gap=np.expm1(F[:,6])
                fuel=np.expm1(F[:,11])
                startup=np.expm1(F[:,12])*F[:,4]
                spare=np.expm1(F[:,15])
                score=np.maximum(0.,(fuel*np.maximum(0.,p-gap)-startup))*np.minimum(1.,spare/np.maximum(gap,.05))
                score=np.where(gap>.05,score,0.)
            else:
                with torch.inference_mode():
                    v=net((torch.from_numpy(F)-state["avg"])/state["scale"]).view(-1).numpy()
                score=1000.*np.expm1(np.maximum(0.,v))
            arg=int(np.argmax(score))
            if score[arg]>1.15*score[0]+3000.:
                chosen=arg
        x=agenda.pop(chosen)
        assert x==local[chosen]
        z,gain,_=attempt(c,z,x,rd,rb)
        checks+=1
        moves+=int(gain>0.)
        reorders+=int(chosen>0)
    return z,dict(checks=checks,moves=moves,reorders=reorders)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("trace","development","checkpoint","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    (opt.out/"evaluation").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    state=fit(opt.trace/"train",opt.out/"student.pt")
    student=mlp()
    student.load_state_dict(state["weights"])
    student.eval()
    net,recipes=d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    arms=("physics","adaptive","student")
    rows=[]
    for i,r in enumerate(json.loads(opt.development.read_bytes())["test"]):
        dst=opt.out/"evaluation"/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=cover.plan(net,recipes,rank,ck,r,"mixed")
            q,*_=cover.apply(c,q,"cover",128)
            q,_=bridge(c,q,4,64)
            q,_=bridge(c,q,8,64)
            builder=d.build_uc_model(data)
            row=dict(r)
            for name in arms:
                z,stats=policy(c,q,name,student,state)
                assert np.array_equal(z[2][[Q,PQ,DB],:,-1],q[2][[Q,PQ,DB],:,-1])
                assert np.array_equal(z[2][SL],q[2][SL])
                row[name]=dict(d.metrics(c,z,0.),**stats,audit=d.audit_physical(data,z,model=builder))
            times={name:[] for name in arms}
            for j in range(3):
                n=(i+j)%3
                for name in arms[n:]+arms[:n]:
                    t=perf_counter()
                    policy(c,q,name,student,state)
                    times[name].append(perf_counter()-t)
            for name in arms:
                row[name]["seconds"]=median(times[name])
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,[(a,row[a].get("reorders",0),round(row[a]["eur"]-row["physics"]["eur"])) for a in arms],flush=True)
    report=dict(n=len(rows),examples=state["examples"],positive=state["positive"],
                max_audit=max(r[k]["audit"] for r in rows for k in arms))
    for a,b in (("adaptive","physics"),("student","physics"),("student","adaptive")):
        m=report[a+"_vs_"+b]={}
        for k in ("eur","ens","direct_co2_t","seconds","checks","moves"):
            z=np.array([r[a][k]-r[b][k] for r in rows])
            m[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),total=float(z.sum()),
                      lower=int((z< -1.e-6).sum()),higher=int((z>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    main()
