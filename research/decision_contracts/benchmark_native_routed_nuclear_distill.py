"""Distill useful nuclear–fossil pairs from deterministic, solver-free traces."""
import argparse, hashlib, json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
import torch
from torch import nn

from . import benchmark_native_routed_nuclear_commitment_dp as m

CAP = 8

@njit(cache=True)
def features(x, f, st, path, k, j):
    a = np.zeros(13)
    margin = st[k,m.TF] - st[j,m.NK]
    a[0] = margin
    a[1] = len(path) - 1
    a[2] = st[k,m.TR]
    a[3] = st[k,m.TK]
    a[4] = st[k,m.TM]
    streak = 0.
    for h in range(x.shape[2]):
        if x[m.U,k,h] < .5:
            streak = 0.
            continue
        p = x[m.T,k,h]
        room = max(0., min(st[j,m.NC] - x[m.N,j,h], m.room_path(f,path,h)))
        a[5] += min(p,room)
        a[6] += min(max(0., p-st[k,m.TM]),room)
        a[7] += room
        a[8] += 1.
        if p > 1e-7 and room >= p - 1e-7:
            a[9] += 1.
            a[10] += p
            streak += 1.
            a[11] = max(a[11],streak)
            if p <= min(st[k,m.TS],st[k,m.TD])+1e-7:
                a[12] += p
        else:
            streak = 0.
    return a

@njit(cache=True)
def feature_rows(x, f, st, rr, pairs):
    z = np.zeros((len(pairs),13))
    for q in range(len(pairs)):
        k,ri=pairs[q]
        z[q] = features(x,f,st,rr[ri],k,int(rr[ri,0,0]))
    return z

def menu(c,p,paths):
    rr,ix=paths
    candidates=sorted(m.priorities(p[2],p[4],c.st,rr,ix))
    pairs=np.asarray([(k,ri) for _,k,ri in candidates],dtype=np.int64).reshape(-1,2)
    return candidates,feature_rows(p[2],p[4],c.st,rr,pairs)

def one(c,x,f,rr,k,ri):
    path=rr[ri]; j=int(path[0,0])
    cap,mask=m.unit_swap(x,f,c.st,path,k,j,c.costs[0],True)
    start=(mask>.5)&~np.r_[c.st[k,m.TU]>.5,mask[:-1]>.5]
    amount=cap.sum()*c.costs[0]
    gain=amount*(c.st[k,m.TF]-c.st[j,m.NK])+c.st[k,m.TK]*(x[m.V,k].sum()-start.sum())
    return gain, amount,cap,mask,start,j,path

def decode(c,p,paths,candidates,indices):
    x=p[2].copy(); f=p[4].copy()
    total=0.; accepted=0
    for i in indices:
        _,k,ri=candidates[i]
        gain,amount,cap,mask,start,j,path=one(c,x,f,paths[0],k,ri)
        if gain<=m.EPS or amount<=m.EPS:
            continue
        x[m.T,k]-=cap; x[m.N,j]+=cap; x[m.U,k]=mask; x[m.V,k]=start
        for h in np.flatnonzero(cap>0.):m.send_path(f,path,int(h),cap[h])
        total+=gain;accepted+=1
    return (p[0]-total,p[1],x,p[3],f,p[5]),accepted

def model():
    return nn.Sequential(nn.Linear(13,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

def order(z, variant, ck):
    if variant=="physical" or len(z)==0:
        return np.arange(min(CAP,len(z)))
    if variant=="screen":
        # Physical comparator: estimate savings only when an entire online
        # unit can be replaced, using general partial substitution as tiebreak.
        score=z[:,0]*(z[:,10]+.04*z[:,6])
        return np.argsort(-score,kind="stable")[:CAP]
    net, mu, sigma=ck
    with torch.inference_mode():
        pred=net((torch.as_tensor(z,dtype=torch.float32)-mu)/sigma).numpy().ravel()
    return np.argsort(-pred,kind="stable")[:CAP]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("dev","checkpoint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--test",type=Path)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(871668);torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    dev=json.loads(opt.dev.read_bytes())["test"]
    dev_ids={it["scenario_id"] for it in dev}
    def prep(it):
        data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
        p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
        paths=m.prepare(c,14)
        return data,c,p,paths
    f=opt.out/"student.pt"
    meta={"dev":hashlib.sha256(opt.dev.read_bytes()).hexdigest(),
          "code":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "checkpoint":hashlib.sha256(opt.checkpoint.read_bytes()).hexdigest()}
    if not f.exists():
        xs=[];ys=[]
        for i,it in enumerate(dev):
            out=opt.out/("train_"+it["scenario_id"]+".npz")
            if not out.exists():
                _,c,p,paths=prep(it)
                cand,z=menu(c,p,paths)
                y=np.asarray([max(0.,one(c,p[2],p[4],paths[0],k,ri)[0])
                              for _,k,ri in cand])
                tmp=out.with_suffix(".tmp")
                with tmp.open("wb") as stream: np.savez(stream,z=z,y=y)
                tmp.replace(out)
            with np.load(out) as d:
                xs.append(d["z"]);ys.append(d["y"])
            print("dev",i+1,len(xs[-1]),int(np.sum(ys[-1]>m.EPS)),flush=True)
        a=torch.tensor(np.concatenate(xs),dtype=torch.float32)
        y=torch.tensor(np.log1p(np.concatenate(ys)/1000.),dtype=torch.float32)
        mu=a.mean(0);sigma=a.std(0).clamp(min=1e-4); a=(a-mu)/sigma
        student=model();optimizer=torch.optim.AdamW(student.parameters(),lr=.004)
        boost=(y>0).float()*3+1
        for _ in range(150):
            optimizer.zero_grad();pred=student(a).ravel()
            loss=(boost*nn.functional.smooth_l1_loss(pred,y,reduction="none")).mean()
            loss.backward();optimizer.step()
        tmp=f.with_suffix(".tmp")
        torch.save(dict(meta=meta,weights=student.state_dict(),mu=mu,sigma=sigma,n=len(y),positive=int((y>0).sum())),tmp);tmp.replace(f)
    saved=torch.load(f,weights_only=True);assert saved["meta"]==meta
    print("training frozen",saved["n"],saved["positive"],flush=True)
    if not opt.test:
        return
    test=json.loads(opt.test.read_bytes())["test"]
    assert dev_ids.isdisjoint(it["scenario_id"] for it in test)
    protocol=opt.out/"test_protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in test],student=hashlib.sha256(f.read_bytes()).hexdigest()))
    if protocol.exists():assert protocol.read_text()==frozen
    else:protocol.write_text(frozen)
    student=model();student.load_state_dict(saved["weights"]);student.eval()
    trained=(student,saved["mu"],saved["sigma"])
    rows=[]; arms=("physical","screen","learned")
    for i,it in enumerate(test):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms}
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter();data,c,p,paths=prep(it)
                    cand,z=menu(c,p,paths)
                    sel=order(z,arm,trained)
                    zz,num=decode(c,p,paths,cand,sel)
                    assert np.array_equal(zz[2][m.SL],p[2][m.SL])
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    row[arm]=dict(measures,checks=len(sel),accepted=num)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            assert len({row[k]["checks"] for k in arms})==1
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print("test",i+1,[round(row[k]["eur"]-row["physical"]["eur"]) for k in arms],flush=True)
    rep={"n":len(rows)}
    for arm,base in (("learned","physical"),("learned","screen"),("screen","physical")):
        d=rep[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","checks","accepted"):
            v=np.array([r[arm][k]-r[base][k] for r in rows])
            d[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(rep,indent=2))
    print(rep,flush=True)

if __name__=="__main__":
    main()
