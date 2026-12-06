"""Rank storage-backed shutdowns from solver-free transactional rule targets."""
import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from numba import njit
from torch import nn

from . import benchmark_native_anticipation_diverse as d
from . import benchmark_native_shutdown_cover as cover
from . import benchmark_native_shutdown_storage_bridge as b
from .benchmark_native_commit_route import room_path
from .benchmark_native_decoder import T,U,V,TF,TK,SL,Q,PQ,C,B,P,PD,BP,PP
from .benchmark_native_storage_thermal_distill import encode

ARMS = ("physical", "student", "student_programmed")

@njit(cache=True)
def estimate(x, f, st, routes, incoming, reachable):
    n, hmax = reachable.shape
    out = np.zeros_like(reachable)
    for k in range(n):
        for h in range(1, hmax):
            for ri in incoming[k]:
                if ri < 0:
                    break
                path = routes[ri]
                j = int(path[0, 0])
                room = max(0., room_path(f, path, h))
                discharge = 0.
                if x[C,j,h] < 1.e-9:
                    discharge += max(0., st[j,BP] - x[B,j,h])
                if x[P,j,h] < 1.e-9:
                    discharge += max(0., st[j,PP] - x[PD,j,h])
                out[k,h] += min(discharge, room, np.max(reachable[j,:h]))
    # Overestimates available charging when routes overlap. Not a certificate.
    return out

def features(c, q, menu, short, programmed):
    x = q[2]
    reach = cover.renewable_cover(x, q[4], c.topology)
    supply = estimate(x, q[4], c.st, *short, reach)
    rows, need, offered = [], [], []
    for k, a, end in menu:
        p = x[T,k,a:end]
        miss = np.maximum(0., p - reach[k,a:end])
        useful = supply[k,a:end][miss > b.EPS]
        startup = c.st[k,TK]*(x[V,k,a:end].sum() -
                  (0 if end == x.shape[2] else x[U,k,end] - x[V,k,end]))
        rows.append([a/24., (end-a)/24., np.log1p(p.sum()),
                     np.log1p(miss.sum()), np.log1p(miss.max()),
                     np.count_nonzero(miss>b.EPS)/24., np.log1p(useful.sum()),
                     np.log1p(c.st[k,TF]), np.arcsinh(startup/1.e4),
                     np.log1p(x[T,k].sum())])
        need.append(float(miss.sum()))
        offered.append(float(useful.sum()))
    ft, _ = encode(np.array(rows).reshape(-1,10), np.array(need), np.array(offered), programmed)
    return ft.astype(np.float32)

def apply(c, q, edit, direct, short):
    k, a, end = edit
    ok, x, f, gain, deficit = b.direct_prefix(q[2], q[4], c.st, c.costs, *direct, k, a, end)
    if not ok:
        return q, 0.
    if deficit > b.EPS:
        x, f, credit, _ = b.bridge4(x, f, c.st, c.costs, *short, True, x[SL] > b.EPS)
        remaining = x[SL].sum()
        if np.max(x[SL]) > b.EPS:
            return q, 0.
        gain += credit - c.costs[3] * (deficit-remaining) * c.costs[0]
    if gain <= b.EPS:
        return q, 0.
    x[SL] = q[2][SL]
    assert np.array_equal(x[Q,:,-1], q[2][Q,:,-1]) and np.array_equal(x[PQ,:,-1], q[2][PQ,:,-1])
    return (q[0]-gain,q[1],x,q[3],f,q[5]), float(gain)

def run(c, q, model, mu, sigma, arm, cap):
    if arm == "physical":
        z, moves, _, _ = b.optimize(c, q, "bridge", cap)
        return z, moves
    direct, short = cover.prepare(c,14), cover.prepare(c,4)
    menu = b.menu(c,q)
    z, moves = q, 0
    if not menu:
        return z, moves
    x = features(c,q,menu,short,arm == "student_programmed")
    with torch.inference_mode():
        scores = model((torch.from_numpy(x)-mu)/sigma).flatten().numpy()
    for i in np.argsort(-scores,kind="stable")[:cap]:
        z, gain = apply(c,z,menu[i],direct,short)
        moves += int(gain > 0.)
    return z, moves

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "development", "checkpoint", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--cap", type=int, default=32)
    opt = parser.parse_args()
    train, dev = (json.loads(p.read_bytes())["test"] for p in (opt.train,opt.development))
    assert not {r["scenario_id"] for r in train} & {r["scenario_id"] for r in dev}
    cache = opt.out/"labels"
    cache.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(2207)
    torch.set_num_threads(1)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net, recipes = d.get_models()
    ck = torch.load(opt.checkpoint,weights_only=True)
    rank = d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()

    def base(row):
        data,c,q = cover.plan(net,recipes,rank,ck,row,"mixed")
        q,*_ = cover.apply(c,q,"cover",128)
        return data,c,q

    X,Y = [],[]
    for i,row in enumerate(train):
        # Skip SGD labels from the held-out development topologies.
        dst = cache/(row["scenario_id"]+".npz")
        if not dst.exists():
            _,c,q = base(row)
            direct, short = cover.prepare(c,14),cover.prepare(c,4)
            menu = b.menu(c,q)
            n = min(len(menu),opt.cap)
            rng = np.random.default_rng(2207+i)
            ids = np.r_[np.arange(n), rng.choice(np.arange(n,len(menu)),min(n,len(menu)-n),replace=False)]
            sub = [menu[int(j)] for j in ids]
            x = features(c,q,sub,short,False)
            y = np.log1p(np.array([apply(c,q,m,direct,short)[1] for m in sub])/1.e3)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,x=x,y=y)
            tmp.replace(dst)
        with np.load(dst) as vals:
            X.append(vals["x"]); Y.append(vals["y"])
        print("train", i+1, len(Y[-1]), int((Y[-1]>0.).sum()), flush=True)
    X,Y = torch.from_numpy(np.concatenate(X)),torch.from_numpy(np.concatenate(Y)).float()
    if not len(Y) or torch.all(Y>0) or torch.all(Y==0):
        raise ValueError("Expected a mix of accepted and rejected rule labels")
    mu, sigma = X.mean(0),X.std(0).clamp(min=.1)
    X = (X-mu)/sigma
    model = nn.Sequential(nn.Linear(X.shape[1],24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004)
    for _ in range(40):
        for i in torch.randperm(len(Y)).split(128):
            optimizer.zero_grad()
            nn.functional.smooth_l1_loss(model(X[i]).flatten(),Y[i]).backward()
            optimizer.step()
    model.eval()
    torch.save(dict(state=model.state_dict(),mu=mu,sigma=sigma),opt.out/"checkpoint.pt")
    rows = []
    for i,row in enumerate(dev):
        dst = opt.out/(row["scenario_id"]+".json")
        if dst.exists():
            rows.append(json.loads(dst.read_bytes()))
            continue
        data,c,q = base(row)
        builder = d.build_uc_model(data)
        rec = dict(row)
        rec["base"] = dict(d.metrics(c,q,0.),audit=d.audit_physical(data,q,model=builder))
        k = i%len(ARMS)
        for arm in ARMS[k:]+ARMS[:k]:
            times = []
            for _ in range(4):
                t = perf_counter()
                z,m = run(c,q,model,mu,sigma,arm,opt.cap)
                times.append(perf_counter()-t)
            assert np.array_equal(z[2][SL],q[2][SL])
            rec[arm] = dict(d.metrics(c,z,float(np.median(times[1:]))),moves=m,
                            audit=d.audit_physical(data,z,model=builder))
        tmp = dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(dst)
        rows.append(rec)
        print("development",i+1,[(a,round(rec[a]["eur"]-rec["base"]["eur"])) for a in ARMS],flush=True)
    report = dict(n=len(rows),cap=opt.cap,train_rows=len(Y),train_positive=int((Y>0.).sum()),
                  max_audit=max(r[a]["audit"] for r in rows for a in ("base",)+ARMS))
    for a,z in (("physical","base"),("student","physical"),("student_programmed","student")):
        report[a+"__"+z] = {}
        for key in ("eur","ens","direct_co2_t","seconds"):
            delta = np.array([r[a][key]-r[z][key] for r in rows])
            report[a+"__"+z][key] = dict(med=float(np.median(delta)),p90=float(np.quantile(delta,.9)),
                                         wins=int((delta< -1.e-6).sum()),losses=int((delta>1.e-6).sum()))
    (opt.out/"summary.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__ == "__main__":
    main()
