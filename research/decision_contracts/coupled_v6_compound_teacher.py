"""Train a single-pass policy from physically scored, solver-free corrections."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from .coupled_v6_service_learning import Network, split, fold, case, profiles, pack, feat, score, events
from .coupled_five_percent_frozen import roll_grids, lull
from .coupled_coverage_benchmark import prep, vec, Plan, Profile, forward, widths
from .coupled_domain_condition import mutate
from .coupled_ood_compiled_both import block
from .coupled_reference import solve_reference


def teacher(g, q, bits, raw, base, steps=32):
    """Refine continuous controls in training only; keep improvements per case."""
    best = raw.clone()
    best_em = base[:, 2].clone()
    best_cost = base[:, 0].clone()
    for reserve_price in (1.0, 4.0):
        trial = raw.clamp(0, 1).clone().requires_grad_()
        opt = torch.optim.Adam([trial], lr=.019)
        for k in range(steps + 1):
            v, em, _ = score(g, q, bits, trial, True, details=True)
            cp = (v[:, 0] - base[:, 0]) / 1000.
            rv = v[:, 1] - base[:, 1]
            with torch.no_grad():
                good = ((v[:, 2] < best_em - .02) |
                        ((v[:, 2] <= best_em + 1.e-5) & (v[:, 0] < best_cost - 5.)))
                good &= (cp <= 1.e-6) & (rv <= 1.e-5) & (v[:, 2] <= base[:, 2] + 1.e-5)
                best[good] = trial[good]
                best_em[good] = v[good, 2]
                best_cost[good] = v[good, 0]
            if k == steps:
                break
            loss = (1.9*v[:, 2] + .12*em.amax((1,2)) + .65*cp
                    + 3.*cp.relu() + reserve_price*rv.relu()
                    + .15*v[:, 1] + .25*(trial-raw.clamp(0,1)).square().mean(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                trial.clamp_(0,1)
    return best, base[:,2]-best_em


def local_weather(seed, n, compound):
    rng = np.random.default_rng(seed)
    tt = np.arange(8.)
    for j in range(n):
        d = rng.uniform(46,66,(2,1)) + rng.normal(0,3,(2,8))
        r = rng.uniform(2,10,(2,1)) + rng.uniform(6,23,(2,1))*np.maximum(0.,np.sin(np.pi*(tt+.2)/8.))
        onset = rng.uniform(.7,5.5)
        lag = rng.uniform(-1.6,1.6)
        center = np.array([onset, onset+lag])[:,None]
        pulse = np.exp(-.5*((tt-center)/rng.uniform(.65,2.4,(2,1)))**2)
        d += rng.uniform(9,24,(2,1))*pulse
        r *= rng.uniform(.31,.85,(2,1))
        if compound:
            width = rng.uniform(.8,2.1)
            mask = 1./(1.+np.exp(-(tt-center+.4)*2.5)) / (1.+np.exp((tt-center-width*2.)*2.5))
            k = rng.integers(2)
            d[1-k] += rng.uniform(7,18)*np.clip((tt-center[1-k])/1.7,0.,1.)
            r *= 1.-rng.uniform(.45,.94,(2,1))*mask
        yield Profile(f"local-weather:{j}",d.clip(15),r.clip(0),rng.uniform(1,29,2))


def tune(m, data, seed, epochs, learned, broad=False):
    rng = torch.Generator().manual_seed(seed)
    m.b.requires_grad_(False)
    opt = torch.optim.AdamW([{"params":m.core.parameters(),"lr":.00012},
                             {"params":m.c.parameters(),"lr":.00025}], weight_decay=.001)
    for _ in range(epochs):
        for j in torch.randperm(len(data), generator=rng).tolist():
            g,q,X,bits,raw,base,target,improve,regime = data[j]
            for i in torch.randperm(len(X),generator=rng).split(64):
                _, a = m(X[i])
                ctl = a.clamp(0,1)
                loss = .04*(a-ctl.detach()).square().mean(1)
                if regime == "compound":
                    v = score(g, tuple(t[i] for t in q), bits[i], a, True)
                    cp = (v[:,0]-base[i,0])/1000.
                    rv = v[:,1]-base[i,1]
                    em = v[:,2]-base[i,2]
                    tgt = target[i] if learned else raw[i]
                    wt = 20.+6.*improve[i].clamp(max=8.)
                    loss = loss + 1.4*em + .8*cp + 3.*cp.relu() + 4.*rv.relu() + .2*rv
                    loss = loss + wt*(ctl-tgt.clamp(0,1)).square().mean(1)
                    if broad:
                        loss = loss + 3.*rv.relu() + 1.5*(v[:,3]-base[i,3]).relu()
                else:
                    loss = loss + 55.*(a-raw[i]).square().mean(1)
                    if broad and regime=="severe":
                        v = score(g, tuple(t[i] for t in q), bits[i], a, True)
                        delta = (v-base[i]).relu()
                        loss = loss + 3.*delta[:,1]+2.*delta[:,2]+2.*delta[:,0]/1000.
                opt.zero_grad()
                loss.mean().backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
                opt.step()


def train(root, out, seed, ckid, epochs, ntrain, broad=False):
    ck = torch.load(root/f"v6_floor_guard_{ckid}.pt",weights_only=False)
    g = case()
    nb,nc = widths(g, profiles(seed,1,"normal")[0])
    fixed = Network(len(ck["mu"]),nb,nc)
    frozen = Network(len(ck["mu"]),nb,nc)
    fixed.load_state_dict(split(ck["models"]["floor"],0))
    frozen.load_state_dict(split(ck["models"]["floor"],1))
    data=[]; opp=[]
    physical=np.random.default_rng(seed+932)
    for j in range(10):
        scales = physical.uniform(.85,1.14,(5,4))
        scales[:4,0] = physical.uniform(.77,.98,4)
        scales[:4,1] = physical.uniform(.47,.81,4)
        scales[:4,2] = physical.uniform(.58,.93,4)
        scales[4] = [physical.uniform(.41,.78),physical.uniform(1.40,2.2),1.,1.]
        gg=g if j==0 else mutate(g,scales)
        regime="normal" if j<2 else ("severe" if j<4 else "compound")
        if regime=="normal":
            xs=profiles(seed+j,ntrain,"normal")
        elif broad and j%2==1:
            xs=tuple(local_weather(seed+j,ntrain,regime=="compound"))
        else:
            xs=tuple(events(seed+j,ntrain,"front" if regime=="severe" else "compound"))
        X=feat(gg,xs,ck); q=pack(xs)
        with torch.no_grad():
            b,_=fixed(X); _,raw=frozen(X); bits=b>=0; base=score(gg,q,bits,raw,True)
        if regime=="compound":
            target, improve=teacher(gg,q,bits,raw,base)
            opp.append([float((improve>.02).float().mean()),float(improve.mean())])
            print("teacher",j,opp[-1],flush=True)
        else:
            target=raw; improve=torch.zeros(len(raw))
        data.append((gg,q,X,bits,raw,base,target,improve,regime))
    states={"replay":ck["models"]["replay"],"floor":ck["models"]["floor"]}
    for name in ("direct","corrections"):
        m=Network(len(ck["mu"]),nb,nc)
        m.load_state_dict(frozen.state_dict())
        tune(m,data,seed+20,epochs,name=="corrections",broad)
        states[name]=fold(fixed,m)
        print("trained",name,flush=True)
    artifact=dict(mu=ck["mu"],sd=ck["sd"],models=states,opportunities=opp)
    torch.save(artifact,out.with_suffix(".pt"))
    return artifact


def evaluate(ck,out,seed,n):
    g=case(); new=roll_grids(g)
    results={}
    for regime,gg,xs in [("compound",new[1],tuple(lull(seed+19813,n,True))),
                         ("severe",new[0],tuple(lull(seed+49693,n,False))),
                         ("normal",g,profiles(seed+39731,n,"normal"))]:
        cmds={}
        for name,state in ck["models"].items():
            (u,c),w,mu,sd=prep(gg,dict(mu=ck["mu"],sd=ck["sd"],models={"outcome":state}))
            av=vec(gg).astype(float)
            cmds[name]=lambda x,u=u,c=c,w=w,mu=mu,sd=sd,av=av:Plan(*forward(x.demand,x.renewable,x.start_soc,u,c,w,mu,sd,av,True))
        data=block(gg,xs,cmds,4,seed)
        assert all(np.array_equal(cmds["floor"](x).on,cmds[name](x).on) for name in cmds for x in xs)
        refs=[solve_reference(gg,x,mip_rel_gap=1e-8,time_limit=3.) for x in xs]
        assert all(r.plan is not None and r.lower>0 for r in refs)
        z=np.array([[r.upper,r.lower,r.plan.reserve_shortfall.sum(),r.plan.backup.sum()] for r in refs])
        data["ref"]=z.tolist()
        data["readout"]={}
        anchor=np.asarray([r["values"]["floor"] for r in data["days"]])
        direct=np.asarray([r["values"]["direct"] for r in data["days"]])
        idx=np.random.default_rng(seed+63).integers(0,n,(5000,n))
        for name in cmds:
            a=np.asarray([r["values"][name] for r in data["days"]])
            delta=100.*(a[:,0,None]/z[:,:2]-1.)
            diff=a-anchor
            data["readout"][name]=dict(median=np.median(delta,axis=0).tolist(),
                gap_ci=np.quantile(np.median(delta[idx],axis=1),[.025,.975],axis=0).T.tolist(),
                vs_floor=diff.mean(0).tolist(),
                vs_floor_ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).T.tolist(),
                vs_direct=(a-direct).mean(0).tolist(),
                vs_milp=(a-np.delete(z,1,axis=1)).mean(0).tolist())
        results[regime]=data
        print(regime,json.dumps(data["readout"]),flush=True)
        out.write_text(json.dumps(dict(seed=seed,n=n,opportunities=ck["opportunities"],test=results),indent=2),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ckid",type=int,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--epochs",type=int,default=32)
    p.add_argument("--ntrain",type=int,default=128)
    p.add_argument("--n",type=int,default=96)
    p.add_argument("--eval-only",action="store_true")
    p.add_argument("--broad",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    ck=torch.load(a.out.with_suffix(".pt"),weights_only=False) if a.eval_only else train(a.root,a.out,a.seed,a.ckid,a.epochs,a.ntrain,a.broad)
    evaluate(ck,a.out,a.seed,a.n)

