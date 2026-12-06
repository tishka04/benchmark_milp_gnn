"""Compare exact clean-supply prescreen with the frozen chronological correction."""
from .benchmark_native_clean_charge_shift import *
from .benchmark_native_clean_charge_shift import move_charge as raw


@njit(cache=True)
def screened(q0, f0, st, par, routes, near):
    q, f = q0.copy(), f0.copy()
    dt, spill, over = par[0], par[4], par[6]
    n, horizon = q[T].shape
    eps = .05
    saved, moves, mw_removed, mw_added = 0., 0, 0., 0.
    for z in range(n):
        for kind in range(2):
            if kind == 0:
                ch, dis, soc, mode = C, B, Q, BM
                power, energy, cycle, ret = st[z,BP],st[z,BE],st[z,BC],st[z,BR]
                ec = par[7]
            else:
                ch, dis, soc, mode = P, PD, PQ, PM
                power, energy, cycle, ret = st[z,PP],st[z,PE],st[z,PC],st[z,PR]
                ec = par[9]
            if power < eps or min(ret, ec) <= 0.:
                continue
            # Only replace originally booked charging. Do not shift the same MWh twice.
            max_clean = np.zeros(horizon)
            for k in near[z]:
                if k < 0:
                    break
                v = int(routes[k,0,0])
                for h in range(horizon):
                    max_clean[h] = max(max_clean[h],q[WW,v,h],q[SW,v,h],q[O,v,h])
            # All three stocks only decrease during this edit. Never prune on
            # initial line slack, which might increase via counterflow.
            min_material = eps*min(ret**(horizon-1),ret**(1-horizon))

            booked = q[ch,z].copy()
            for old in range(horizon):
                if booked[old] < eps:
                    continue
                for new in range(horizon):
                    if booked[old] < eps:
                        break
                    if old == new or q[dis,z,new] > 1.e-10 or max_clean[new]+1.e-10 < min_material:
                        continue
                    ratio = ret**(new-old)
                    if ratio <= 1.e-12:
                        continue
                    limit = min(booked[old], q[ch,z,old], (power-q[ch,z,new])/ratio)
                    if new < old:
                        for h in range(new,old):
                            limit = min(limit,(energy-q[soc,z,h])/(dt*ec*ratio*ret**(h-new)))
                    else:
                        for h in range(old,new):
                            limit = min(limit,q[soc,z,h]/(dt*ec*ret**(h-old)))
                    if limit < eps:
                        continue
                    for j in near[z]:
                        if j < 0 or limit < eps:
                            break
                        fossil_route = routes[j]
                        donor = int(fossil_route[0,0])
                        available = min(limit,thermal_room(q,st,donor,old),
                                        reverse_room(f,fossil_route,old))
                        if available < eps:
                            continue
                        for k in near[z]:
                            if k < 0 or available < eps:
                                break
                            clean_route = routes[k]
                            source = int(clean_route[0,0])
                            for w in (WW,SW,O):
                                reward = st[donor,TF]+cycle*(1-ratio)+ratio*(over if w==O else spill)
                                if reward <= 0.:
                                    continue
                                a = min(available,q[w,source,new]/ratio,
                                        room_path(f,clean_route,new)/ratio)
                                if a < eps:
                                    continue
                                v = a*ratio
                                q[T,donor,old] -= a
                                q[w,source,new] -= v
                                if w==WW:
                                    q[WI,source,new] += v
                                if w==SW:
                                    q[SO,source,new] += v
                                q[ch,z,old] -= a
                                q[ch,z,new] += v
                                q[mode,z,new] = 1.
                                if new < old:
                                    for h in range(new,old):
                                        q[soc,z,h] += dt*ec*v*ret**(h-new)
                                else:
                                    for h in range(old,new):
                                        q[soc,z,h] -= dt*ec*a*ret**(h-old)
                                send_path(f,fossil_route,old,-a)
                                send_path(f,clean_route,new,v)
                                booked[old] -= a
                                limit -= a
                                available -= a
                                saved += dt*reward*a
                                mw_removed += dt*a
                                mw_added += dt*v
                                moves += 1
                                if available < eps:
                                    break
    return q, f, saved, moves, mw_removed, mw_added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cohort","checkpoint","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.set_num_threads(1)
    net,recipes=b.d.get_models()
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=b.d.rank_model()
    rank.load_state_dict(ck["weights"])
    rank.eval()
    rows=[]
    for i,r in enumerate(json.loads(opt.cohort.read_bytes())["test"]):
        dst=opt.out/(r["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            data,c,q=plan(net,recipes,rank,ck,r,"control")
            rr,ix=PathCache()(c,8)
            inp=(q[2],q[4],c.st,c.costs,rr,ix)
            old=raw(*inp)
            new=screened(*inp)
            assert all(np.array_equal(a,b) for a,b in zip(old,new))
            algos=(raw,screened)
            lat=[[],[]]
            for j in range(32):
                for k in (0,1) if j%2==0 else (1,0):
                    start=perf_counter()
                    algos[k](*inp)
                    lat[k].append(perf_counter()-start)
            row=dict(r,raw_ms=median(lat[0])*1000,screen_ms=median(lat[1])*1000,
                     moves=old[3], matched=True)
            tmp=dst.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(dst)
        rows.append(row)
        print(i+1,round(row["raw_ms"],3),round(row["screen_ms"],3),flush=True)
    gain=[r["raw_ms"]-r["screen_ms"] for r in rows]
    summary=dict(n=len(rows),exact=sum(r["matched"] for r in rows),
                 raw_ms=median(r["raw_ms"] for r in rows),
                 screen_ms=median(r["screen_ms"] for r in rows),
                 paired_gain_ms=median(gain),wins=sum(v>0. for v in gain))
    (opt.out/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)

if __name__=="__main__":
    main()
