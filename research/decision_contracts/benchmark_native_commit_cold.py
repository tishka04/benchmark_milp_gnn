"""Paired cold-process measurements; no offline model or solve in child."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter


def measure(arm, path):
    start = perf_counter()
    from . import benchmark_native_commit_prune as p
    if arm == "mixed128":
        from .benchmark_native_commit_mixed import mixed128 as method
    else:
        from .benchmark_native_commit_route_fast import fast as method

    p.torch.set_num_threads(1)
    cfg = p.torch.load(p.ROOT/"native_service_v1/checkpoint.pt", weights_only=True)
    net = p.nn.Sequential(p.nn.Linear(cfg["nfeatures"],80),p.nn.SiLU(),
                          p.nn.Linear(80,48),p.nn.SiLU(),p.nn.Linear(48,1))
    net.load_state_dict(cfg["state"])
    net.eval()
    recipes = p.torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt", weights_only=True)["fixed"]
    d,c,_,b = p.anchor(net, path)
    route = p.paths(c)
    ids = [p.np.flatnonzero(route[:,1]==i) for i in range(len(c.st))]
    incoming = p.np.full((len(ids),max(map(len,ids))),-1,dtype=p.np.int64)
    for i,k in enumerate(ids):
        order = p.np.argsort(p.np.where(route[k,2]<0,0,p.np.where(route[k,5]<0,1,2)), kind="stable")
        incoming[i,:len(k)] = k[order]
    base = min((p.redispatch(c,b,route,i)[0] for i in recipes),key=lambda q:q[0])
    base = p.variant(c,base,route,incoming,False)[0]
    base = p.variant(c,base,route,incoming,True)[0]
    f,flow,s,_,_ = p.hydro_move(base[2],base[4],c.st,c.costs,route,False)
    base = (base[0]-s,f[p.SL].sum()*c.costs[0],f,base[3],flow,base[5])
    base = p.demand_move(c,base,route,incoming)[0]
    q,st = method(c,base,route,incoming)
    result = dict(p.metrics(c,q,0.), **st, scenario_id=d.scenario_id)
    result.pop("seconds")
    result["child_seconds"] = perf_counter()-start
    print(json.dumps(result),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=("mixed128","route4_fast"))
    parser.add_argument("--path",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--timeout", type=float, default=240.)
    args = parser.parse_args()
    if args.arm:
        measure(args.arm,args.path)
        return
    root = args.out
    rows = json.loads((root/"cohort.json").read_bytes())["test"]
    prior = json.loads((root/"depth_test.json").read_bytes())["rows"]
    assert [r["scenario_id"] for r in rows] == [r["scenario_id"] for r in prior]
    out = root/"cold.progress"
    out.mkdir(exist_ok=True)
    all_rows = []
    for i,(r,ref) in enumerate(zip(rows,prior)):
        arms = ("mixed128","route4_fast")[::(-1 if i%2 else 1)]
        record = {"scenario_id":r["scenario_id"],"order":arms}
        for arm in arms:
            rec = out/f"{r['scenario_id']}_{arm}.json"
            if rec.exists():
                result = json.loads(rec.read_bytes())
            else:
                start = perf_counter()
                child = subprocess.run([sys.executable,"-m",__spec__.name,
                                        "--arm",arm,"--path",r["path"]],
                                        check=True, capture_output=True,text=True,timeout=args.timeout)
                elapsed = perf_counter()-start
                result = json.loads(child.stdout.splitlines()[-1])
                result["process_seconds"] = elapsed
            expected = ref["route4" if arm=="route4_fast" else arm]
            assert result["scenario_id"]==r["scenario_id"]
            for key in ("eur","ens","direct_co2_t","accepted","eligible"):
                assert abs(result[key]-expected[key])<1e-6,(r["scenario_id"],arm,key)
            if not rec.exists():
                tmp=rec.with_suffix(".tmp")
                tmp.write_text(json.dumps(result),encoding="utf-8")
                tmp.replace(rec)
            record[arm] = result
        all_rows.append(record)
        print(i+1,r["scenario_id"],[round(record[a]["process_seconds"],3) for a in arms],flush=True)
    (root/"cold_test.json").write_text(json.dumps(all_rows,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
