"""Preserve a water reservation through subsequent raw thermal redecodes."""
from .benchmark_native_early_water_reserve import *
from . import benchmark_native_thermal_trim as thermal
from . import benchmark_native_early_water_reserve as watermod

@contextmanager
def install_persistent(mode):
    raw=m.a.d.base
    dispatch_old=m.a.d.dispatch
    trim_dispatch=thermal.dispatch
    stats=[0.,0.,0.]
    memo=[None,None]
    if mode!="base":
        def pinned(c,y):
            if c is not memo[0] or memo[1] is None:return dispatch_old(c,y)
            return decode_pinned(c.dyn,c.st,c.topology,c.block,c.costs,c.dr_cost,
                                 c.commitment_prior,np.asarray(y,dtype=np.float64),memo[1])
        def inject(net,r):
            data,c,q,y,tr=raw(net,r)
            paths=m.prepare(c,14)
            root=int(c.topology[-1,0])
            profile,v=reserve(c.st,c.costs,q[2],q[4],*paths,root,q[5],1)
            stats[0]=v
            if v>1.e-7:
                memo[:]=[c,profile]
                z=pinned(c,y)
                active=np.any(profile>=0.,axis=1)
                assert np.allclose(z[2][H,active],profile[active],rtol=0.,atol=1.e-6)
                assert np.allclose(z[2][HQ,active,-1],q[2][HQ,active,-1],rtol=0.,atol=1.e-6)
                stats[1]=int(active.sum())
                q=z
            return data,c,q,y,tr
        m.a.d.base=inject
        if mode=="persist":
            m.a.d.dispatch=pinned
            thermal.dispatch=pinned
    try:yield stats
    finally:
        m.a.d.base=raw
        m.a.d.dispatch=dispatch_old
        thermal.dispatch=trim_dispatch

def go_persistent(net,recipes,rank,ck,r,arm):
    data,c,p,q,acts,info=e.replay(net,recipes,rank,ck,r,[])
    mv=m.a.verify(data,c,q)
    if arm=="base":return dict(mv,moved=0.,reservoirs=0,accepted=0,raw_delta=0.,final_changed=0.)
    with install_persistent(arm) as edits:
        b,cc,p2,z,_,_=e.replay(net,recipes,rank,ck,r,[])
    assert tuple(data.zones)==tuple(b.zones)
    got=m.a.verify(b,cc,z)
    accept=(got["eur"]<mv["eur"]-1.e-6 and got["direct_co2_t"]<=mv["direct_co2_t"]+1.e-6
            and np.all(z[2][m.SL]<=q[2][m.SL]+1.e-7))
    return dict(got if accept else mv,moved=edits[0],reservoirs=edits[1],
                accepted=int(accept),raw_delta=got["eur"]-mv["eur"],raw_ens=got["ens"]-mv["ens"],
                raw_co2=got["direct_co2_t"]-mv["direct_co2_t"],
                final_changed=float(.5*cc.costs[0]*np.abs(z[2][H]-q[2][H]).sum()))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    m.clean_offers=e.d.offers_sparse
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("base","injected","persist")
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in arms}
            r=dict(file=it["path"],uuid=it["scenario_id"])
            for repeat in range(3):
                j=(i+repeat)%len(arms)
                for arm in arms[j:]+arms[:j]:
                    t=perf_counter();row[arm]=go_persistent(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["moved"]) for k in arms[1:]],flush=True)
    ans=dict(n=len(rows))
    for arm,base in (("injected","base"),("persist","base"),("persist","injected")):
        sub=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","moved","reservoirs","accepted","final_changed","raw_delta","gross_exports","gross_imports"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            sub[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()