"""Lazily read surplus only on selected routes, with the same physical plans."""
from .benchmark_native_clean_donor_certified_fast import *

@njit(cache=True)
def offers_sparse(x,f,st,pa,r,target,mode):
    assert mode==2
    H=x.shape[2];work=f.copy()
    take=np.zeros((len(r),4,H));g=np.zeros(H)
    channels=(m.O,m.WW,m.SW)
    for h in range(H):
        left=x[m.T,target,h]
        if left<=m.EPS:continue
        for a in range(3):
            gain=st[target,m.TF]+(pa[6] if a==0 else pa[4])
            if gain<=m.EPS:continue
            for i,path in enumerate(r):
                src=int(path[0,0])
                v=min(left,x[channels[a],src,h])
                if v<=m.EPS:continue
                v=min(v,max(0.,m.room_path(work,path,h)))
                if v<=m.EPS:continue
                take[i,a,h]=v;g[h]+=gain*v
                m.send_path(work,path,h,v);left-=v
                if left<=m.EPS:break
            if left<=m.EPS:break
    return take,g

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];teacher=m.clean_offers
    for i,it in enumerate(cases):
        dst=opt.out/(it["scenario_id"]+".json")
        if dst.exists():
            row=json.loads(dst.read_bytes())
        else:
            row={};times={arm:[] for arm in ("teacher","fast")}
            count={arm:[] for arm in times};stages={arm:[] for arm in times}
            for repeat in range(4):
                outputs={}
                order=("teacher","fast") if (i+repeat)%2==0 else ("fast","teacher")
                for arm in order:
                    nfast=0
                    t=perf_counter()
                    data,c,p,*_=m.build(net,recipes,rank,ck,dict(file=it["path"],uuid=it["scenario_id"]),[],m.CAP)
                    p=m.finish(c,p);p,_=m.apply_bounded(c,p,[0.,100.,500.,2000.])
                    paths=m.prepare(c,14)
                    p,_=m.run(c,p,"fill",paths,8)
                    start=perf_counter()
                    if arm=="fast":m.clean_offers=offers_sparse
                    try:zz,info=m.mixed(c,p,"surplus",paths,8)
                    finally:m.clean_offers=teacher
                    stages[arm].append(perf_counter()-start)
                    measures=m.a.verify(data,c,zz)
                    times[arm].append(perf_counter()-t)
                    count[arm].append(nfast)
                    row[arm]=dict(measures,**info)
                    outputs[arm]=zz
                base,alt=outputs["teacher"],outputs["fast"]
                same=all(np.allclose(base[k],alt[k],rtol=0.,atol=1.e-6) for k in (2,4,5))
                assert np.array_equal(base[2][m.SL],alt[2][m.SL])
                row["same_plan"]=same
                row["fast_certificates"]=count["fast"][-1]
            for arm,v in times.items():
                row[arm]["seconds"]=median(v[1:])
                row[arm]["stage_seconds"]=median(stages[arm][1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,row["same_plan"],row["fast_certificates"],row["teacher"]["checks"],flush=True)
    ans=dict(n=len(rows),same=sum(r["same_plan"] for r in rows),
             fast=sum(r["fast_certificates"] for r in rows),checks=sum(r["teacher"]["checks"] for r in rows))
    for k in ("eur","ens","direct_co2_t","seconds","stage_seconds"):
        v=np.asarray([r["fast"][k]-r["teacher"][k] for r in rows])
        ans[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                    lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()