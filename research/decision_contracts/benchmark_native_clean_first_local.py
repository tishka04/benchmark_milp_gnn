"""Spend a limited clean-first commitment budget in one connected subtree."""
from .benchmark_native_clean_first_dispatch import *
from . import benchmark_native_clean_first_dispatch as cfd

def group_by_root(c):
    out=np.full(len(c.st),-1,dtype=int)
    for k,j,l,_,_ in c.topology[::-1]:
        k,j,l=int(k),int(j),int(l)
        if j<0:continue
        out[k]=k if out[j]<0 else out[j]
    return out

def local_propose(c,q,y,mode):
    if mode=="full":return propose(c,q,y,"off")
    full,_,_,covered=propose(c,q,y,"off")
    old=q[2][m.T];on=q[2][m.U]>.5
    suppress=on&(full[:,:,0]<y[:,:,0]-1.e-7)
    groups=group_by_root(c)
    z=y.copy()
    rows=[];dt=c.costs[0]
    for k in range(len(c.st)):
        if groups[k]<0:continue
        bound=np.flatnonzero(np.diff(np.r_[False,suppress[k],False]))
        for l,h in zip(bound[::2],bound[1::2]):
            # Ignore slices whose unchanged bordering output cannot step into
            # or out of a stoppage; leaves original decoder/audit untouched.
            if l==0:
                start_on=c.st[k,m.TU]>.5; before=c.st[k,m.TP]
            else:
                start_on=on[k,l-1];before=old[k,l-1]
            if start_on and before>c.st[k,m.TD]+1.e-7:continue
            end_on=h<old.shape[1] and on[k,h]
            if end_on and old[k,h]>c.st[k,m.TS]+1.e-7:continue
            value=float(old[k,l:h].sum()*c.st[k,m.TF]*dt
                        +c.st[k,m.TK]*(int(not start_on)-int(end_on)))
            if value>1.e-7:rows.append((-value,k,int(l),int(h)))
    rows.sort()
    if mode=="subtree":
        potentials={}
        for value,k,l,h in rows:
            potentials[groups[k]]=potentials.get(groups[k],0.)-value
        if not potentials:return z,0,0,covered
        select=max(potentials,key=lambda j:(potentials[j],-j))
        rows=[a for a in rows if groups[a[1]]==select][:8]
    else:
        rows=rows[:8]
    changed=0
    for _,k,l,h in rows:
        z[k,l:h,0]=full[k,l:h,0];changed+=h-l
    return z,changed,0,covered

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint","cohort","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    opt=parser.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    ck=torch.load(opt.checkpoint,weights_only=True)
    rank=m.a.d.rank_model();rank.load_state_dict(ck["weights"]);rank.eval()
    net,recipes=m.a.d.get_models()
    m.clean_offers=e.d.offers_sparse; cfd.propose=local_propose
    cases=json.loads(opt.cohort.read_bytes())["test"]
    conf=opt.out/"protocol.json"
    frozen=json.dumps(dict(ids=[it["scenario_id"] for it in cases],
                           code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    if conf.exists():assert conf.read_text()==frozen
    else:conf.write_text(frozen)
    rows=[];arms=("base","full","subtree","ranked")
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
                    t=perf_counter();row[arm]=go(net,recipes,rank,ck,r,arm)
                    times[arm].append(perf_counter()-t)
            for k,tm in times.items():row[k]["seconds"]=median(tm[1:])
            tmp=dst.with_suffix(".tmp");tmp.write_text(json.dumps(row));tmp.replace(dst)
        rows.append(row)
        print(i+1,[(k,round(row[k]["eur"]-row["base"]["eur"]),row[k]["edited"]) for k in arms[1:]],flush=True)
    ans=dict(n=len(rows))
    for arm,base in (("full","base"),("subtree","base"),("ranked","base"),("subtree","full"),("ranked","subtree")):
        sub=ans[arm+"_vs_"+base]={}
        for k in ("eur","ens","direct_co2_t","seconds","edited","derated","accepted","raw_delta","gross_exports","gross_imports"):
            v=np.asarray([r[arm][k]-r[base][k] for r in rows])
            sub[k]=dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
                      lower=int((v< -1.e-8).sum()),higher=int((v>1.e-8).sum()))
    (opt.out/"summary.json").write_text(json.dumps(ans,indent=2))
    print(ans,flush=True)

if __name__=="__main__":
    main()