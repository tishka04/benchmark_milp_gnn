"""Matched pointwise and directed edge-gated graph surplus students."""
from .benchmark_native_surplus_distill import (
    np, torch, nn, p, state, features, prepare, bounded, ref, build_uc_model,
    metrics, T, SL, U, V, HQ, logging, perf_counter, json, argparse, Path,
)

class GraphNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(8,16)
        self.selfs=nn.ModuleList(nn.Linear(16,16) for _ in range(2))
        self.neighbors=nn.ModuleList(nn.Linear(16,16,bias=False) for _ in range(2))
        self.out=nn.Linear(16,2)
    def forward(self,x,s,d,g):
        z=nn.functional.silu(self.inp(x))
        deg=z.new_zeros((len(z),1))
        deg.index_add_(0,d,g)
        for ls,ln in zip(self.selfs,self.neighbors):
            neigh=torch.zeros_like(z)
            neigh.index_add_(0,d,z[s]*g)
            z=z+nn.functional.silu(ls(z)+ln(neigh/deg.clamp_min(1.)))
        return self.out(z)

def makegraph(c,f,h):
    e=c.topology[c.topology[:,2]>=0]
    a,b,l=e[:,:3].astype(np.int64).T
    signed=e[:,3,None]*f[l]
    cap=np.r_[e[:,4,None]-signed,e[:,4,None]+signed]
    g=-np.expm1(-np.maximum(cap,0.)/100.)
    hids=np.arange(h)
    ix=lambda nodes:torch.from_numpy((nodes[:,None]*h+hids).ravel())
    return ix(np.r_[a,b]),ix(np.r_[b,a]),torch.from_numpy(g.reshape(-1,1).astype(np.float32))

def models():
    return dict(mlp=nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU(),nn.Linear(24,2)),
                gnn=GraphNet())

def get_models():
    cfg=torch.load(p.ROOT/"native_service_v1/checkpoint.pt",weights_only=True)
    net=nn.Sequential(nn.Linear(cfg["nfeatures"],80),nn.SiLU(),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,1))
    net.load_state_dict(cfg["state"]);net.eval()
    rr=torch.load(p.ROOT/"native_coordinate_v1/coordinate.pt",weights_only=True)["fixed"]
    return net,rr

def train(pool,net,recipes,out):
    graph=[]
    for i,r in enumerate(pool):
        dest=out/(r["scenario_id"]+".npz")
        if not dest.exists():
            _,c,b=state(net,recipes,r);rr,ix=prepare(c,10);q,f,_,_,_=ref(c,b,rr,ix)
            x,mw,co,head,caps=features(c,b[2],b[4])
            y=np.minimum(np.maximum(0.,b[2][T]-q[T]).ravel(),mw).astype(np.float32)
            ss,dd,g=makegraph(c,b[4],q.shape[2]);tmp=dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,x=x,y=y,mw=mw,s=ss.numpy(),d=dd.numpy(),g=g.numpy())
            tmp.replace(dest)
        with np.load(dest) as z:
            x,y,mw,ss,dd,g=(torch.from_numpy(z[k]) for k in ("x","y","mw","s","d","g"))
        graph.append((x,y,mw>1.e-8,ss,dd,g))
        print("train graph",i+1,len(x),int((y>1.e-8).sum()),flush=True)
    xx=torch.cat([r[0][r[2]] for r in graph]);mu=xx.mean(0);sd=xx.std(0).clamp(min=.1)
    mods=models()
    opts={k:torch.optim.AdamW(v.parameters(),lr=.004) for k,v in mods.items()}
    for ep in range(30):
        for i in torch.randperm(len(graph)):
            x,y,mask,ss,dd,g=graph[int(i)]
            if not mask.any():continue
            x=(x-mu)/sd
            yy=y[mask]
            for k,mod in mods.items():
                z=(mod(x,ss,dd,g) if k=="gnn" else mod(x))[mask]
                pos=yy>1.e-8
                loss=nn.functional.binary_cross_entropy_with_logits(z[:,0],pos.float())
                if pos.any():loss=loss+nn.functional.smooth_l1_loss(z[pos,1],torch.log1p(yy[pos]))
                opts[k].zero_grad();loss.backward();opts[k].step()
    torch.save(dict(mean=mu,std=sd,**{k:v.state_dict() for k,v in mods.items()}),out/"model.pt")

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--cohort",type=Path,default=p.ROOT/"native_ramp_v1/cohort.json")
    a.add_argument("--checkpoint",type=Path)
    opt=a.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(476);torch.set_num_threads(1);logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    net,recipes=get_models()
    dev=json.loads((p.ROOT/"native_ramp_v1/cohort.json").read_bytes())["dev"]
    test=json.loads(opt.cohort.read_bytes())["test"]
    assert not {r["scenario_id"] for r in dev}&{r["scenario_id"] for r in test}
    ck=opt.checkpoint or opt.out/"model.pt"
    if not ck.exists():
        assert opt.checkpoint is None
        train(dev,net,recipes,opt.out)
    ck=torch.load(ck,weights_only=True);mu,sd=ck["mean"],ck["std"]
    mods=models()
    for k,v in mods.items():v.load_state_dict(ck[k]);v.eval()
    arms_order=("fixed","mlp","gnn","mlp_rank","gnn_rank","teacher")
    rows=[]
    for i,r in enumerate(test):
        dest=opt.out/(r["scenario_id"]+".json")
        if dest.exists():rows.append(json.loads(dest.read_bytes()));continue
        d,c,b=state(net,recipes,r);m=build_uc_model(d);arms={}
        for name in arms_order[i%len(arms_order):]+arms_order[:i%len(arms_order)]:
            times=[]
            for _ in range(4):
                ta=perf_counter();rr,ix=prepare(c,10)
                if name=="teacher":q,f,delta,n,budget=ref(c,b,rr,ix)
                else:
                    x,mw,co,_,_=features(c,b[2],b[4]);qty=mw
                    if name=="fixed":score=qty*co
                    else:
                        k=name.split("_")[0];xx=(torch.from_numpy(x)-mu)/sd
                        with torch.no_grad():
                            zz=mods[k](xx,*makegraph(c,b[4],b[2].shape[2])) if k=="gnn" else mods[k](xx)
                        if not name.endswith("_rank"):
                            qty=np.minimum(mw,np.expm1(np.clip(zz[:,1].numpy(),0,14)))
                        score=qty*co*torch.sigmoid(zz[:,0]).numpy()
                    order=np.argsort(-score,kind="stable");order=order[score[order]>1.e-8]
                    q,f=b[2].copy(),b[4].copy()
                    delta,n,budget,_=bounded(q,f,c.st,c.costs,rr,ix,order,1,qty)
                times.append(perf_counter()-ta)
            assert np.array_equal(q[[SL,U,V,HQ]],b[2][[SL,U,V,HQ]])
            pp=(b[0]+delta,b[1],q,b[3],f,b[5])
            arms[name]=dict(metrics(c,pp,float(np.median(times[1:]))),moves=n,attempts=budget,audit=p.audit_physical(d,pp,model=m))
        rec=dict(r,base=metrics(c,b,0),**arms);tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec));tmp.replace(dest);rows.append(rec)
        print("test",i+1,[(k,round(v["eur"]-arms["fixed"]["eur"])) for k,v in arms.items()],flush=True)
    out={"n":len(rows),"parameters":{k:sum(z.numel() for z in v.parameters()) for k,v in mods.items()},
         "max_audit":max(r[k]["audit"] for r in rows for k in arms_order)}
    for u,v in (("gnn","mlp"),("gnn_rank","mlp_rank"),("gnn","fixed"),("gnn_rank","fixed"),
                ("mlp","fixed"),("mlp_rank","fixed"),("teacher","fixed")):
        d=out[u+"_"+v]={}
        for k in ("eur","ens","direct_co2_t","seconds"):
            z=np.array([r[u][k]-r[v][k] for r in rows])
            d[k]=dict(med=float(np.median(z)),p90=float(np.quantile(z,.90)),wins=int(np.sum(z< -1.e-6)))
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=="__main__":main()

