"""Train the existing local ranker on end-to-end objective improvements, not early scores."""
from .benchmark_native_anticipation_e2e import tail
from .benchmark_native_anticipation_local import local,model
from .benchmark_native_anticipation import (
    base,correct,safe,dispatch,ROOT,get_models,torch,np,nn,argparse,json,logging,Path,
)
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("--out",type=Path,required=True)
    opt=a.parse_args();opt.out.mkdir(parents=True,exist_ok=True)
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    torch.manual_seed(625);torch.set_num_threads(1);net,recipes=get_models()
    rng=np.random.default_rng(625);xx=[];yy=[];early_positive=0;positive=0
    inp=json.loads((ROOT/"native_ramp_v1/cohort.json").read_bytes())["dev"]
    for i,r in enumerate(inp):
        _,c,b,z,tr=base(net,r);ref0=correct(c,b,tr);ref=tail(c,b,z,recipes,tr)
        menu,x,s=local(c,b)
        if not len(menu): continue
        order=np.argsort(-s,kind="stable")
        ix=np.r_[order[:24],rng.choice(order[24:],min(32,max(0,len(order)-24)),replace=False)]
        f=opt.out/(r["scenario_id"]+".npz")
        if f.exists():
            a=np.load(f);yv=a["y"];e=int(a["early"])
            assert np.array_equal(a["x"],x[ix])
        else:
            yv=np.zeros(len(ix));e=0
            for pos,j in enumerate(ix):
                k,h0,h1=menu[j];v=z.copy();v[k,h0:h1,0]=-1.5
                q=dispatch(c,v);q0=correct(c,q,tr)
                if q0[0]>=ref0[0]-1.e-7 or not safe(c,ref0,q0):continue
                e+=1; q1=tail(c,q,v,recipes,tr)
                if safe(c,ref,q1):yv[pos]=max(0.,ref[0]-q1[0])
            np.savez(f,x=x[ix],y=yv,early=e)
        xx.append(x[ix]);yy.append(np.log1p(yv/1000.));early_positive+=e;positive+=int((yv>1.e-6).sum())
        print(i+1,"early",e,"final",int((yv>1.e-6).sum()),flush=True)
    x=torch.tensor(np.concatenate(xx));y=torch.tensor(np.concatenate(yy),dtype=torch.float32)
    mu=x.mean(0);sd=x.std(0).clamp_min(.005);x=(x-mu)/sd
    m=model();o=torch.optim.AdamW(m.parameters(),lr=.002)
    for _ in range(90):
        for j in torch.randperm(len(x)).split(128):
            yhat=m(x[j]).flatten()
            loss=((1.+(y[j]>0).float()*3)*nn.functional.smooth_l1_loss(yhat,y[j],reduction="none")).mean()
            o.zero_grad();loss.backward();o.step()
    data=dict(train_cases=len(xx),proposals=len(x),positive=positive,early_positive=early_positive)
    torch.save(dict(weights=m.state_dict(),mu=mu,sd=sd,training=data),opt.out/"checkpoint.pt")
    print(data,flush=True)
if __name__=="__main__":main()

