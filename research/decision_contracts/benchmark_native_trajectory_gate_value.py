"""Train a small feedback trigger from hybrid-only audited teacher traces."""
import argparse,hashlib,json
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
from time import perf_counter

def read(path):
    ids=json.loads((path/"protocol.json").read_bytes())["ids"]
    assert len(set(ids))==len(ids)
    return [json.loads((path/(u+".json")).read_bytes()) for u in ids]

def metrics(rows,selected,fees=0.):
    mask=set(selected)
    deltas={k:np.array([r["feedback"][k]-r["base"][k] if i in mask else 0.
                        for i,r in enumerate(rows)]) for k in ("eur","ens","direct_co2_t")}
    deltas["added_s"]=np.array([r["feature_s"]+fees+(r["feedback_s"] if i in mask else 0.)
                               for i,r in enumerate(rows)])
    report={k:dict(med=float(np.median(v)),p90=float(np.quantile(v,.9)),total=float(v.sum()),
               lower=int((v< -1.e-6).sum()),higher=int((v>1.e-6).sum())) for k,v in deltas.items()}
    report["trials"]=len(mask);report["wins"]=sum(rows[i]["accepted"] for i in mask)
    report["captured_savings"]=float(-deltas["eur"].sum())
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("dev","test","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    opt=parser.parse_args();opt.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(2310)
    torch.set_num_threads(1)
    dev=read(opt.dev)

    inp=torch.tensor([r["feature"] for r in dev],dtype=torch.float32)
    tar=torch.tensor([r["accepted"] for r in dev],dtype=torch.float32)
    gain=torch.tensor([max(0.,r["base"]["eur"]-r["feedback"]["eur"]) for r in dev],dtype=torch.float32)
    mu=inp.mean(0);sd=inp.std(0).clamp(min=.001)
    x=(inp-mu)/sd
    model=nn.Sequential(nn.Linear(x.shape[1],8),nn.Tanh(),nn.Linear(8,1))
    optim=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=.09)
    scale=torch.log1p(gain/10000.).clamp(max=4.)
    weight=torch.where(tar>0.,2.+.5*scale,torch.ones_like(tar))
    for _ in range(90):
        optim.zero_grad()
        score=model(x).flatten()
        # Learn economic value rather than the binary presence of a gain.
        # Pairwise weights are based only on native audited development results.
        margin=scale[:,None]-scale[None,:]
        pairs=margin>1.e-6
        sdiff=(score[:,None]-score[None,:])[pairs]
        relative=(nn.functional.softplus(-sdiff)*margin[pairs]).sum()/margin[pairs].sum().clamp(min=1.)
        absolute=(nn.functional.smooth_l1_loss(score,scale,reduction="none")*(1.+scale)).mean()
        loss=relative+.35*absolute
        loss.backward()
        optim.step()
    model.eval()
    ck=opt.out/"gate.pt"
    torch.save({"weights": model.state_dict(),"mu":mu,"sd":sd},ck)
    test=read(opt.test)
    assert not {r["scenario_id"] for r in dev}&{r["scenario_id"] for r in test}
    inp_b=torch.tensor([r["feature"] for r in test],dtype=torch.float32)
    with torch.inference_mode():
        val=model((inp_b-mu)/sd).flatten().numpy()
        dev_val=model(x).flatten().numpy()
        # A fixed residual on the student, never adjusted in training:
        # score += 3*(branch storage change/branch load + branch thermal change/branch load).
        # The finite physical prior is a programmed scalar linear block.
        prior=nn.Linear(inp.shape[1],1,bias=False)
        prior.weight.fill_(0.);prior.weight[0,12]=3.;prior.weight[0,14]=3.
        augmented=val+prior(inp_b).flatten().numpy()
        dev_augmented=dev_val+prior(inp).flatten().numpy()
    times=[]
    with torch.inference_mode():
        for q in inp_b:
            t=perf_counter();model(((q-mu)/sd).reshape(1,-1));times.append(perf_counter()-t)
    f64=torch.tensor([r["feature"] for r in test],dtype=torch.float64)
    # Program the deterministic formula as one linear neuron with one-hot weights.
    prog=nn.Linear(f64.shape[1],1,bias=False,dtype=torch.float64)
    with torch.no_grad():
        prog.weight.fill_(0.);prog.weight[0,12]=1.;prog.weight[0,14]=1.
    with torch.inference_mode():
        w=prog(f64).flatten().numpy()
    ref=np.array([r["physical"] for r in test])
    dev_ref=np.array([r["physical"] for r in dev])
    assert np.allclose(w,ref,rtol=0.,atol=1.e-12)
    out={"n_dev":len(dev),"dev_positive":int(tar.sum()),"n_test":len(test),
         "full":metrics(test,range(len(test))),"hash":hashlib.sha256(ck.read_bytes()).hexdigest(),"code_sha":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    order=np.argsort(-ref,kind="stable")
    assert np.array_equal(order,np.argsort(-w,kind="stable"))
    for share in (.25,.5):
        k=max(1,int(len(test)*share))
        p=np.argsort(-val,kind="stable")[:k]
        top=lambda z:np.argsort(-np.array(z),kind="stable")[:k]
        out[str(share)]={"student":metrics(test,p,median(times)),
                         "physical":metrics(test,order[:k]),
                         "student_programmed":metrics(test,top(augmented),median(times)),
                         "programmed":metrics(test,order[:k]),
                         "service_proxy":metrics(test,top([r["feature"][8] for r in test])),
                         "ex_post_oracle":metrics(test,top([r["base"]["eur"]-r["feedback"]["eur"] for r in test])),
                         "random_expected_capture":out["full"]["captured_savings"]*k/len(test),
                         "student_score_ms":1000*median(times)}
        online={}
        for name,dev_scores,test_scores,fee in (
            ("student",dev_val,val,median(times)),
            ("student_programmed",dev_augmented,augmented,median(times)),
            ("physical",dev_ref,ref,0.)):
            threshold=float(np.quantile(dev_scores,1.-share))
            online[name]=dict(metrics(test,np.flatnonzero(test_scores>=threshold),fee),threshold=threshold)
        out[str(share)]["frozen_online_thresholds"]=online
    (opt.out/"summary.json").write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)

if __name__=="__main__":
    main()
