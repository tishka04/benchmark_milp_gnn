"""Instantaneous reachability audit; no solve or change to trained policies."""
import argparse,json
from pathlib import Path
from statistics import median
import numpy as np
import torch
from torch import nn
from .benchmark_native_coordinate import anchor,paths,apply,features,nb,tb
from .benchmark_native_decoder import T,U,N,O,SW,WW,SL,TC

def checkpoint(p):
    z=torch.load(p,weights_only=True)
    mid=(80,48) if "fixed" not in z else (32,)
    widths=(z["nfeatures"],*mid,12 if "fixed" in z else 1)
    layers=[]
    for i,(l,r) in enumerate(zip(widths,widths[1:])):
        layers.append(nn.Linear(l,r))
        if i<len(widths)-2: layers.append(nn.SiLU())
    m=nn.Sequential(*layers);m.load_state_dict(z["state"]);m.eval()
    return m

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    old=checkpoint(a.checkpoint); model=checkpoint(a.out/"coordinate.pt")
    rows=[]
    for r in json.loads((a.out/"evaluation.json").read_bytes())["rows"]:
        d,c,_,b=anchor(old,Path(r["path"]))
        route=paths(c)
        with torch.no_grad():ids=np.argsort(-model(torch.from_numpy(features(c,b))).numpy())[:2]
        q,_=min([apply(c,b,route,int(k)) for k in ids],key=lambda x:x[0][0])
        arr=q[2];f=q[4];n=len(c.st)
        z=[[ ] for _ in range(n)]
        for j,k,l,sg,cap in c.topology:
            j,k,l=int(j),int(k),int(l)
            if l>=0:
                # stored against current node: allowable transfer from neighbor into node
                z[j].append((k,l,-sg,cap));z[k].append((j,l,sg,cap))
        unserved=0.;noinstant=0.;blocked=0.;greater2=0.;localinactive=0.
        for t in range(arr.shape[2]):
            s=np.zeros(n)
            for i in range(n):
                s[i]=max(0.,tb(arr,c.st,i,t)[1]-arr[T,i,t])+max(0.,nb(arr,c.st,i,t)[1]-arr[N,i,t])+arr[O,i,t]+arr[SW,i,t]+arr[WW,i,t]
            for j in np.flatnonzero(arr[SL,:,t]>.05):
                en=arr[SL,j,t]*d.dt_hours;unserved+=en
                if arr[U,j,t]<.5 and c.st[j,TC]>1:localinactive+=en
                prev={j};stack=[(j,0,1e15)]; closest=1e6
                for i,dist,w in stack:
                    if min(w,s[i])>.05:closest=min(closest,dist)
                    for k,l,sg,cap in z[i]:
                        w2=min(w,cap-sg*f[l,t])
                        if k not in prev and w2>.05:
                            prev.add(k);stack.append((k,dist+1,w2))
                if closest==1e6:noinstant+=en
                elif closest>2:greater2+=en
                if len(prev)==1:blocked+=en
        rows.append(dict(scenario_id=r["scenario_id"],unserved=unserved,no_instant_source=noinstant,
                         no_incoming_margin=blocked,reachable_beyond_two=greater2,local_off_thermal=localinactive))
    total=sum(x["unserved"] for x in rows)
    keys=("no_instant_source","no_incoming_margin","reachable_beyond_two","local_off_thermal")
    s={k:sum(r[k] for r in rows)/max(.01,total) for k in keys}
    (a.out/"reachability.json").write_text(json.dumps(dict(total_unserved_mwh=total,fractions=s,rows=rows),indent=2))
    print(json.dumps(s),flush=True)

if __name__=="__main__":main()

