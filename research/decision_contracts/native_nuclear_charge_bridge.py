"""Shift otherwise unavailable nuclear output through storage to displace later fossil output."""
import argparse,json,logging
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit
import torch
from . import benchmark_native_anticipation_diverse as d
from .benchmark_native_ramp_bundle import slack
from .benchmark_native_residual_long_surplus import prepare
from .benchmark_native_commit_route import room_path,send_path
from .benchmark_native_decoder import SL,WW,SW,WI,SO,C,B,Q,BM,P,PD,PQ,PM,BP,BE,BC,BR,PP,PE,PC,PR,T,U,TM,TF,N,NK
from .benchmark_native_export_nuclear import nuclear_headroom


@njit(cache=True)
def thermal_room(q,st,k,t):
    _,down=slack(q,st,k,t)
    room=min(down,q[T,k,t]-q[U,k,t]*st[k,TM])
    if t+1<q.shape[2]:
        up,_=slack(q,st,k,t+1)
        room=min(room,up)
    return max(0.,room)


@njit(cache=True)
def bridge4(q0,f0,st,par,rr,ix,allow,nuclear,target=None):
    q,f=q0.copy(),f0.copy()
    dt,spill=par[0],par[4]
    gain=0.;moves=0;nuclear_mwh=0.
    for late in range(1,q.shape[2]):
        for k in range(len(st)):
            if thermal_room(q,st,k,late)<.05 or (target is not None and not target[k,late]):continue
            for di in ix[k]:
                if di<0 or thermal_room(q,st,k,late)<.05:break
                dest=rr[di]; z=int(dest[0,0])
                if room_path(f,dest,late)<.05:continue
                for kind in range(2):
                    if kind==0:
                        ch,dis,soc,mode,pi,ei,ci,ri=C,B,Q,BM,BP,BE,BC,BR
                        ec,ed=par[7],par[8]
                    else:
                        ch,dis,soc,mode,pi,ei,ci,ri=P,PD,PQ,PM,PP,PE,PC,PR
                        ec,ed=par[9],par[10]
                    if st[z,pi]<.05 or st[z,ei]<.05:continue
                    if q[ch,z,late]>1.e-9 or (not allow and q[mode,z,late]>.5):continue
                    power,energy,cycle,ret=st[z,pi],st[z,ei],st[z,ci],st[z,ri]
                    for early in range(late-1,-1,-1):
                        end=min(power-q[dis,z,late],thermal_room(q,st,k,late),room_path(f,dest,late))
                        if end<.05:break
                        if q[dis,z,early]>1.e-9 or (not allow and q[mode,z,early]<.5):continue
                        ratio=ec*ed*ret**(late-early)
                        if ratio<=0.:continue
                        cap=min(power-q[ch,z,early],end/ratio)
                        for h in range(early,late):
                            cap=min(cap,(energy-q[soc,z,h])/(dt*ec*ret**(h-early)))
                        if cap<.05:continue
                        for ci0 in ix[z]:
                            if ci0<0 or cap<.05:break
                            sr=rr[ci0];j=int(sr[0,0])
                            for si in (WW,SW,N):
                                if si==N and not nuclear:continue
                                free=nuclear_headroom(q,st,j,early) if si==N else q[si,j,early]
                                x=min(cap,free,room_path(f,sr,early))
                                unit=ratio*st[k,TF]+(-st[j,NK] if si==N else spill)-cycle*(1+ratio)
                                if x<.05 or unit<=0.:continue
                                if si==N:
                                    q[N,j,early]+=x
                                    nuclear_mwh+=dt*x
                                else:q[si,j,early]-=x
                                if si==WW:q[WI,j,early]+=x
                                if si==SW:q[SO,j,early]+=x
                                q[ch,z,early]+=x;q[dis,z,late]+=x*ratio
                                q[mode,z,early]=1.;q[mode,z,late]=0.
                                for h in range(early,late):
                                    q[soc,z,h]+=dt*ec*x*ret**(h-early)
                                q[T,k,late]-=ratio*x
                                send_path(f,sr,early,x);send_path(f,dest,late,x*ratio)
                                gain+=dt*x*unit
                                cap-=x;moves+=1
                                if cap<.05:break
    return q,f,gain,moves,nuclear_mwh



