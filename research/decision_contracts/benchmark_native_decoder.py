"""Arithmetic feasibility decoder for the native 24h transport-tree benchmark."""
from dataclasses import dataclass
import numpy as np
from numba import njit
from src.thermal import scenario_thermal_limits
from .benchmark_low_transfer import tree

# Units are the native MW, MWh, EUR, and hours.
D,S,W,R,I,L=range(6)
TC,TM,TR,TS,TD,TP,TU,TF,TK,NC,NM,NK,BP,BE,BI,BC,BR,BL,BH,PP,PE,PI,PC,PR,PL,PH,HC,HE,HI,DM,DR=range(31)
T, U, V, N, SO, SW, WI, WW, DS, DX, DB, DA, SL, C, B, Q, BM, H, HS, HQ, P, PD, PQ, PM, O=range(25)
NAMES=("p_thermal","u_thermal","v_thermal_startup","p_nuclear","p_solar","spill_solar","p_wind",
       "spill_wind","dr_shed","dr_recover","dr_rebound","dr_active","unserved","b_charge","b_discharge",
       "b_soc","b_charge_mode","h_release","h_spill","h_level","pumped_charge","pumped_discharge",
       "pumped_level","pumped_charge_mode","overgen_spill")
CHANNELS=("commitment","thermal_power","battery","pumped","nuclear","hydro","demand_response")

@dataclass
class Case:
    dyn: np.ndarray
    st: np.ndarray
    topology: np.ndarray
    block: np.ndarray
    costs: np.ndarray
    dr_cost: np.ndarray
    commitment_prior: np.ndarray
    x: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    edge: np.ndarray
    scale: float

def pack(d):
    root, order, edges = tree(d)
    zz={z:i for i,z in enumerate(d.zones)}
    ii={l:i for i,l in enumerate(d.lines)}
    th=scenario_thermal_limits(d)
    temporal=[d.demand,d.solar_available,d.wind_available,d.hydro_ror_generation,d.hydro_inflow_power,d.dr_limit]
    x=np.array([[[a[z,t] for a in temporal] for t in d.periods] for z in d.zones],dtype=float)
    stat=np.array([[th[z].capacity,th[z].minimum,th[z].ramp,th[z].startup,th[z].shutdown,th[z].initial_power,
                    th[z].initial_on,d.thermal_cost[z],d.thermal_startup_cost[z],d.nuclear_capacity[z],
                    d.nuclear_min_power[z],d.nuclear_cost[z],d.battery_power[z],d.battery_energy[z],
                    d.battery_initial[z],d.battery_cycle_cost[z],d.battery_retention[z],
                    d.battery_final_min[z],d.battery_final_max[z],d.pumped_power[z],d.pumped_energy[z],
                    d.pumped_initial[z],d.pumped_cycle_cost[z],d.pumped_retention[z],d.pumped_final_min[z],
                    d.pumped_final_max[z],d.hydro_res_capacity[z],d.hydro_res_energy[z],d.hydro_initial[z],
                    d.dr_max_events[z],d.dr_ramp_limit[z]] for z in d.zones],dtype=float)
    topo=np.array([[zz[z],zz[edges[z][0]],ii[edges[z][1].name],edges[z][2],edges[z][1].capacity_mw]
                   if z!=root else [zz[z],-1,-1,1,d.import_capacity] for z in reversed(order)],dtype=float)
    blocks=np.array([[[d.dr_block_limit[z,t,k] for k in range(d.dr_num_blocks)] for t in d.periods]
                     for z in d.zones],dtype=float)
    cb=np.array([d.dr_block_cost[k] for k in range(d.dr_num_blocks)],dtype=float)
    par=np.array([d.dt_hours,d.import_cost,d.export_cost,d.voll,d.variable_spill_cost,d.hydro_spill_cost,
                  d.overgen_spill_penalty,d.battery_eta_charge,d.battery_eta_discharge,d.pumped_eta_charge,
                  d.pumped_eta_discharge,d.dr_recovery_limit_factor,d.import_capacity],dtype=float)
    # Zero-network initialization is the previously tested idle-thermal/idle-flex decoder.
    ct=np.full(x.shape[:2],-.40)
    caps=np.zeros(len(d.zones)); depths=np.zeros_like(caps)
    for z in order:
        if z!=root:
            parent,l,_=edges[z]; caps[zz[z]]=l.capacity_mw; depths[zz[z]]=depths[zz[parent]]+1
        else: caps[zz[z]]=d.import_capacity
    nz,nt=x.shape[:2]
    prices=np.array([d.import_cost,d.export_cost,d.voll,d.variable_spill_cost,d.hydro_spill_cost,
                     d.overgen_spill_penalty,d.dr_recovery_limit_factor,d.dt_hours,
                     d.battery_eta_charge,d.battery_eta_discharge,d.pumped_eta_charge,d.pumped_eta_discharge])
    prices[:6]/=1000
    static=stat.copy()
    static[:,[TC,TM,TR,TS,TD,TP,NC,NM,BP,BE,BI,BL,BH,PP,PE,PI,PL,PH,HC,HE,HI,DR]]/=1000.
    static[:,[TF,NK,BC,PC]]/=1000.; static[:,TK]/=10000.; static[:,DM]/=24.
    static=np.column_stack([static,np.log1p(caps)/10.,depths/10.,
                            np.arange(nz)==zz[root], np.tile(prices,(nz,1))])
    clock=np.arange(nt)*2*np.pi/nt
    residual=(x[:,:,D]-x[:,:,S]-x[:,:,W]-x[:,:,R]-stat[:,NM,None])/1000.
    feature=np.concatenate([x/1000.,residual[:,:,None],
                            np.broadcast_to(np.stack([np.sin(clock),np.cos(clock)],-1),(nz,nt,2)),
                            np.broadcast_to(static[:,None,:],(nz,nt,static.shape[-1]))],axis=-1)
    src=[]; dst=[]; ef=[]
    for l in d.lines.values():
        u,v=zz[l.from_zone],zz[l.to_zone]
        src.extend((u,v)); dst.extend((v,u))
        ef.extend(([np.log1p(l.capacity_mw)/10.,float(depths[u]<depths[v])],
                   [np.log1p(l.capacity_mw)/10.,float(depths[v]<depths[u])]))
    scale=max(1.,x[:,:,D].sum()*max(100.,abs(d.export_cost),d.import_cost))
    return Case(x,stat,topo,blocks,par,cb,ct,feature.astype(np.float32),np.array(src,dtype=np.int64),
                np.array(dst,dtype=np.int64),np.array(ef,dtype=np.float32).reshape(-1,2),scale)

@njit
def limits(a, nt, dt, p, e, r, l, h, eta_c, eta_d):
    out=np.empty((nt,2))
    out[-1,0]=a[l] if a[e]>1e-6 and a[l]>1e-6 else 0.
    out[-1,1]=a[h] if a[e]>1e-6 and a[h]>1e-6 else a[e]
    for k in range(nt-2,-1,-1):
        out[k,0]=max(0.,(out[k+1,0]-a[p]*dt*eta_c)/a[r])
        out[k,1]=min(a[e],(out[k+1,1]+a[p]*dt/eta_d)/a[r])
    return out

@njit
def storage(a,p,e,r,eta_c,eta_d,prev,dt,req,lo,hi):
    if a[e]<=1e-6:
        return 0.,0.,0.
    nat=prev*a[r]
    q=nat+dt*(eta_c*max(req,0.)+min(req,0.)/eta_d)
    q=min(a[e],nat+a[p]*dt*eta_c,hi,max(0.,nat-a[p]*dt/eta_d,lo,q))
    return max(0.,q-nat)/(dt*eta_c),max(0.,nat-q)*eta_d/dt,q

@njit
def decode(x,st,topo,blocks,params,dr_cost,prior,y):
    nz,nt=x.shape[:2]
    out=np.zeros((25,nz,nt))
    blocks_out=np.zeros_like(blocks)
    flow=np.zeros((nz-1,nt)); market=np.zeros((3,nt))
    dt, imp, exp, voll, ressp, hysp, ovsp, bec, bed, pec, ped, drm, marketcap=params
    bbound=np.empty((nz,nt,2)); pbound=np.empty_like(bbound)
    dfut=np.zeros((nz,nt))
    for j in range(nz):
        bbound[j]=limits(st[j],nt,dt,BP,BE,BR,BL,BH,bec,bed)
        pbound[j]=limits(st[j],nt,dt,PP,PE,PR,PL,PH,pec,ped)
        for k in range(nt-2,-1,-1):
            dfut[j,k]=dfut[j,k+1]+x[j,k+1,L]*drm
    events=np.zeros(nz)
    obj=0.; ue=0.
    for k in range(nt):
        other=np.zeros(nz)
        for i in range(nz):
            j,parent,line=int(topo[i,0]),int(topo[i,1]),int(topo[i,2])
            sign,cap=topo[i,3:]
            a=st[j]; w=x[j,k]; v=y[j,k]
            prevp=a[TP] if k==0 else out[T,j,k-1]
            prevu=a[TU] if k==0 else out[U,j,k-1]
            pt,ut=0.,0.
            if a[TC]>1e-6 and (prior[j,k]+v[0]>0 or (prevu>0 and prevp>a[TD]+1e-8)):
                lt=max(a[TM],prevp-a[TR]) if prevu>0 else a[TM]
                ht=min(a[TC],prevp+a[TR]) if prevu>0 else a[TS]
                pt=min(ht,max(lt,a[TC]*(.70+v[1]))); ut=1.
            out[T,j,k],out[U,j,k],out[V,j,k]=pt,ut,max(0.,ut-prevu)
            b0=a[BI] if k==0 else out[Q,j,k-1]
            cb,db,bs=storage(a,BP,BE,BR,bec,bed,b0,dt,v[2]*a[BP],bbound[j,k,0],bbound[j,k,1])
            out[C,j,k],out[B,j,k],out[Q,j,k],out[BM,j,k]=cb,db,bs,int(cb>0.)
            p0=a[PI] if k==0 else out[PQ,j,k-1]
            cp,dp,ps=storage(a,PP,PE,PR,pec,ped,p0,dt,v[3]*a[PP],pbound[j,k,0],pbound[j,k,1])
            out[P,j,k],out[PD,j,k],out[PQ,j,k],out[PM,j,k]=cp,dp,ps,int(cp>0.)
            # Keep each DR deferral below its ramp so it can turn off next period.
            backlog=0. if k==0 else out[DB,j,k-1]/dt
            drcap=min(w[L],a[DR],max(0.,dfut[j,k]-backlog),blocks[j,k].sum())
            shed=0.; rec=0.; dr_eur=0.
            if v[6]>0. and drcap>=.1 and events[j]<a[DM]:
                shed=max(.1,min(v[6]*w[L],drcap)); events[j]+=1
                remain=shed
                for b in range(len(dr_cost)):
                    q=min(remain,blocks[j,k,b]); blocks_out[j,k,b]=q
                    remain-=q; dr_eur+=q*dr_cost[b]
            else:
                rec=min(backlog,w[L]*drm,max(0.,backlog-dfut[j,k],-v[6]*w[L]*drm))
            out[DS,j,k],out[DX,j,k],out[DB,j,k],out[DA,j,k]=shed,rec,max(0.,dt*(backlog+shed-rec)),int(shed>0.)
            base=pt+w[R]+db-cb+dp-cp+shed-rec-w[D]+other[j]
            sol,wind=w[S],w[W]
            stock=(a[HI] if k==0 else out[HQ,j,k-1])+dt*w[I]
            rel=min(a[HC],stock/dt,max(0.,cap-base-sol-wind)+v[5]*a[HC])
            rel=max(0.,rel); hspill=max(0.,(stock-dt*rel-a[HE])/dt) if a[HE]>1e-6 else 0.
            out[H,j,k],out[HS,j,k],out[HQ,j,k]=rel,hspill,max(0.,stock-dt*(rel+hspill)) if a[HE]>1e-6 else 0.
            nl,nh=a[NM],a[NC]
            if k>0:
                nl=max(nl,out[N,j,k-1]-.5*a[NC]); nh=min(nh,out[N,j,k-1]+.5*a[NC])
            pn=min(nh,max(nl,min(a[NC],max(a[NM],cap-base-sol-wind-rel))+v[4]*a[NC]))
            out[N,j,k]=pn
            actual=base+rel+pn+sol+wind
            sent=max(-cap,min(cap,actual)); outside=actual-sent
            if line>=0:
                flow[line,k]=sign*sent
                other[parent]+=sent
            else:
                market[0,k]=max(0.,-sent); market[1,k]=max(0.,sent)
                market[2,k]=int(sent<0. and marketcap>1.e-6)
                obj+=market[0,k]*imp+market[1,k]*exp
            spill=min(max(0.,outside),sol+wind)
            frac=spill/max(1e-12,sol+wind)
            out[SO,j,k],out[SW,j,k],out[WI,j,k],out[WW,j,k]=sol*(1.-frac),sol*frac,wind*(1.-frac),wind*frac
            sl=max(0.,-outside); ov=max(0.,outside-sol-wind)
            out[SL,j,k],out[O,j,k]=sl,ov
            ue+=sl*dt
            obj+=a[TF]*pt+a[TK]*out[V,j,k]+a[NK]*pn+ressp*spill+hysp*hspill+ovsp*ov
            obj+=a[BC]*(cb+db)+a[PC]*(cp+dp)+dr_eur+voll*sl
    return obj,ue,out,blocks_out,flow,market

def dispatch(c,y):
    return decode(c.dyn,c.st,c.topology,c.block,c.costs,c.dr_cost,c.commitment_prior,np.asarray(y,dtype=np.float64))

def as_plan(q):
    _,_,x,blocks,flow,market=q
    return {**dict(zip(NAMES,x)),**dict(zip(("net_import","net_export","import_mode"),market)),
            "dr_shed_block":blocks,"flow":flow}




