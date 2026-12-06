import numpy as np

from .coupled_mixed_factorial import fit, measurements, move, replay
from .coupled_pilot import scenarios
from .coupled_residual_pilot import grid


def test_signed_inventory_edits_keep_terminal_energy_and_bounds():
    s=np.array([3.,3.,5.,4.,3.])
    cap=6.; up=np.full(4,3.); down=np.full(4,3.)
    for sign in (-1,1):
        p=move(s,0,3,sign,cap,up,down)
        assert p[0]==s[0] and p[-1]==s[-1]
        assert np.max(p)<=cap and np.min(p)>=0.
        assert np.all(np.diff(p)<=up+1.e-10) and np.all(-np.diff(p)<=down+1.e-10)
    np.testing.assert_array_equal(s,np.array([3.,3.,5.,4.,3.]))


def test_factorial_replay_and_strict_additive_information_control():
    g=grid()
    xs=scenarios(3,24,2,np.random.SeedSequence(830917),"unit-test")
    rows=[measurements(g,x) for x in xs]
    for row in rows:
        for i in [0,len(row[3])-1]:
            for j in range(3):
                replay(g,row,(i,j))
    # Perturb only the training labels of the combined action.
    fit_a=fit(rows,233)
    yy=[r[5].copy() for r in rows]
    for a in yy:
        a[:,2,0]+=5000.
    altered=[(*r[:5],a) for r,a in zip(rows,yy,strict=True)]
    fit_b=fit(altered,233)
    xx=rows[0][2]
    base=fit_a(xx,"joint")
    np.testing.assert_allclose(fit_a(xx,"additive"),fit_b(xx,"additive"),atol=1.e-10)
    np.testing.assert_allclose(fit_b(xx,"joint")[:,2,0]-base[:,2,0],5000.,atol=.1)
    np.testing.assert_allclose(fit_b(xx,"joint")[:,:2],base[:,:2],atol=1.e-10)


def test_planted_complementarity_cannot_be_seen_in_either_isolated_edit():
    from .coupled_grid import Grid, Plant, Profile, slices, widths
    from .coupled_mixed_factorial import schedule, vector
    from .coupled_network_merit import reserve_controls

    g=Grid(1,(Plant(0,10.,10.,10.,20.,0.,0.),
              Plant(0,5.,5.,5.,30.,20.,70.)),(),dr_price=25.,reserve_fraction=0.)
    x=Profile("planted",np.array([[9.,9.,13.,9.,6.,6.]]),np.zeros((1,6)),np.array([8.]))
    bits=np.array([[1,1,1,1,1,1],[0,0,1,0,0,0]])
    a=np.full(widths(g,x)[1],.5)
    a[slices(g,x.T)[1]]=1.
    q=reserve_controls(g,x,bits,a)
    off=bits.copy()
    off[1]=0
    debt=np.array([[0.,0.,0.,3.,3.,0.,0.]])
    plans=[schedule(g,x,q,b,s,h) for b,s,h in
           ((off,q.soc,q.debt),(bits,q.soc,debt),(off,q.soc,debt))]
    y=np.array([vector(g,x,v)-vector(g,x,q) for v in plans])
    np.testing.assert_allclose(y[:,0],[780.,45.,-45.])
    np.testing.assert_allclose(y[2,1:],0.)
