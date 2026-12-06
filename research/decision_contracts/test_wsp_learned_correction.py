from dataclasses import fields

import numpy as np
import torch

from .coupled_full_distill import case, encode, features
from .coupled_grid import decode, widths
from .coupled_pilot import scenarios
from .wsp_compiled import compile_weights
from .wsp_exact_thermal import programmed_plan, write_thermal
from .wsp_learned_correction import Adapter


def test_zero_adapter_exactly_preserves_wsp_plan():
    g=case(); h=8
    head,th=compile_weights(g,h),write_thermal(g,h)
    xs=scenarios(2,h,6,np.random.SeedSequence(90),"adapter-checks")
    ft=features(xs)
    model=Adapter(ft.shape[-1],*widths(g,xs[0]))
    for x,f in zip(xs,ft,strict=True):
        q=programmed_plan(g,x,head,th)
        b,a,_=encode(g,x,q)
        t=torch.from_numpy(np.r_[f,2*b-1,a].astype(np.float32))
        with torch.no_grad():
            new_b,new_a=model(t)
        y=decode(g,x,(new_b.numpy()>=0).astype(int),new_a.numpy().astype(float))
        for field in fields(q):
            np.testing.assert_allclose(getattr(y,field.name),getattr(q,field.name),atol=2e-5,rtol=0.)

