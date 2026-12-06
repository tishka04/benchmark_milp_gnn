"""Property checks for exact interval pruning against the unpruned selector."""
import unittest
import numpy as np
from .benchmark_native_anchor_carbon_swap import root_trial
from .benchmark_native_anchor_exact_pruning import scan
from .benchmark_native_decoder import NAMES,DR,T,U,TR,TS,TD,TM,TP,TU,TC,TF,TK


class ExactPruning(unittest.TestCase):
    def test_seeded_intervals(self):
        rng=np.random.default_rng(871644)
        evaluated=0
        for i in range(500):
            nt=24
            x=np.zeros((len(NAMES),1,nt));m=np.zeros((3,nt))
            st=np.zeros((1,DR+1));par=np.zeros(13)
            st[0,[TC,TM,TR,TS,TD,TF,TK]]=[40.,rng.uniform(1,9),rng.uniform(1,12),11.,11.,50.,rng.uniform(0,2000)]
            par[[0,1,2,12]]=[1.,100.,-100.,50.]
            x[U,0]=rng.choice((0.,1.),p=(.8,.2),size=nt)
            x[T,0]=x[U,0]*10.
            st[0,TU]=float(i%2);st[0,TP]=10.*(i%2)
            net=rng.uniform(-50.,50.,nt)
            m[0]=np.maximum(-net,0.);m[1]=np.maximum(net,0.);m[2]=net<0.
            args=(x,m,st,par,0,rng.uniform(0,160))
            b=root_trial(*args,False)
            for programmed in (False,True):
                a=scan(*args,programmed)
                for u,v in zip(a[:4],b,strict=True):
                    np.testing.assert_allclose(u,v,rtol=0.0,atol=1.e-8)
            evaluated+=b[3]>0
        self.assertGreater(evaluated,200)


if __name__=="__main__":
    unittest.main()