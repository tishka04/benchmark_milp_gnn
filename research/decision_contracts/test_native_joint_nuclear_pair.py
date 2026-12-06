"""Check the greatest feasible two-trajectory shift against enumeration."""
import itertools
import unittest

import numpy as np

from .benchmark_native_joint_nuclear_pair import cap_envelope


class ExactPairEnvelope(unittest.TestCase):
    def test_seeded_integer_envelopes(self):
        rng=np.random.default_rng(871645)
        domain=np.array(list(itertools.product(range(6),repeat=4)),dtype=np.int64)
        dif=np.diff(domain,axis=1)
        for i in range(500):
            upper=rng.integers(0,5,4)
            lower=-rng.integers(0,5,4)
            cap=rng.integers(0,6,4)
            keep=np.all(domain<=cap,axis=1)&np.all(dif<=upper[1:],axis=1)&np.all(dif>=lower[1:],axis=1)
            ref=np.max(domain[keep],axis=0)
            for programmed in (False,True):
                plan=cap_envelope(cap.astype(float),lower,upper,programmed)
                np.testing.assert_array_equal(plan,ref)


if __name__=="__main__":
    unittest.main()