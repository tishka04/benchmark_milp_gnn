import unittest

import numpy as np

from .contracts import conjunction, search
from .energy import canonical, dispatch
from .threshold import Network, Obligation, project_row, realize


class ContractTests(unittest.TestCase):
    def test_strict_local_barrier_and_joint_credit(self):
        i = canonical()
        d = dispatch(i,(0,0))
        single, _ = search(i,d,individual_only=True)
        self.assertEqual(single,[])
        joint, n = search(i,d,max_evaluations=1)
        self.assertEqual(n,1)
        self.assertEqual(joint[0].obligations,{0:1,1:1})
        self.assertEqual(joint[0].gain,4)

    def test_cause_identity(self):
        self.assertEqual(conjunction({"h":1},{"h":1}),{"h":1})
        self.assertIsNone(conjunction({"h":1},{"h":0}))

    def test_common_cause_realization(self):
        n = Network(np.array([[0.,-.2]]), np.array([[2.,-1.],[2.,-1.]]))
        x = np.array([1.])
        self.assertEqual(n.trace(x),((0,),(0,0)))
        new, _ = realize(n,[Obligation(x,(1,),(1,1))])
        np.testing.assert_allclose(new.first,[[.15,-.05]])
        np.testing.assert_array_equal(new.second,n.second)
        self.assertEqual(new.trace(x),((1,),(1,1)))

    def test_conflicting_shared_parameters(self):
        self.assertIsNone(project_row(np.array([0.,0.]),[[1.],[1.]],[0,1],.1))

