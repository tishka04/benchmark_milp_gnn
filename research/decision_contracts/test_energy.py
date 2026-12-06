import unittest

from .energy import Instance, Site, canonical, dispatch, enumerate_exact, solve_milp


class EnergyTests(unittest.TestCase):
    def test_strict_complementarity(self):
        i = canonical()
        self.assertEqual([dispatch(i, b).cost for b in [(0,0), (1,0), (0,1), (1,1)]],
                         [10, 13, 13, 6])
        self.assertEqual(solve_milp(i).bits, (1, 1))

    def test_multiple_sites(self):
        i = Instance(3.2, 7, (Site(1.7, 1.3, 3, 0.7), Site(3, 3, 1, 2)))
        self.assertAlmostEqual(solve_milp(i).cost, enumerate_exact(i).cost)
        self.assertAlmostEqual(sum(solve_milp(i).generation) + solve_milp(i).emergency, i.demand)


if __name__ == "__main__":
    unittest.main()

