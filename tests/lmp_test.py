"""Run with the optional scientific Python environment."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from lmp_plot import neighbours


class NeighbourTest(unittest.TestCase):
    def test_sign_and_distance(self):
        points = np.rec.fromrecords([(0., 0., 1., 0.), (.1, 0., -1., 0.),
                                     (.2, 0., 0., 1.)],
                                    names="x_1,x_2,ess_1_1,ess_1_2")
        pairs = list(neighbours(points, .15))
        np.testing.assert_allclose(np.concatenate([d for d, _ in pairs]), [.1, .1])
        np.testing.assert_allclose(np.concatenate([a for _, a in pairs]), [0, np.pi/2])
        with self.assertRaises(ValueError):
            list(neighbours(points, -1))


if __name__ == "__main__":
    unittest.main()
