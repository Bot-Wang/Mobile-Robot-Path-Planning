import unittest
import numpy as np
from flight_environment import FlightEnvironment
from path_planner import gaps, plan
from trajectory_generator import generate, evaluate, certified


class PlannerTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(3)
        self.env = FlightEnvironment(50)
        self.start, self.goal = (1, 2, 0), (18, 18, 3)

    def test_crossing_tangent_and_zero_length(self):
        d = np.array([[0., 0., 5., .3]])
        a = np.array([[-1., 0.], [-1., .5], [1., 0.]])
        np.testing.assert_allclose(gaps(a, abs(a), d).ravel(), [-.5, 0., .5])

    def test_reject_invalid(self):
        for p in [(-1, 0, 0), (*self.env.cylinders[0, :2], 2)]:
            with self.assertRaises(ValueError):
                plan(self.env, p, self.goal)

    def test_vertical(self):
        path = plan(self.env, self.start, (1, 2, 5))
        t, c, _ = generate(self.env, path)
        np.testing.assert_allclose(evaluate(t, c, t), path)

    def test_unsafe_curve(self):
        d = np.array([[1., 1., 5., .3]])
        c = np.array([[0, 0], [0, 1], [1, 1], [1, 1], [2, 1], [2, 0]], float)
        self.assertFalse(certified(c, d))

    def test_continuity(self):
        for seed in (3, 11, 28, 75):
            np.random.seed(seed)
            e = FlightEnvironment(50)
            p = plan(e, self.start, self.goal)
            t, c, scales = generate(e, p)
            if seed == 75:
                self.assertLess(scales.min(), 1)
            np.testing.assert_allclose(evaluate(t, c, t), p, atol=1e-12)
            for k in (1, 2):
                deriv = np.diff(c, n=k, axis=1)/np.diff(t)[:, None, None]**k
                np.testing.assert_allclose(deriv[1:, 0], deriv[:-1, -1], atol=1e-10)
            for a, b in zip(p, p[1:]):
                self.assertTrue(np.all(gaps(a[:2], b[:2], e.cylinders) > 0))
            for q in evaluate(t, c, np.linspace(0, t[-1], 501)):
                self.assertFalse(e.is_outside(q) or e.is_collide(q))


if __name__ == '__main__':
    unittest.main()
