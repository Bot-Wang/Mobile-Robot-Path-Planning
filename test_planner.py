import unittest
from math import asin, sqrt

import numpy as np

from benchmark import full_graph, flat
from flight_environment import FlightEnvironment
from main import GOAL, START
from path_planner import SKIN, lower_bound, path_length, plan, shortest_route
from trajectory_generator import A_MAX, V_MAX, evaluate, generate, is_safe


def make_env(seed=None, n=50, cylinders=None):
    np.random.seed(seed)
    env = FlightEnvironment(n)
    if cylinders is not None:
        env.cylinders = np.array(cylinders, float)
    return env


class PathTests(unittest.TestCase):
    def test_single_cylinder_matches_formula(self):
        # 圆心在连线中点，最短路 = 两段切线 + 一段圆弧
        env = make_env(0, 1, [[10, 10, 5, .3]])
        r, half = .5+SKIN, 5.
        want = 2*sqrt(half**2-r**2) + r*2*asin(r/half)
        got = flat_length(env, (5, 10), (15, 10))
        self.assertAlmostEqual(got, want, places=10)

    def test_lazy_equals_full_graph(self):
        for seed in (3, 8, 28, 75):
            env = make_env(seed)
            self.assertAlmostEqual(flat(env)[3], full_graph(env), places=9)

    def test_path_is_free_and_near_optimal(self):
        for seed, n in ((3, 50), (28, 50), (75, 50), (3, 100)):
            env = make_env(seed, n)
            path = plan(env, START, GOAL)
            np.testing.assert_allclose(path[[0, -1]], [START, GOAL])
            gap = path_length(path)-lower_bound(env, START, GOAL)
            self.assertTrue(-1e-9 < gap < .01)
            for a, b in zip(path, path[1:]):
                for u in np.linspace(0, 1, 200):
                    q = a+u*(b-a)
                    self.assertFalse(env.is_collide(q) or env.is_outside(q))

    def test_wall_blocks_one_side(self):
        # 圆柱贴着下边界，只能从上方绕过
        env = make_env(0, 1, [[10, .4, 5, .3]])
        path = plan(env, (5, .4, 1), (15, .4, 1))
        self.assertGreater(path[1:-1, 1].min(), .9)

    def test_invalid_endpoint(self):
        env = make_env(3)
        for p in ((-1, 0, 0), (*env.cylinders[0, :2], 2)):
            with self.assertRaises(ValueError):
                plan(env, p, GOAL)


class TrajectoryTests(unittest.TestCase):
    def test_requirements(self):
        for seed, n in ((3, 50), (28, 50), (75, 50), (3, 100)):
            env = make_env(seed, n)
            path = plan(env, START, GOAL)
            times, ctrl, stamp = generate(env, path)
            np.testing.assert_allclose(evaluate(times, ctrl, stamp), path, atol=1e-9)
            h = np.diff(times)[:, None, None]
            for k in (1, 2):                          # 速度、加速度在分段处连续
                d = np.diff(ctrl, n=k, axis=1)/h**k
                np.testing.assert_allclose(d[1:, 0], d[:-1, -1], atol=1e-5)
            t = np.linspace(0, times[-1], 2000)
            self.assertLess(np.linalg.norm(evaluate(times, ctrl, t, 1), axis=1).max(), V_MAX+1e-6)
            self.assertLess(np.linalg.norm(evaluate(times, ctrl, t, 2), axis=1).max(), A_MAX+1e-6)
            for q in evaluate(times, ctrl, t):
                self.assertFalse(env.is_collide(q) or env.is_outside(q))

    def test_no_turn(self):
        env = make_env(3)
        times, ctrl, stamp = generate(env, plan(env, START, (1, 2, 5)))
        np.testing.assert_allclose(evaluate(times, ctrl, stamp), [START, (1, 2, 5)], atol=1e-12)

    def test_unsafe_curve_is_rejected(self):
        env = make_env(0, 1, [[10, 10, 5, .3]])
        line = np.linspace((5, 10, 1), (15, 10, 1), 6)
        self.assertFalse(is_safe(line[None], env))
        self.assertTrue(is_safe(line[None]+[0, 1, 0], env))


def flat_length(env, a, b):
    return shortest_route(env, np.array(a, float), np.array(b, float))[3]


if __name__ == "__main__":
    unittest.main()
