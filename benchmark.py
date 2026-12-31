"""重跑报告中的实验，结果写入 results/。

path.csv        50 根圆柱、种子 0-99，各路径规划方法
trajectory.csv  同一批地图，各轨迹生成方法
density.csv     圆柱数量从 25 增加到 200
reach.csv       过渡区长度对轨迹的影响
"""
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from baselines import (clearance, global_min_jerk, grid_astar, polygon_graph,
                       shortcut, stop_and_go)
from flight_environment import FlightEnvironment
from main import GOAL, START
from path_planner import (CLEARANCE, SKIN, lower_bound, path_length, plan,
                          shortest_route, tangent_route)
import trajectory_generator
from trajectory_generator import evaluate, generate

OUT = Path(__file__).parent/"results"


def timed(fn, repeat=5):
    """先预热一次，再取 repeat 次的中位数，单位 ms。"""
    result = fn()
    cost = []
    for _ in range(repeat):
        t0 = perf_counter()
        fn()
        cost.append(perf_counter()-t0)
    return result, 1000*np.median(cost)


def maps(n):
    for seed in range(100):
        np.random.seed(seed)
        env = FlightEnvironment(n)
        bad = env.is_collide(START) or env.is_collide(GOAL)
        yield seed, None if bad else env


def full_graph(env):
    """一次放入全部圆柱，用来检验按需加入的结果。"""
    radii = env.cylinders[:, 3] + CLEARANCE + SKIN
    return tangent_route(np.array(START[:2], float), np.array(GOAL[:2], float),
                         env.cylinders[:, :2], radii, np.array(env.space_size[:2]))[3]


def save(name, header, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT/name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def flat(env):
    ends = np.array([START, GOAL], float)[:, :2]
    return shortest_route(env, *ends)


def run_50():
    paths, trajs = [], []
    for seed, env in maps(50):
        if env is None:
            continue
        bound = lower_bound(env, START, GOAL)
        grid, t_grid = timed(lambda: grid_astar(env, START, GOAL))
        cut, t_cut = timed(lambda: shortcut(env, grid))
        poly, t_poly = timed(lambda: polygon_graph(env, START, GOAL))
        ours, t_ours = timed(lambda: plan(env, START, GOAL))
        length, t_full = timed(lambda: full_graph(env))
        assert abs(length-flat(env)[3]) < 1e-9       # 两种做法必须给出同一长度
        for name, p, ms in (("grid", grid, t_grid), ("shortcut", cut, t_grid+t_cut),
                            ("polygon", poly, t_poly), ("tangent", ours, t_ours)):
            paths.append([seed, name, len(p), path_length(p), bound, ms])
        paths.append([seed, "tangent-full", "", "", bound, t_full])

        (times, ctrl, stamp), ms = timed(lambda: generate(env, ours))
        error = np.abs(evaluate(times, ctrl, stamp)-ours).max()
        for name, tr, cost, err in (("stop", stop_and_go(ours), "", ""),
                                    ("global", global_min_jerk(ours), "", ""),
                                    ("ours", (times, ctrl), ms, error)):
            t = np.linspace(0, tr[0][-1], 5001)
            speed, acc = (np.linalg.norm(evaluate(*tr, t, k), axis=1).max() for k in (1, 2))
            arc = path_length(evaluate(*tr, t))
            trajs.append([seed, name, tr[0][-1], arc, clearance(env, *tr), speed, acc, err, cost])
    save("path.csv", "seed method nodes length bound ms", paths)
    save("trajectory.csv", "seed method duration arc clearance vmax amax error ms", trajs)


def run_density():
    rows = []
    for n in (25, 50, 75, 100, 125, 150, 175, 200):
        for seed, env in maps(n):
            if env is None:
                rows.append([n, seed, "blocked"] + [""]*7)
                continue
            try:
                path, ms = timed(lambda: plan(env, START, GOAL), 3)
            except RuntimeError:
                rows.append([n, seed, "failed"] + [""]*7)
                continue
            (times, ctrl, _), traj_ms = timed(lambda: generate(env, path), 3)
            rounds, used = flat(env)[4:]
            rows.append([n, seed, "ok", path_length(path), lower_bound(env, START, GOAL), ms,
                         rounds, used, times[-1], traj_ms])
    save("density.csv", "obstacles seed status length bound ms rounds used duration traj_ms", rows)


def run_reach():
    rows, default = [], trajectory_generator.REACH
    for reach in (0.3, 0.6, 1.2, 2.4):
        trajectory_generator.REACH = reach
        for seed, env in maps(50):
            if env is None:
                continue
            path = plan(env, START, GOAL)
            times, ctrl, _ = generate(env, path)
            t = np.linspace(0, times[-1], 5001)
            jerk = np.linalg.norm(evaluate(times, ctrl, t, 3), axis=1)
            rows.append([reach, seed, times[-1], path_length(evaluate(times, ctrl, t))
                         - path_length(path), clearance(env, times, ctrl), jerk.max(),
                         np.sqrt(np.mean(jerk**2))])
    trajectory_generator.REACH = default
    save("reach.csv", "reach seed duration extra clearance jerk_max jerk_rms", rows)


if __name__ == "__main__":
    run_50()
    run_density()
    run_reach()
    print("已写入", OUT)
