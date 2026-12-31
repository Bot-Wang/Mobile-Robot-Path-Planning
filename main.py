"""运行 python3 main.py 显示两幅结果图。

可选参数：--seed 随机种子，--obstacles 圆柱数量。
"""
import argparse
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import path_length, plan
from trajectory_generator import evaluate, generate

START, GOAL = (1, 2, 0), (18, 18, 3)


def plot_history(t, pos, stamp, path):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.5, 6.2), layout="constrained")
    for k, (ax, color) in enumerate(zip(axes, ("#D1495B", "#2A7F62", "#33658A"))):
        ax.plot(t, pos[:, k], lw=2, color=color, label="Trajectory")
        ax.scatter(stamp, path[:, k], s=34, fc="white", ec="#222222", lw=1.2,
                   zorder=3, label="Waypoints")
        ax.set(ylabel=f"{'xyz'[k]} (m)", xlim=(-.02*t[-1], 1.02*t[-1]))
        ax.margins(y=.12)
        ax.grid(color="#E3E7EA", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", ncol=2, frameon=False)
    axes[-1].set_xlabel("t (s)")
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--obstacles", type=int, default=50)
    args = parser.parse_args()

    np.random.seed(args.seed)
    env = FlightEnvironment(args.obstacles)
    try:
        t0 = perf_counter()
        path = plan(env, START, GOAL)
        t1 = perf_counter()
        times, ctrl, stamp = generate(env, path)
        t2 = perf_counter()
    except (ValueError, RuntimeError) as err:
        raise SystemExit(f"种子 {args.seed} 的地图无法规划：{err}")

    print(f"路径长度 {path_length(path):.4f} m，规划耗时 {1000*(t1-t0):.2f} ms")
    print(f"飞行时间 {times[-1]:.2f} s，轨迹生成耗时 {1000*(t2-t1):.2f} ms")
    print("路径点 [t, x, y, z]:")
    print(np.column_stack((stamp, path)).round(3))

    t = np.linspace(0, times[-1], 1500)
    pos = evaluate(times, ctrl, t)
    env.plot_cylinders(path, pos)
    plot_history(t, pos, stamp, path)
    plt.show()


if __name__ == "__main__":
    main()
