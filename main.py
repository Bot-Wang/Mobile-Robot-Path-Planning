"""Run the two course visualizations using the same deterministic scene."""
import matplotlib.pyplot as plt
import numpy as np
from flight_environment import FlightEnvironment
from path_planner import plan
from trajectory_generator import generate, evaluate


def plot_history(times, path, t, pos):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 6), layout="constrained")
    for j, ax in enumerate(axes):
        ax.plot(t, pos[:, j], lw=2, color="#116b77", label="Trajectory")
        ax.scatter(times, path[:, j], color="#c94d29", edgecolors="white",
                   s=40, zorder=3, label="Waypoints")
        ax.set(ylabel="xyz"[j]+" (m)", xlim=(-.3, times[-1]+.3))
        ax.set_xticks(np.arange(0, times[-1]+.01, 2))
        ax.grid(alpha=.23)
        ax.spines[['right', 'top']].set_visible(False)
    axes[0].legend(loc="upper left", ncol=2)
    axes[-1].set_xlabel("Time (s)")
    return fig


def main():
    np.random.seed(3)
    env = FlightEnvironment(50)
    path = plan(env, (1, 2, 0), (18, 18, 3))
    times, ctrl, _ = generate(env, path)
    t = np.unique(np.r_[times, np.linspace(0, times[-1], 2001)])
    pos = evaluate(times, ctrl, t)
    print(f"Length: {np.linalg.norm(np.diff(path, axis=0), axis=1).sum():.5f} m")
    print("Waypoints [time, x, y, z]:\n", np.column_stack((times, path)))
    env.plot_cylinders(path, pos)
    plot_history(times, path, t, pos)
    plt.show()


if __name__ == "__main__":
    main()
