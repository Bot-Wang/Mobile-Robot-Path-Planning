"""Run the paired experiments. No GUI or data files required."""
import csv
from pathlib import Path
import heapq
from time import perf_counter
import numpy as np
from flight_environment import FlightEnvironment
from path_planner import plan, gaps, lift
from trajectory_generator import generate, evaluate

START, GOAL = (1, 2, 0), (18, 18, 3)


def grid(env, step=0.5):
    """Eight-neighbour reference A* with exact segment tests."""
    nx, ny = (np.array(env.space_size[:2])/step).astype(int)+1
    nodes = np.indices((nx, ny)).reshape(2, -1).T*step
    start, goal = [int(p[0]/step)*ny+int(p[1]/step) for p in (START, GOAL)]
    h = np.linalg.norm(nodes-nodes[goal], axis=1)
    cost = np.full(len(nodes), np.inf)
    cost[start] = 0
    queue = [(h[start], start)]
    parent = {}
    done = np.zeros(len(nodes), bool)
    moves = np.array([a*ny+b for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b])
    while queue:
        _, i = heapq.heappop(queue)
        if done[i]:
            continue
        if i == goal:
            route = [i]
            while i != start:
                i = parent[i]
                route.append(i)
            return lift(nodes[route[::-1]], START, GOAL)
        done[i] = True
        ids = i + moves
        ids = ids[(ids >= 0) & (ids < len(nodes))]
        trial = cost[i]+np.linalg.norm(nodes[ids]-nodes[i], axis=1)
        use = ~done[ids] & (trial < cost[ids]) & (trial <= cost[i]+1.42*step)
        ids, trial = ids[use], trial[use]
        clear = np.all(gaps(nodes[i], nodes[ids], env.cylinders) > 1e-10, axis=1)
        for j, val in zip(ids[clear], trial[clear]):
            cost[j], parent[j] = val, i
            heapq.heappush(queue, (val+h[j], j))
    raise RuntimeError("Grid disconnected")


def shortcut(env, path):
    xy = path[:, :2]
    ids = [0]
    while ids[-1] < len(xy)-1:
        i = ids[-1]
        free = np.all(gaps(xy[i], xy[i+1:], env.cylinders) > 1e-10, axis=1)
        ids.append(i+1+np.flatnonzero(free)[-1])
    return lift(xy[ids], START, GOAL)


def length(p):
    return np.linalg.norm(np.diff(p, axis=0), axis=1).sum()


def sample_metrics(env, path):
    t0 = perf_counter()
    times, ctrl, scale = generate(env, path)
    ms = 1000*(perf_counter()-t0)
    t = np.unique(np.r_[times, np.linspace(0, times[-1], 5001)])
    pos = evaluate(times, ctrl, t)
    err = np.linalg.norm(evaluate(times, ctrl, times)-path, axis=1).max()
    x, y, _, r = env.cylinders.T
    gap = (np.hypot(pos[:, 0, None]-x, pos[:, 1, None]-y)-r).min()
    assert err < 1e-8 and gap > .2 and np.all(pos >= -1e-10)
    assert np.all(pos <= np.array(env.space_size)+1e-10)
    peaks = [np.linalg.norm(evaluate(times, ctrl, t, k), axis=1).max() for k in (1, 2)]
    return [ms, times[-1], length(pos), gap, err, *peaks, scale.min()]


def run():
    fields = 'seed method nodes length ms clearance smooth_ms duration arc min_dist error vmax amax scale'
    rows = []
    for seed in range(100):
        np.random.seed(seed)
        env = FlightEnvironment(50)
        if any(env.is_collide(p) for p in (START, GOAL)):
            rows.append([seed, 'invalid'])
            continue
        for name in ('grid', 'simplified', 'P12', 'P24', 'P48'):
            if name == "simplified" and raw is None:
                continue
            costs = []
            try:
                for repeat in range(4):
                    start = perf_counter()
                    if name == 'grid':
                        raw = p = grid(env)
                    elif name == 'simplified':
                        p = shortcut(env, raw)
                    else:
                        p = plan(env, START, GOAL, int(name[1:]))
                    costs.append(1000*(perf_counter()-start))
            except RuntimeError:
                rows.append([seed, name+'-failed'])
                if name == 'grid':
                    raw = None
                continue
            ms = np.median(costs[1:])
            if name == 'grid':
                baseline = ms
            if name == 'simplified':
                ms += baseline
            clearance = gaps(p[:-1, :2], p[1:, :2], env.cylinders).min()+.2
            assert clearance > .2
            row = [seed, name, len(p), length(p), ms, clearance]
            if name == 'P24':
                row += sample_metrics(env, p)
            rows.append(row)
    filename = Path('results.csv')
    suffix = 0
    while filename.exists():
        suffix += 1
        filename = Path(f'results_{suffix}.csv')
    print(f'Benchmark saved to {filename}')
    with filename.open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields.split())
        w.writerows(rows)


if __name__ == '__main__':
    run()
