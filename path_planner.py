"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""
            











import heapq
import numpy as np

MARGIN = 0.2


def gaps(a, b, disks):
    """Signed distance from one or more segments to every expanded disk."""
    d = np.asarray(b) - a
    q = disks[:, :2] - np.asarray(a)[..., None, :]
    t = np.sum(q * d[..., None, :], axis=-1) / np.maximum(
        np.sum(d*d, axis=-1, keepdims=True), 1e-30)
    diff = q - np.clip(t, 0, 1)[..., None] * d[..., None, :]
    return np.hypot(diff[..., 0], diff[..., 1]) - disks[:, 3] - MARGIN


def lift(xy, start, goal):
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if s[-1] == 0:
        return np.array([start, goal], dtype=float)
    return np.column_stack((xy, start[2] + (goal[2]-start[2]) * s/s[-1]))


def search(nodes, disks):
    """A* on an implicit visibility graph. Node 0 is start, 1 is goal."""
    h = np.linalg.norm(nodes - nodes[1], axis=1)
    cost = np.full(len(nodes), np.inf)
    cost[0] = 0
    parent = np.full(len(nodes), -1)
    closed = np.zeros(len(nodes), bool)
    queue = [(h[0], 0)]
    while queue:
        _, i = heapq.heappop(queue)
        if closed[i]:
            continue
        if i == 1:
            order = []
            while i >= 0:
                order.append(i)
                i = parent[i]
            return nodes[order[::-1]]
        closed[i] = True
        trial = cost[i] + np.linalg.norm(nodes-nodes[i], axis=1)
        ids = np.flatnonzero(~closed & (trial < cost))
        visible = np.all(gaps(nodes[i], nodes[ids], disks) > 1e-10, axis=1)
        for j in ids[visible]:
            cost[j], parent[j] = trial[j], i
            heapq.heappush(queue, (cost[j]+h[j], j))
    raise RuntimeError("No route in the sampled graph")


def plan(env, start, goal, sides=24):
    """Activate only obstacles that block the current shortest graph route."""
    if sides < 4:
        raise ValueError("Use at least four sides")
    for point in (start, goal):
        if env.is_outside(point) or env.is_collide(point, MARGIN):
            raise ValueError("Invalid start or goal")
    disks = env.cylinders
    if np.any(disks[:, 2] < env.env_height):
        raise ValueError("This reduction requires full-height obstacles")
    ends = np.array([start, goal], dtype=float)[:, :2]
    route = ends
    active = np.zeros(len(disks), bool)
    theta = np.arange(sides) * (2*np.pi/sides)
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    while True:
        blocked = np.any(gaps(route[:-1], route[1:], disks) <= 1e-10, axis=0)
        if not blocked.any():
            return lift(route, start, goal)
        active |= blocked
        obs = disks[active]
        radius = (obs[:, 3] + MARGIN + 0.001) / np.cos(np.pi/sides)
        points = (obs[:, None, :2] + radius[:, None, None]*unit).reshape(-1, 2)
        inside = np.all((points >= 0) & (points <= env.space_size[:2]), axis=1)
        points = points[inside]
        clear = np.all(gaps(points, points, obs) > 1e-10, axis=1)
        route = search(np.vstack((ends, points[clear])), obs)
