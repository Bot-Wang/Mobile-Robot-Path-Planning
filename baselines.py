"""报告中用来对比的方法，main.py 不依赖本文件。"""
import heapq

import numpy as np

from path_planner import CLEARANCE, lift, segment_gap
from trajectory_generator import (A_MAX, V_MAX, evaluate, min_jerk, peaks,
                                  straight, to_bezier)


def _disks(env, extra=0.):
    return env.cylinders[:, :2], env.cylinders[:, 3] + CLEARANCE + extra


def _astar(nodes, start, goal, neighbours, disks):
    togo = np.linalg.norm(nodes-nodes[goal], axis=1)
    cost = np.full(len(nodes), np.inf)
    parent = np.full(len(nodes), -1)
    done = np.zeros(len(nodes), bool)
    cost[start] = 0
    queue = [(togo[start], start)]
    while queue:
        _, i = heapq.heappop(queue)
        if done[i]:
            continue
        if i == goal:
            route = [i]
            while parent[route[-1]] >= 0:
                route.append(parent[route[-1]])
            return nodes[route[::-1]]
        done[i] = True
        ids = neighbours(i)
        trial = cost[i] + np.linalg.norm(nodes[ids]-nodes[i], axis=1)
        use = ~done[ids] & (trial < cost[ids])
        ids, trial = ids[use], trial[use]
        free = (segment_gap(nodes[i], nodes[ids], *disks) > 1e-10).all(1)
        for j, t in zip(ids[free], trial[free]):
            cost[j], parent[j] = t, i
            heapq.heappush(queue, (t+togo[j], j))
    raise RuntimeError("图不连通")


def grid_astar(env, start, goal, step=0.5):
    """八邻域栅格 A*，边的碰撞检测与本文方法相同。"""
    nx, ny = (np.array(env.space_size[:2])/step).astype(int)+1
    nodes = np.indices((nx, ny)).reshape(2, -1).T*step
    s, g = (int(round(p[0]/step))*ny + int(round(p[1]/step)) for p in (start, goal))

    def neighbours(i):
        x, y = divmod(i, ny)
        return np.array([a*ny+b for a in range(max(x-1, 0), min(x+2, nx))
                         for b in range(max(y-1, 0), min(y+2, ny)) if (a, b) != (x, y)])
    return lift(_astar(nodes, s, g, neighbours, _disks(env)), start, goal)


def shortcut(env, path):
    """从当前点直接连到最远的可见点，删掉中间节点。"""
    xy, ids = path[:, :2], [0]
    while ids[-1] < len(xy)-1:
        i = ids[-1]
        free = (segment_gap(xy[i], xy[i+1:], *_disks(env)) > 1e-10).all(1)
        ids.append(i+1+np.flatnonzero(free)[-1])
    return lift(xy[ids], path[0], path[-1])


def polygon_graph(env, start, goal, sides=24):
    """用外切正多边形近似圆的可见图，同样按需加入圆柱（本项目的第一版算法）。"""
    centers, radii = _disks(env)
    ends = np.array([start, goal], float)[:, :2]
    route, active = ends, np.zeros(len(radii), bool)
    theta = np.arange(sides)*2*np.pi/sides
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    while True:
        hit = (segment_gap(route[:-1], route[1:], centers, radii) <= 1e-10).any(0)
        if not hit.any():
            return lift(route, start, goal)
        active |= hit
        disks = centers[active], radii[active]
        rho = (disks[1]+1e-3)/np.cos(np.pi/sides)
        pts = (disks[0][:, None] + rho[:, None, None]*unit).reshape(-1, 2)
        pts = pts[((pts >= 0) & (pts <= env.space_size[:2])).all(1)]
        pts = pts[(segment_gap(pts, pts, *disks) > 1e-10).all(1)]
        nodes = np.vstack((ends, pts))
        everyone = np.arange(len(nodes))
        route = _astar(nodes, 0, 1, lambda i: everyone, disks)


def stop_and_go(path):
    """每个路径点都停一次，沿折线飞行。"""
    ctrl, T = [], []
    for a, b in zip(path, path[1:]):
        d = np.linalg.norm(b-a)
        c, t = straight(a, (b-a)/d, d, 0., 0.)
        ctrl += c
        T += t
    return np.r_[0., np.cumsum(T)], np.array(ctrl)


def global_min_jerk(path, accel=0.7):
    """整条轨迹一次求解的最小 jerk 样条，时长按梯形速度分配后整体缩放。"""
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    total = s[-1]
    v = min(V_MAX, np.sqrt(accel*total))
    ramp = v*v/2/accel
    end = total/v + v/accel
    t = np.where(s < ramp, np.sqrt(2*s/accel),
                 np.where(s > total-ramp, end-np.sqrt(2*np.maximum(total-s, 0)/accel),
                          s/v + v/2/accel))
    T, zero = np.diff(t), np.zeros(3)
    ctrl = to_bezier(path, *min_jerk(path, T, zero, zero), T)
    vel, acc = peaks(ctrl, T)
    T = T*max(vel/V_MAX, np.sqrt(acc/A_MAX))
    return np.r_[0., np.cumsum(T)], ctrl


def clearance(env, times, ctrl, n=5001):
    """轨迹采样点到圆柱表面的最小距离。"""
    p = evaluate(times, ctrl, np.linspace(0, times[-1], n))
    d = np.hypot(p[:, 0, None]-env.cylinders[:, 0], p[:, 1, None]-env.cylinders[:, 1])
    return (d-env.cylinders[:, 3]).min()
