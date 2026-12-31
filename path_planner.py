"""圆柱环境中的最短路径规划。

圆柱都顶到天花板，绕行只发生在水平面内，所以先求平面最短路，再把高度
按弧长线性分配。平面最短路由公切线和圆弧组成，在切线图上用 A* 搜索。
"""
import heapq
from math import ceil, cos, hypot, pi, sin

import numpy as np

CLEARANCE = 0.2   # 与 is_collide 的默认安全距离一致
SKIN = 1e-4       # is_collide 把恰好相切也算碰撞，多留 0.1 mm
MAX_TURN = pi/12  # 一个路径点最多承担的转角


def segment_gap(a, b, centers, radii):
    """线段 a-b 到各圆的有符号间距，a、b 可以是一批点。"""
    d = b - a
    q = centers - a[..., None, :]
    dd = np.maximum((d*d).sum(-1), 1e-30)
    u = np.clip((q @ d[..., None])[..., 0] / dd[..., None], 0, 1)
    e = q - u[..., None]*d[..., None, :]
    return np.sqrt((e*e).sum(-1)) - radii


def cuts(k, centers, radii, size):
    """圆 k 的圆周被哪些圆、哪面墙截断，返回截断处的方位角和圆的编号。"""
    d = centers - centers[k]
    hit = np.hypot(d[:, 0], d[:, 1]) < radii + radii[k]
    hit[k] = False
    x, y = centers[k]
    r = radii[k]
    walls = [w*pi/2 for w, out in enumerate(
        (x+r > size[0], y+r > size[1], x-r < 0, y-r < 0)) if out]
    return np.r_[np.arctan2(d[hit, 1], d[hit, 0]), walls], np.flatnonzero(hit)


def tangent_route(start, goal, centers, radii, size):
    """只考虑给定的圆，求起点到终点的最短"切线-圆弧"路线。

    起终点看作半径为 0 的圆。其余每个圆拆成逆时针、顺时针两个节点，带上
    绕行方向后，两个节点之间最多只有一条有向公切线。
    """
    k = len(centers)
    c = np.vstack((start, goal, np.repeat(centers, 2, axis=0)))
    turn = np.r_[0, 0, np.tile([1, -1], k)]
    owner = np.r_[-1, -2, np.repeat(np.arange(k), 2)]
    sr = turn * np.r_[0, 0, np.repeat(radii, 2)]

    # 切线方向角 alpha 满足 |D| sin(alpha - phi) = sr_i - sr_j
    d = c[None] - c[:, None]
    dist = np.hypot(d[..., 0], d[..., 1])
    w = sr[:, None] - sr[None]
    ok = (np.abs(w) < dist) & (owner[:, None] != owner[None])
    ok[1] = ok[:, 0] = False
    i, j = np.nonzero(ok)
    alpha = np.arctan2(d[i, j, 1], d[i, j, 0]) + np.arcsin(w[i, j]/dist[i, j])
    normal = np.column_stack((np.sin(alpha), -np.cos(alpha)))
    p, q = c[i] + sr[i, None]*normal, c[j] + sr[j, None]*normal

    gap = segment_gap(p, q, centers, radii)
    own = np.arange(k)
    gap[(owner[i, None] == own) | (owner[j, None] == own)] = 1   # 与自身只是相切
    free = ((gap > -1e-12).all(1) & (np.minimum(p, q) >= 0).all(1)
            & (np.maximum(p, q) <= size).all(1))
    i, j, p, q, alpha = i[free], j[free], p[free], q[free], alpha[free]
    length = np.hypot(*(q-p).T)
    togo = np.hypot(*(q-goal).T)
    leaving = [np.flatnonzero(i == n) for n in range(len(c))]
    walls = {}

    # A* 的状态是"沿哪条切线到达"，因为同一圆上的到达点各不相同
    cost = np.full(len(i), np.inf)
    parent = np.full(len(i), -1)
    done = np.zeros(len(i), bool)
    first = leaving[0]
    cost[first] = length[first]
    queue = [(cost[e]+togo[e], e) for e in first]
    heapq.heapify(queue)
    while queue:
        _, e = heapq.heappop(queue)
        if done[e]:
            continue
        done[e] = True
        n = j[e]
        if n == 1:
            chain = [e]
            while parent[chain[-1]] >= 0:
                chain.append(parent[chain[-1]])
            chain = np.array(chain[::-1])
            s = turn[j[chain[:-1]]]
            sweep = (s*np.diff(alpha[chain])) % (2*pi)
            begin = alpha[chain[:-1]] - s*pi/2          # 切点方位角
            arcs = list(zip(owner[j[chain[:-1]]], s, begin, sweep))
            return p[chain], q[chain], arcs, cost[e]
        o, s, out = owner[n], turn[n], leaving[n]
        sweep = (s*(alpha[out]-alpha[e])) % (2*pi)
        if o not in walls:
            walls[o] = cuts(o, centers, radii, size)[0]
        if len(walls[o]):
            reach = ((s*(walls[o]-alpha[e]) + pi/2) % (2*pi)).min()
            out, sweep = out[sweep < reach], sweep[sweep < reach]
        trial = cost[e] + radii[o]*sweep + length[out]
        better = trial < cost[out]
        for f, t in zip(out[better], trial[better]):
            cost[f], parent[f] = t, e
            heapq.heappush(queue, (t+togo[f], f))
    raise RuntimeError("起终点之间没有可行通道")


def shortest_route(env, start, goal, skin=SKIN):
    """逐轮加入真正挡路的圆柱，直到路线对全部圆柱都安全。

    中途每一轮都是原问题的松弛（障碍更少），因此第一条对全部圆柱可行的
    路线就是全局最短路线。
    """
    centers, radii = env.cylinders[:, :2], env.cylinders[:, 3] + CLEARANCE + skin
    size = np.array(env.space_size[:2])
    active = np.zeros(len(radii), bool)
    p, q, arcs = start[None], goal[None], []
    total = np.hypot(*(goal-start))
    rounds = 0
    while True:
        ids = np.flatnonzero(active)
        hit = (segment_gap(p, q, centers, radii) < -1e-9).any(0)
        for o, s, begin, sweep in arcs:
            angles, others = cuts(ids[o], centers, radii, size)
            inside = (s*(angles[:len(others)]-begin)) % (2*pi) < sweep
            hit[others[inside]] = True
        hit &= ~active
        if not hit.any():
            arcs = [(ids[o], s, begin, sweep) for o, s, begin, sweep in arcs]
            return p, q, arcs, total, rounds, len(ids)
        active |= hit
        rounds += 1
        p, q, arcs, total = tangent_route(start, goal, centers[active], radii[active], size)


def to_waypoints(env, start, goal, arcs, skin=SKIN):
    """把每段圆弧换成外切折线的顶点，多数圆弧只需要一个点。"""
    centers, radii = env.cylinders[:, :2], env.cylinders[:, 3] + CLEARANCE
    size = np.array(env.space_size[:2])
    pieces = [max(1, ceil(sweep/MAX_TURN)) for *_, sweep in arcs]
    for _ in range(12):
        xy = [start]
        for (o, s, begin, sweep), n in zip(arcs, pieces):
            half = sweep/(2*n)
            rho = (radii[o]+skin)/cos(half)
            for m in range(n):
                a = begin + s*(2*m+1)*half
                xy.append(centers[o] + rho*np.array([cos(a), sin(a)]))
        xy = np.array(xy + [goal])
        if (np.all(segment_gap(xy[:-1], xy[1:], centers, radii) > 0)
                and np.all(xy >= 0) and np.all(xy <= size)):
            return xy
        pieces = [2*n for n in pieces]    # 顶点碰到旁边的圆柱，切细后更贴近圆弧
    raise RuntimeError("外切折线无法避开相邻圆柱")


def lift(xy, start, goal):
    """高度随水平弧长线性变化，此时三维长度最短。"""
    s = np.r_[0., np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    ratio = s/s[-1] if s[-1] > 0 else np.array([0., 1.])
    return np.column_stack((xy, start[2] + (goal[2]-start[2])*ratio))


def path_length(path):
    return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()


def plan(env, start, goal):
    """返回 N×3 的路径点，首尾为起终点，相邻点之间沿直线飞行。"""
    for name, point in (("起点", start), ("终点", goal)):
        if env.is_outside(point) or env.is_collide(point, CLEARANCE+SKIN):
            raise ValueError(f"{name} {point} 越界或落在圆柱安全区内")
    if np.any(env.cylinders[:, 2] < env.env_height):
        raise ValueError("存在矮于飞行空间的圆柱，平面降维不成立")
    a, b = np.array(start, float), np.array(goal, float)
    arcs = shortest_route(env, a[:2], b[:2])[2]
    return lift(to_waypoints(env, a[:2], b[:2], arcs), a, b)


def lower_bound(env, start, goal):
    """安全距离取满 0.2 m、允许相切时的最短长度，任何可行路径都不会更短。"""
    a, b = np.array(start, float), np.array(goal, float)
    return hypot(shortest_route(env, a[:2], b[:2], skin=0)[3], b[2]-a[2])
