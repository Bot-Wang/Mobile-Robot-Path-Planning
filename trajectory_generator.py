"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""

import numpy as np
from path_planner import gaps


def certified(ctrl, disks, depth=12):
    """Bound the Bezier curve by a tube around its endpoint chord."""
    a, b = ctrl[0, :2], ctrl[-1, :2]
    v = b-a
    q = ctrl[1:-1, :2]-a
    proj = np.clip(q @ v / max(v @ v, 1e-30), 0, 1)
    radius = np.max(np.linalg.norm(q-proj[:, None]*v, axis=1))
    if np.all(gaps(a, b, disks) > radius + 1e-12):
        return True
    if depth == 0:
        return False
    # de Casteljau subdivision at u=1/2
    layers = [ctrl]
    for _ in range(5):
        p = layers[-1]
        layers.append((p[:-1]+p[1:])/2)
    left = np.array([p[0] for p in layers])
    right = np.array([p[-1] for p in reversed(layers)])
    return certified(left, disks, depth-1) and certified(right, disks, depth-1)


def generate(env, path):
    """Quintic Bezier interpolation with shared velocities and zero knot accelerations."""
    delta = np.diff(path, axis=0)
    length = np.linalg.norm(delta, axis=1)
    if np.any(length <= 0):
        raise ValueError("Repeated consecutive waypoints")
    dt = np.maximum(length / 1.5, np.sqrt(3*length))
    sec = delta / dt[:, None]
    vel = np.zeros_like(path, dtype=float)
    direction = delta / length[:, None]
    speed = length/dt
    vel[1:-1] = ((direction[:-1]+direction[1:])/2
                 * np.minimum(speed[:-1], speed[1:])[:, None])
    scales = np.ones(len(path))
    # Changing a knot velocity affects both adjacent segments. Recheck both.
    for attempt in range(22):
        v = vel*scales[:, None]
        a, b = path[:-1], path[1:]
        l, r = v[:-1]*dt[:, None]/5, v[1:]*dt[:, None]/5
        ctrl = np.stack((a, a+l, a+2*l, b-2*r, b-r, b), axis=1)
        bad = []
        for i, points in enumerate(ctrl):
            if (np.any(points < 0) or np.any(points > env.space_size)
                    or not certified(points, env.cylinders)):
                bad.append(i)
        if not bad:
            return np.r_[0., np.cumsum(dt)], ctrl, scales
        ids = np.unique(bad + [i+1 for i in bad])
        scales[ids] *= 0.5 if attempt < 20 else 0
    raise RuntimeError("Cannot certify trajectory")


def evaluate(times, ctrl, t, derivative=0):
    """Evaluate position or physical time derivatives via de Casteljau."""
    t = np.asarray(t)
    i = np.clip(np.searchsorted(times, t, side='right')-1, 0, len(ctrl)-1)
    dt = np.diff(times)[i, None, None]
    u = (t-times[i])[..., None, None]/dt
    p = ctrl[i]
    for _ in range(derivative):
        p = (p.shape[-2]-1)*np.diff(p, axis=-2)/dt
    while p.shape[-2] > 1:
        p = (1-u)*p[..., :-1, :] + u*p[..., 1:, :]
    return p[..., 0, :]
