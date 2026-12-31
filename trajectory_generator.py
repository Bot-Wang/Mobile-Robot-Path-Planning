"""经过全部路径点的平滑轨迹。

直线段上沿原路径加减速，转弯处用最小 jerk 曲线过渡。过渡曲线的形状只由
路径点决定，与飞行速度无关，因此先检查形状是否安全，再计算能飞多快。
"""
import numpy as np
from path_planner import CLEARANCE

V_MAX = 2.0       # m/s
A_MAX = 2.0       # m/s^2
REACH = 1.2       # 过渡曲线从转角两侧多远处开始，m
DV_MIN = 0.1      # 小于该值的速度差不单独安排加减速，m/s
SHORT = 0.5       # 短于该值的匀速段并入相邻的加减速，m
PIECES = 16       # 检查时每段曲线等分的份数


def split_matrix(n, m=PIECES):
    """把 n 次 Bezier 曲线等分成 m 份的系数，形状 (m, n+1, n+1)。"""
    out = np.empty((m, n+1, n+1))
    for i in range(m):
        for k in range(n+1):
            w = np.eye(n+1)
            for u in [i/m]*(n-k) + [(i+1)/m]*k:
                w = (1-u)*w[:-1] + u*w[1:]
            out[i, k] = w[0]
    return out


SPLIT = {n: split_matrix(n) for n in (3, 4, 5)}


def split(ctrl):
    return np.einsum('mij,sjd->smid', SPLIT[ctrl.shape[1]-1], ctrl)


def min_jerk(points, T, v0, v1):
    """给定首末速度（首末加速度为零），求内部节点的速度和加速度。

    固定路径点和时长后，jerk 平方积分最小等价于 jerk、snap 在内部节点连续。
    """
    m = len(points)-2
    d = np.diff(points, axis=0)
    A, b = np.zeros((2*m, 2*m+4)), np.zeros((2*m, 3))
    for k in range(m):                # 左段时长 p，右段时长 q
        p, q, r = T[k], T[k+1], 2*k
        A[r, r:r+6] = (-24/p**2, -3/p, 36/q**2-36/p**2, 9/p+9/q, 24/q**2, -3/q)
        A[r+1, r:r+6] = (-168/p**3, -24/p**2, -192/p**3-192/q**3,
                         36/p**2-36/q**2, -168/q**3, 24/q**2)
        b[r] = 60*(d[k+1]/q**3 - d[k]/p**3)
        b[r+1] = -360*(d[k]/p**4 + d[k+1]/q**4)
    b -= A[:, :1]*v0 + A[:, -2:-1]*v1
    x = np.linalg.solve(A[:, 2:-2], b)
    zero = np.zeros(3)
    return np.vstack((v0, x[::2], v1)), np.vstack((zero, x[1::2], zero))


def to_bezier(points, v, a, T):
    h = np.asarray(T)[:, None]
    p, q = points[:-1], points[1:]
    return np.stack((p, p + v[:-1]*h/5, p + 2*v[:-1]*h/5 + a[:-1]*h**2/20,
                     q - 2*v[1:]*h/5 + a[1:]*h**2/20, q - v[1:]*h/5, q), axis=1)


def is_safe(ctrl, env):
    """整段曲线（不是采样点）是否避开所有圆柱且不越界。

    对每一小份曲线和每个圆柱，由圆心指向弦上最近点作法线。若六个控制点都在
    圆的这条切线外侧，按凸包性质，这一小份曲线全部在圆外。
    """
    c = split(ctrl)
    if (c < 0).any() or (c > np.array(env.space_size)).any():
        return False
    centers, radii = env.cylinders[:, :2], env.cylinders[:, 3] + CLEARANCE
    c = c[..., :2].reshape(-1, 6, 2)
    a, d = c[:, None, 0], (c[:, -1]-c[:, 0])[:, None]
    u = ((centers-a)*d).sum(-1) / np.maximum((d*d).sum(-1), 1e-30)
    n = a + np.clip(u, 0, 1)[..., None]*d - centers
    n = n / np.maximum(np.sqrt((n*n).sum(-1, keepdims=True)), 1e-30)
    proj = c @ n.transpose(0, 2, 1) - (centers*n).sum(-1)[:, None]
    return bool((proj.min(1) > radii).all())


def peaks(ctrl, T):
    """速度、加速度模长的上界，同样来自凸包性质。"""
    h = np.asarray(T)[:, None, None]
    vel = 5*np.diff(ctrl, axis=1)/h
    acc = 4*np.diff(vel, axis=1)/h
    return [np.sqrt((split(x)**2).sum(-1)).max() for x in (vel, acc)]


def round_corners(env, path, seg, unit):
    """在每个转角处生成过渡曲线，相距太近的转角合并处理。

    返回若干 (首转角, 末转角, 前伸距离, 后伸距离, 控制点, 时长)，速度按 1 m/s 计。
    """
    n = len(path)
    reach = np.full(n, REACH)
    for _ in range(16):
        groups = []
        for k in range(1, n-1):
            if groups and seg[k-1] < reach[k-1]+reach[k]:
                groups[-1][1] = k
            else:
                groups.append([k, k])
        bends = []
        for i, j in groups:
            before = min(reach[i], 0.4*seg[i-1])
            after = min(reach[j], 0.4*seg[j])
            pts = np.vstack((path[i]-before*unit[i-1], path[i:j+1], path[j]+after*unit[j]))
            T = np.r_[before, seg[i:j], after]
            ctrl = to_bezier(pts, *min_jerk(pts, T, unit[i-1], unit[j]), T)
            if is_safe(ctrl, env):
                bends.append((i, j, before, after, ctrl, T))
            else:
                reach[i:j+1] /= 2      # 收短后曲线更贴近折线
        if len(bends) == len(groups):
            return bends
    raise RuntimeError("转角处找不到安全的过渡曲线")


def straight(p, unit, room, va, vb):
    """直线段：由 va 加速到不超过 V_MAX，再减速到 vb，加速度始终连续。"""
    top = min(V_MAX, np.sqrt((va*va+vb*vb)/2 + A_MAX*room/1.5))
    up, down = .75*(top**2-va**2)/A_MAX, .75*(top**2-vb**2)/A_MAX
    small_up, small_down = top-va < DV_MIN, top-vb < DV_MIN
    if small_up and (small_down or room-down < SHORT) or small_down and room-up < SHORT:
        pieces = [(room, va, vb)]      # 速度差很小或匀速段太短，直接一次过渡
    elif small_up:
        pieces = [(room-down, va, top), (down, top, vb)]
    elif small_down:
        pieces = [(up, va, top), (room-up, top, vb)]
    else:
        pieces = [(up, va, top), (room-up-down, top, top), (down, top, vb)]
    s, ctrl, T = 0., [], []
    for dist, v0, v1 in pieces:
        if dist < 1e-9:
            continue
        ends = np.array([p+s*unit, p+(s+dist)*unit])
        dt = [2*dist/(v0+v1)]
        ctrl.append(to_bezier(ends, np.array([v0*unit, v1*unit]), np.zeros((2, 3)), dt)[0])
        T += dt
        s += dist
    return ctrl, T


def generate(env, path):
    """返回 (各段起止时刻, 控制点, 各路径点对应的时刻)。"""
    path = np.asarray(path, float)
    delta = np.diff(path, axis=0)
    seg = np.linalg.norm(delta, axis=1)
    if np.any(seg <= 0):
        raise ValueError("存在重复的相邻路径点")
    unit = delta/seg[:, None]
    bends = round_corners(env, path, seg, unit)

    # 形状不变时，速度与 v 成正比，加速度与 v^2 成正比，由此得到过弯限速
    limit = [0.]
    for *_, ctrl, T in bends:
        v, a = peaks(ctrl, T)
        limit.append(min(V_MAX/v, np.sqrt(A_MAX/max(a, 1e-12))))
    limit.append(0.)

    # 相邻弯道之间的直线长度，再正反各扫一遍，保证来得及加减速
    room, used = [], 0.
    for i, j, before, after, *_ in bends:
        room.append(seg[i-1]-used-before)
        used = after
    room.append(seg[-1]-used)
    v = np.array(limit)
    for k in range(1, len(v)):
        v[k] = min(v[k], np.sqrt(v[k-1]**2 + A_MAX*room[k-1]/.75))
    for k in range(len(v)-2, -1, -1):
        v[k] = min(v[k], np.sqrt(v[k+1]**2 + A_MAX*room[k]/.75))

    ctrl, dt, stamp = [], [], [0.]
    here = path[0]
    for k in range(len(room)):
        u = unit[bends[k][0]-1] if k < len(bends) else unit[-1]
        c, t = straight(here, u, room[k], v[k], v[k+1])
        ctrl += c
        dt += t
        if k < len(bends):
            _, _, _, _, c, T = bends[k]
            t = T/v[k+1]
            stamp += list(sum(dt) + np.cumsum(t)[:-1])
            ctrl += list(c)
            dt += list(t)
            here = c[-1, -1]
    times = np.r_[0., np.cumsum(dt)]
    return times, np.array(ctrl), np.r_[stamp, times[-1]]


def evaluate(times, ctrl, t, order=0):
    """用 de Casteljau 算法求位置（order=0）或对时间的导数。"""
    t = np.asarray(t, float)
    i = np.clip(np.searchsorted(times, t, side='right')-1, 0, len(ctrl)-1)
    h = np.diff(times)[i]
    u = ((t-times[i])/h)[..., None, None]
    p = ctrl[i]
    for _ in range(order):
        p = (p.shape[-2]-1)*np.diff(p, axis=-2)/h[..., None, None]
    while p.shape[-2] > 1:
        p = (1-u)*p[..., :-1, :] + u*p[..., 1:, :]
    return p[..., 0, :]
