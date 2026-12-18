"""Descriptive coverage on a 105 × 68 m pitch. Gap is the uncovered share in points."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit

WEIGHTS = np.array([0.25, 0.30, 0.25, 0.20])  # action channel, focal marking, other options, depth
LIMIT = np.array([105.0, 68.0])


def distance(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(distance(v)[..., None], 1.0e-10)


def cap(v, s):
    return v * np.minimum(1.0, np.asarray(s) / np.maximum(distance(v), 1.0e-10))[..., None]


def smooth(x, hist, profile):
    frames = np.concatenate([hist, x])
    v = 0.55 * (x - frames[3:-3]) / 0.3 + 0.45 * (x - frames[:-6]) / 0.6
    return cap(v[:, :22], profile[None, :, 0])


def pressure(x, v, prof, targets, budget):
    """T × targets × defenders. Short drift, then acceleration with a directional initial speed."""
    dp = targets[:, :, None, :] - x[:, None, 11:22]
    u = v[:, None, 11:22]
    vmax, acc, brake = prof[None, None, 11:22, :].transpose(3, 0, 1, 2)
    d = distance(dp)
    after = dp - 0.20 * u
    left = np.maximum(distance(after) - 1.0, 0.0)
    proj = np.sum(unit(after) * u, axis=-1)
    # Bound the effect of initial speed, including a finite braking cost while retreating.
    s0 = 0.60 * np.clip(proj, 0.0, vmax)
    switch = (vmax**2 - s0**2) / (2 * acc)
    travel = (np.sqrt(s0**2 + 2 * acc * np.minimum(left, switch)) - s0) / acc + np.maximum(
        left - switch, 0.0
    ) / vmax
    tau = 0.20 + np.minimum(0.35, 0.35 * np.maximum(-proj, 0.0) / brake) + travel
    attention = expit((np.asarray(budget)[..., None] - tau) / 0.42)
    # Inside the tackling radius a defender can already contest the space.
    near = np.exp(-0.5 * (np.maximum(0.0, d - 1.0) / 0.75) ** 2)
    return np.maximum(near, attention)


def allocate(route, mark, priority, shape):
    """Use distinct defenders for marking. Evaluate depth independently."""
    covered = np.zeros((len(route), 10))
    depth = np.zeros((len(route), 4))
    for i in range(len(route)):
        row, col = linear_sum_assignment(mark[i] * priority[i, :, None], maximize=True)
        covered[i] = mark[i, row, col]
        row, col = linear_sum_assignment(shape[i], maximize=True)
        depth[i] = shape[i, row, col]
    core = np.stack(
        [
            route.max(1),
            covered[:, 0],
            (covered[:, 1:] * priority[:, 1:]).sum(1) / WEIGHTS[2],
            depth.mean(1),
        ],
        axis=1,
    )
    return dict(core=core, mark=covered, protect=depth)


def back_line(x, hist, meta):
    goal = meta["goal"]
    # Use the boundary and six previous frames only. Keep a common reference across versions.
    people = [i for i in range(11, 22) if i != meta["gkd"]]
    xs = np.concatenate([hist, x[:1]])[:, people, 0]
    base = np.median(np.sort(np.abs(xs - goal), axis=1)[:, :4])
    ball = x[:, 22]
    sign = 1 if goal == 0 else -1
    depth = np.clip(base + 0.5 * sign * (ball[:, 0] - x[0, 22, 0]), 5.0, 48.0)
    center = 34.0 + 0.38 * (ball[:, 1] - 34.0)
    width = 7.0 + 0.08 * depth
    coords = np.zeros((len(x), 4, 2))
    coords[:, :, 0] = goal + sign * depth[:, None]
    coords[:, :, 1] = center[:, None] + width[:, None] * np.arange(-1.5, 2.0, 1.0)
    return coords


def evaluate(x, hist, profile, meta, n, r, lam):
    """Each frame uses only that version's own XY history. A future window is aggregated later."""
    assert n != r and meta["gka"] not in (n, r)
    v = smooth(x, hist, profile)
    goal = np.array([meta["goal"], 34.0])
    ball = x[:, 22]
    points = back_line(x, hist, meta)
    field = pressure(x, v, profile, points, 2.5)
    field[:, :, meta["gkd"] - 11] = 0
    options = [i for i in range(11) if i != meta["gka"]]
    option = x[:, options]
    wait = distance(option - ball[:, None]) / 13.0
    ahead = np.clip(
        option + cap(v[:, options] * np.minimum(0.6, wait)[:, :, None], 3.0), 0.0, LIMIT
    )
    side = ahead + unit(goal - ahead) * np.minimum(2.0, distance(goal - ahead) * 0.6)[:, :, None]

    # A mark can restrict first control, the subsequent turn, or both.
    def at(pos, t):
        return pressure(x, v, profile, pos, t)

    dur = np.clip(wait + 0.70, 1.0, 2.15)
    mark = 0.55 * at(ahead, dur) + 0.45 * at(side, dur + 0.30)
    guard = np.clip(option + cap(0.35 * v[:, options], 2.0), 0.0, LIMIT)
    back = guard + unit(goal - guard) * np.minimum(2.0, distance(goal - guard) * 0.6)[:, :, None]
    carry = 0.55 * at(guard, 1.15) + 0.45 * at(back, 1.55)
    risk = np.exp(-distance(ahead - ball[:, None]) / 20.0 - distance(ahead - goal) / 30.0)
    # Carry follows the initiator, even when tracking does not establish ball possession.
    # Pass follows the ball towards the identified outlet. One timely block suffices.
    start = x[:, n]
    end = np.clip(start + cap(v[:, n] * 0.9, 4.0), 0.0, LIMIT)
    receiving = ahead[:, options.index(r)]
    alpha = np.linspace(0.1, 0.9, 13)

    def lane(a, b, time):
        line = a[:, None] + alpha[None, :, None] * (b - a)[:, None]
        z = at(line, np.asarray(time) * alpha)
        return z.max(axis=1), line, z.max(axis=-1)

    c, lc, zc = lane(start, end, 0.9)
    p, lp, zp = lane(ball, receiving, np.clip(distance(receiving - ball) / 13.0, 0, 2.5)[:, None])

    def task(acting):
        target = r if acting else n
        idx = [options.index(target)] + [k for k, a in enumerate(options) if a != target]
        secondary = risk[:, idx].copy()
        secondary[:, 0] = 0
        if acting:
            secondary[:, idx.index(options.index(n))] = 0  # no return pass to the initiator
        priority = secondary / secondary.sum(1, keepdims=True) * WEIGHTS[2]
        priority[:, 0] = WEIGHTS[1]
        arr = mark[:, idx].copy()
        if not acting:
            arr[:, 0] = carry[:, idx[0]]
        out = allocate(p if acting else c, arr, priority, field)
        # Restore ordering by original attacker. Zero-weight slots have no assigned marker.
        inv = np.argsort(idx)
        out["mark"] = np.where(priority > 0, out["mark"], 0)[:, inv]
        out["priority"] = priority[:, inv]
        return out

    # Interior action levels mix tasks on the same predicted scene.
    C = task(False) if lam != 1 else None
    P = task(True) if lam != 0 else None
    if C is None:
        core = P["core"]
    elif P is None:
        core = C["core"]
    else:
        core = (1 - lam) * C["core"] + lam * P["core"]
    return dict(
        gap=100 * (1 - core @ WEIGHTS),
        parts=100 * (1 - core),
        v=v,
        c=C,
        p=P,
        cl=lc,
        pl=lp,
        cways=zc,
        pways=zp,
        anchors=points,
        options=options,
        ahead=ahead,
        side=side,
        holder=guard[:, options.index(n)],
        holder_side=back[:, options.index(n)],
    )


def rolling(z):
    """Time average over native intervals, with half weight at each endpoint."""
    return np.mean((z[:-1] + z[1:]) * 0.5, axis=0)
