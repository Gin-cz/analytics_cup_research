"""Causal, conservative control evidence for 10 Hz joint tracks (XY in metres).
Control does not imply a recorded action. No future frame, team labels from a
tracker, intended receiver or event outcome are used in the detector.
"""

import numpy as np

HZ = 10.0


def owners(x):
    """Estimate control on generated XY. Negative values mean unconfirmed control."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (23, 2) or not np.isfinite(x).all():
        raise ValueError("Expected finite joint positions [time,23,2]")
    T = len(x)
    inbounds = ((x >= 0.0) & (x <= [105.0, 68.0])).all(axis=-1)
    ball_ok = inbounds[:, 22]
    eligible = inbounds[:, :22] & ball_ok[:, None]
    with np.errstate(invalid="ignore", over="ignore"):
        relative = x[:, :22] - x[:, 22:23]
        distance = np.linalg.norm(relative, axis=-1)
        diagnostic = np.where(eligible, distance, np.inf)
        closest = diagnostic.argmin(axis=1)
        gap = diagnostic.min(axis=1)
        closest[~np.isfinite(gap)] = -1
        gap[~np.isfinite(gap)] = np.nan
        ball_speed = np.full(T, np.nan)
        ball_speed[1:] = HZ * np.linalg.norm(np.diff(x[:, 22], axis=0), axis=-1)
        rel_speed = np.full((T, 22), np.nan)
        rel_speed[1:] = HZ * np.linalg.norm(np.diff(relative, axis=0), axis=-1)
    # Require an observed pair for each velocity and no contact through gaps.
    pair = np.zeros_like(eligible)
    pair[1:] = eligible[:-1] & eligible[1:]
    ball_speed[1:][~(ball_ok[:-1] & ball_ok[1:])] = np.nan
    rel_speed[~pair] = np.nan
    near = eligible & (distance <= 1.55)
    compatible = near & pair & (rel_speed <= 4.0) & (ball_speed[:, None] <= 10.0)
    # Two full intervals of proximity and comotion (0.2 s).
    confirmed = np.zeros_like(eligible)
    confirmed[2:] = compatible[2:] & compatible[1:-1] & near[:-2]
    # Continuing a prior contact uses a modest distance hysteresis.
    keep = pair & (distance <= 1.8) & (rel_speed <= 4.5) & (ball_speed[:, None] <= 10.0)
    with np.errstate(invalid="ignore", over="ignore"):
        q = np.exp(
            -0.5
            * ((distance / 1.45) ** 2 + (rel_speed / 3.25) ** 2 + (ball_speed[:, None] / 12.0) ** 2)
        )
    q[~np.isfinite(q)] = 0.0

    owner = np.full(T, -1, dtype=np.int16)
    for t in range(T):
        if not ball_ok[t]:
            continue
        if t == 0:
            # Initial Carry cue only. Ambiguous starts are left unresolved.
            i = int(closest[t])
            if i < 0 or i >= 11 or gap[t] > 1.35:
                continue
            if np.partition(diagnostic[t], 1)[1] - gap[t] < 0.55:
                continue
        else:
            prev = owner[t - 1]
            scores = np.where(confirmed[t], q[t], 0.0)
            if prev >= 0 and keep[t, prev]:
                scores[prev] = q[t, prev]
            i = int(scores.argmax())
            quality = scores[i]
            if quality < 0.24:
                continue
            # Abstain when a nearby rival fits almost equally well. Include
            # arrivals that have yet to satisfy the full confirmation window.
            rival = np.where(compatible[t], q[t], 0.0)
            rival[i] = 0.0
            margin = quality - rival.max()
            if margin < 0.08:
                continue

        owner[t] = i
    return owner
