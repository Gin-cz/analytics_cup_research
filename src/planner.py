"""Search a finite set of runs using joint XY paths. No model internals are needed."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product

import numpy as np

from .defense import LIMIT, evaluate, evaluate_event, rolling
from .ownership import owners

DT = 0.1
MIN_SPACE = 0.45
CONTROLS = list(product(range(2, 15), range(0, 360, 15), (0.10, 0.25, 0.50, 0.75, 1.0), (0.5, 1.0)))


def support(x, actor):
    """Last frame before any exit or confirmed control by another player."""
    control = owners(x)
    invalid = ((x < 0) | (x > LIMIT)).any((1, 2)) | ((control >= 0) & (control != actor))
    return int(invalid.argmax()) - 1 if invalid.any() else len(x) - 1


def exclusion(x, meta):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite candidate trajectory")
    if ((x < 0) | (x > LIMIT)).any():
        return "boundary"
    # Exact minimum distance along each pair of line segments.
    d = meta["defender"]
    others = np.delete(np.arange(22), d)
    p = x[:, others] - x[:, d : d + 1]
    v = np.diff(p, axis=0)
    frac = np.clip(-(v * p[:-1]).sum(-1) / np.maximum((v * v).sum(-1), 1e-14), 0, 1)
    if np.linalg.norm(p[:-1] + v * frac[..., None], axis=-1).min() < MIN_SPACE:
        return "clearance"
    if support(x, meta["actor"]) < len(x) - 1:
        return "new_control"
    return ""


def steer(run, control, profile):
    """A bounded velocity change with distinct acceleration and braking budgets."""
    start, angle, fraction, effort = control
    vmax, accel, brake = profile
    target = vmax * fraction * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    y = run.copy()
    v = (y[start] - y[start - 1]) / DT
    for t in range(start + 1, len(y)):
        delta = target - v
        radius = DT * effort * (brake if delta.dot(v) < 0 else accel)
        v = v + min(1.0, radius / max(1.0e-12, np.sqrt(delta.dot(delta)))) * delta
        y[t] = y[t - 1] + DT * v
    return y


def scenarios(base, profile, defender, controls, react=None):
    """Use the same run in both worlds. react supplies shifts against a matched rollout."""
    fixed = np.repeat(base[None], len(controls) + 1, axis=0)
    for i, ctrl in enumerate(controls, 1):
        fixed[i, :, defender] = steer(base[:, defender], ctrl, profile[defender])
    if react is None:
        return fixed, None
    response = fixed.copy()
    others = np.arange(23) != defender
    for left in range(1, len(fixed), 128):
        batch = response[left : left + 128]
        shifts = react(batch[:, :, defender] - base[None, :, defender])
        if shifts.shape != (len(batch), len(base) - 1, 23, 2) or not np.isfinite(shifts).all():
            raise ValueError("Invalid joint response")
        for i, (scene, shift) in enumerate(zip(batch, shifts)):
            start = controls[left + i - 1][0]
            # Preserve the prefix through onset. Apply subsequent relative changes.
            scene[start + 1 :, others] += (shift[start:] - shift[start - 1])[:, others]
    return fixed, response


def score(scene, history, profile, meta):
    reason = exclusion(scene, meta)
    if reason:
        return reason, None
    if "end_event" in meta:
        metrics = evaluate_event(scene, history, profile, meta, meta["end_event"])
    else:
        metrics = evaluate(scene, history, profile, meta, meta["actor"], meta["receiver"], 1.0)
    return "", float(rolling(metrics["gap"]))


def rank(fixed, response):
    """Sweep response weights on a common feasible set. The unedited run wins ties."""
    scores = (
        np.column_stack([fixed, response]) if response is not None else np.array(fixed)[:, None]
    )
    scores = scores.astype(float)
    eligible = np.flatnonzero(np.isfinite(scores).all(1))
    if not len(eligible) or eligible[0] != 0:
        raise ValueError("The unchanged run is not scorable over the requested interval")
    values = scores[eligible]
    winner = int(eligible[values.mean(1).argmin()])
    rows = []
    if response is not None:
        for j in range(11):
            p = j / 10
            cost = (1 - p) * values[:, 0] + p * values[:, 1]
            idx = int(cost.argmin())
            selected = float((1 - p) * scores[winner, 0] + p * scores[winner, 1])
            rows.append(
                dict(
                    response_weight=p,
                    winner_index=int(eligible[idx]),
                    mean=float(cost[idx]),
                    gain=float(cost[0] - cost[idx]),
                    default_regret=selected - float(cost[idx]),
                )
            )
    summary = dict(
        feasible=len(eligible) - 1,
        winner=winner,
        baseline=float(scores[0].mean()),
        mean=float(scores[winner].mean()),
        gain=float(scores[0].mean() - scores[winner].mean()),
        within_quarter_point=int((values.mean(1) <= scores[winner].mean() + 0.25).sum()),
    )
    return summary, rows


def search(base, history, profile, meta, react=None, workers=1, controls=CONTROLS):
    """The attack is fixed. Response weights are sensitivity parameters, not estimates."""
    fixed, response = scenarios(base, profile, meta["defender"], controls, react)
    compute = partial(score, history=history, profile=profile, meta=meta)
    paths = fixed if response is None else np.concatenate([fixed, response])
    if workers > 1:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            results = list(pool.map(compute, paths, chunksize=32))
    else:
        results = list(map(compute, paths))
    a, b = results[: len(fixed)], results[len(fixed) :]
    summary, weights = rank([v for _, v in a], [v for _, v in b] if b else None)
    trials = []
    for i, control in enumerate([None] + list(controls)):
        start, cmd, fraction, effort = control or (0, None, 0, None)
        row = dict(
            index=i,
            start_s=start / 10 if i else None,
            heading_deg=cmd,
            speed_m_s=float(fraction * profile[meta["defender"], 0]) if i else None,
            effort=effort,
            fixed_gap=a[i][1],
            fixed_exclusion=a[i][0],
        )
        if b:
            row.update(response_gap=b[i][1], response_exclusion=b[i][0])
        trials.append(row)
    winner = summary["winner"]
    summary.update(
        controls=len(controls),
        control=trials[winner],
        response_weight=0.5 if b else None,
        mode="paired" if b else "fixed",
    )
    scenes = {"fixed": fixed[winner]}
    if b:
        best_response = min((i for i, (why, _) in enumerate(b) if not why), key=lambda i: b[i][1])
        summary["response_only"] = trials[best_response]
        scenes.update(
            response=response[winner],
            response_only=response[best_response],
            fan=fixed[sorted({r["winner_index"] for r in weights}), :, meta["defender"]],
        )
    return summary, trials, weights, scenes
