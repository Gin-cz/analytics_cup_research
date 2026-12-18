"""Export two offline canvas views with team reach and gap density."""

import base64
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .defense import LIMIT, WEIGHTS, evaluate, pressure, rolling

step = 0.15
W, H = 208, 120
left, top = 1.2, 57.0
gx = left + step * (np.arange(W) + 0.5)
gy = top - step * (np.arange(H) + 0.5)
mesh = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)


def kernel(pts, sigma):
    # Density in points / m², normalized on the full pitch before cropping.
    def axis(z, grid, length):
        prob = ndtr((length - z) / sigma) - ndtr(-z / sigma)
        return np.exp(-0.5 * ((grid[None] - z[:, None]) / sigma) ** 2) / (
            np.sqrt(2 * np.pi) * sigma * prob[:, None]
        )

    return axis(pts[:, 1], gy, LIMIT[1]), axis(pts[:, 0], gx, LIMIT[0])


def exposure(ev, passing, meta):
    p = ev["p" if passing else "c"]
    lane = ev["pl" if passing else "cl"]
    uncovered = 1 - ev["pways" if passing else "cways"]
    result = []
    for t in range(len(ev["gap"])):
        # Allocate the existing lane loss between its sampled points.
        items = []
        part = ev["parts"][t] * WEIGHTS
        weights = uncovered[t] / max(1.0e-12, uncovered[t].sum())
        items.append((lane[t], part[0] * weights, 1.05))
        # A mark covers projected control and its goal-side turn point.
        loss = p["priority"][t] * (1.0 - p["mark"][t]) * 100
        idx = ev["options"].index(meta["receiver" if passing else "actor"])
        a, b = ev["ahead"][t].copy(), ev["side"][t].copy()
        if not passing:
            a[idx], b[idx] = ev["holder"][t], ev["holder_side"][t]
        assert abs(loss[idx] - part[1]) < 1.0e-7 and abs(loss.sum() - part[1] - part[2]) < 1.0e-7
        items.extend([(a, 0.55 * loss, 1.55), (b, 0.45 * loss, 1.55)])
        items.append((ev["anchors"][t], 100 * WEIGHTS[3] * (1.0 - p["protect"][t]) / 4, 2.1))
        total = sum(m.sum() for _, m, _ in items)
        assert abs(total - ev["gap"][t]) < 1.0e-7
        g = np.zeros((H, W))
        for pos, mass, bandwidth in items:
            y, x = kernel(pos, bandwidth)
            g += (y * mass[:, None]).T @ x
        assert g.min() >= -1.0e-8 and g.sum() * step**2 <= total + 0.001
        result.append(g)
    return np.stack(result)


def reach(y, v, prof, defender):
    # All 11 defenders and all 11 attackers, with the same reach budget.
    order = np.r_[11:22, 0:11]
    ret = []
    for xy, vel in zip(y, v):
        points = mesh[None]
        d = pressure(xy[None], vel[None], prof, points, 1.35)[0]
        a = pressure(xy[None, order], vel[None, order], prof[order], points, 1.35)[0]
        opp = a.max(-1)
        team = d.max(-1) * (1.0 - opp)
        ret.append(np.stack([team, d[:, defender - 11]], -1).reshape(H, W, 2))
    return np.stack(ret)


def render(path, title, content):
    markup = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    data = json.dumps(content, separators=(",", ":"), allow_nan=False)
    path.write_text(markup.replace("@TITLE@", title).replace("@DATA@", data), encoding="utf8")


def write_viewers(folder, tracks, history, profile, meta, scenes, summary):
    label = dict(model=summary["generator"].replace("_", " ").title(), draw=summary["draw"])
    grid = dict(**label, n=3, end=22, panels=[dict(x=x[:23].tolist()) for x in tracks])
    render(folder / "trajectories.html", "Carry to pass", grid)
    if not scenes:
        return
    panels = []

    def data(y, passing):
        ev = evaluate(y, history, profile, meta, meta["actor"], meta["receiver"], float(passing))
        return ev["gap"], np.concatenate(
            [reach(y, ev["v"], profile, meta["defender"]), exposure(ev, passing, meta)[..., None]],
            -1,
        )

    def emit(name, scene, scores, field, stop=20):
        # Compress the exposure field only after weighting the underlying quantities.
        raw = field.copy()
        raw[..., 2] = 1 - np.exp(-np.maximum(0, raw[..., 2]) / 1.06)
        fields = [
            base64.b64encode(np.rint(z * 255).clip(0, 255).astype("u1").tobytes()).decode("ascii")
            for z in raw
        ]
        gaps = [float(v) if i <= stop else None for i, v in enumerate(scores)]
        panels.append(dict(name=name, x=scene.tolist(), gap=gaps, fields=fields))

    end = len(scenes["fixed"]) - 1
    carry, base = tracks[0, : end + 1], tracks[-1, : end + 1]
    emit("Carry", carry, *data(carry, False), stop=summary["support_frames"][0])
    emit("Pass forecast", base, *data(base, True))
    fixed = scenes["fixed"]
    scores, fields = data(fixed, True)
    if "response" in scenes:
        response = scenes["response_only"]
        emit("Pass response", response, *data(response, True))
        # The fourth panel shows the fixed surroundings for spatial reference.
        # Only scores and the uncompressed fields are averaged.
        p = summary["response_weight"]
        g, f = data(scenes["response"], True)
        scores, fields = (1 - p) * scores + p * g, (1 - p) * fields + p * f
        emit("Weighted plan", fixed, scores, fields)
        panels[-1]["fan"] = scenes["fan"].tolist()
    else:
        emit("Fixed plan", fixed, scores, fields)
    np.testing.assert_allclose(rolling(scores), summary["mean"], atol=1.0e-8, rtol=0)
    doc = dict(
        **label,
        n=2,
        end=end,
        panels=panels,
        field=dict(step=step, top=top, left=left, w=W, h=H),
        before=summary["baseline"],
        after=summary["mean"]
    )
    render(folder / "intervention.html", "Defensive coverage", doc)
