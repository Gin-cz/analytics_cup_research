"""Export two offline canvas views with team reach and gap density."""

import base64
import html
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from .defense import LIMIT, WEIGHTS, evaluate, pressure, rolling

W, H = 208, 120


class Field:
    """Sample both heat channels on the same metric grid as the camera."""

    def __init__(self, camera=None):
        if camera is None:
            step, left, top = 0.15, 1.2, 57.0
        else:
            step = 950 / (W * camera["k"])
            left = camera["cx"] - step * W / 2
            top = camera["cy"] + step * H / 2
        self.geometry = dict(step=step, top=top, left=left, w=W, h=H)
        self.x = left + step * (np.arange(W) + 0.5)
        self.y = top - step * (np.arange(H) + 0.5)
        self.mesh = np.stack(np.meshgrid(self.x, self.y), -1).reshape(-1, 2)
        self.inside = ((self.mesh >= 0) & (self.mesh <= LIMIT)).all(-1)
        self.step = step


DEFAULT = Field()


def kernel(pts, sigma, field=DEFAULT):
    # Density in points / m², normalized on the full pitch before cropping.
    def axis(z, grid, length):
        prob = ndtr((length - z) / sigma) - ndtr(-z / sigma)
        if field is not DEFAULT:
            # Integrate partial cells at the goal line. Off-pitch cells have zero mass.
            lo = np.clip(grid - field.step / 2, 0, length)
            hi = np.clip(grid + field.step / 2, 0, length)
            mass = ndtr((hi - z[:, None]) / sigma) - ndtr((lo - z[:, None]) / sigma)
            return mass / (field.step * prob[:, None])
        return np.exp(-0.5 * ((grid[None] - z[:, None]) / sigma) ** 2) / (
            np.sqrt(2 * np.pi) * sigma * prob[:, None]
        )

    return axis(pts[:, 1], field.y, LIMIT[1]), axis(pts[:, 0], field.x, LIMIT[0])


def exposure(ev, passing, meta, field=DEFAULT):
    p = ev["p" if passing else "c"]
    lane = ev["pl" if passing else "cl"]
    uncovered = ev.get("shot_uncovered", 1 - ev["pways" if passing else "cways"])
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
            y, x = kernel(pos, bandwidth, field)
            g += (y * mass[:, None]).T @ x
        assert g.min() >= -1.0e-8 and g.sum() * field.step**2 <= total + 0.001
        result.append(g)
    return np.stack(result)


def reach(y, v, prof, defender, field=DEFAULT):
    # All 11 defenders and all 11 attackers, with the same reach budget.
    order = np.r_[11:22, 0:11]
    ret = []
    for xy, vel in zip(y, v):
        points = field.mesh[None, field.inside]
        d = pressure(xy[None], vel[None], prof, points, 1.35)[0]
        a = pressure(xy[None, order], vel[None, order], prof[order], points, 1.35)[0]
        opp = a.max(-1)
        team = d.max(-1) * (1.0 - opp)
        view = np.zeros((H * W, 2))
        view[field.inside] = np.stack([team, d[:, defender - 11]], -1)
        ret.append(view.reshape(H, W, 2))
    return np.stack(ret)


def render(path, title, content):
    markup = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    data = json.dumps(content, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    path.write_text(markup.replace("@TITLE@", html.escape(title)).replace("@DATA@", data), encoding="utf8")


def camera(paths, ids, end, meta, plans=None):
    """One fixed scale per comparison, including all visible paths and planned runs."""
    grid = plans is None
    paths = [scene[: end + 1] for scene in paths]
    if not grid:
        paths.extend(y for name, y in plans.items() if name != "fan")
    xy = np.stack(paths)
    groups = [xy[:, :, ids + [22]].reshape(-1, 2)]
    if "shot" in (meta["start_event"]["kind"], meta["end_event"]["kind"]):
        goal = -1.25 if meta["goal"] == 0 else 106.25
        groups.append([[goal, 30.34], [goal, 37.66]])
    if not grid:
        # Leave space around the defender for the reach contour across both scenarios.
        defender = xy[:, :, meta["defender"]].reshape(-1, 2)
        groups.extend([defender - 8, defender + 8])
        if "fan" in plans:
            groups.append(plans["fan"].reshape(-1, 2))
    points = np.concatenate(groups)
    lo, hi = points.min(0), points.max(0)
    # Fit the printable area below the panel labels at 1920 × 1080.
    w, h, head, pad, max_scale = (632, 352, 42, 51, 18.7) if grid else (950, 530, 68, 64, 21.4)
    extent = np.maximum(hi - lo, 1.0)
    k = min(max_scale, (w - 2 * pad) / extent[0], (h - head - 2 * pad) / extent[1])
    cx, cy = (lo + hi) / 2
    return dict(end=end, k=k, cx=cx, cy=cy + head / (2 * k))


def write_event_viewers(folder, tracks, history, profile, meta, scenes, summary):
    """Export a short and full forecast, plus the defence against the final endpoint."""
    events = (meta["start_event"], meta["end_event"])
    write_viewers(folder, tracks, history, profile, meta, scenes, summary, events=events)


def write_viewers(folder, tracks, history, profile, meta, scenes, summary, *, events=None):
    label = dict(model=summary["generator"].replace("_", " ").title(), draw=summary["draw"])
    names = ["Carry", "Pass"]
    title = "Carry to pass"
    if events:
        names = [ev["label"] for ev in events]
        title = " → ".join(names)
        ids = [meta["actor"], meta["defender"]]
        for event in events:
            if event["kind"] == "pass":
                ids.append(event["receiver"])
            elif event["kind"] == "shot":
                ids.append(meta["gkd"])
        ids = list(dict.fromkeys(ids))
        label.update(jerseys=[[i, str(meta["shirts"][i])] for i in ids], defender=meta["defender"])
    panels = [dict(x=(x if events else x[:23]).tolist()) for x in tracks]
    panels[0]["name"], panels[-1]["name"] = names
    grid = dict(**label, n=3, end=22, panels=panels)
    field = DEFAULT
    if events:
        grid["views"] = [camera(tracks, ids, t, meta) for t in (22, tracks.shape[1] - 1)]
    render(folder / "trajectories.html", title, grid)
    if not scenes:
        return
    panels = []
    end = len(scenes["fixed"]) - 1
    first, base = tracks[0, : end + 1], tracks[-1, : end + 1]
    if events:
        view = camera([first, base], ids, end, meta, scenes)
        field = Field(view)
        label["views"] = [view]

    def data(y, final=True):
        if events:
            from .defense import evaluate_event

            event = events[int(final)]
            passing = event["kind"] == "pass"
            info = dict(meta, receiver=event["receiver"])
            ev = evaluate_event(y, history, profile, info, event)
        else:
            info, passing = meta, final
            ev = evaluate(y, history, profile, info, info["actor"], info["receiver"], float(passing))
        return ev["gap"], np.concatenate(
            [reach(y, ev["v"], profile, info["defender"], field),
             exposure(ev, passing, info, field)[..., None]],
            -1,
        )

    def emit(name, scene, scores, heat, stop=end):
        # Compress the exposure field only after weighting the underlying quantities.
        raw = heat.copy()
        raw[..., 2] = 1 - np.exp(-np.maximum(0, raw[..., 2]) / 1.06)
        fields = [
            base64.b64encode(np.rint(z * 255).clip(0, 255).astype("u1").tobytes()).decode("ascii")
            for z in raw
        ]
        gaps = [float(v) if i <= stop else None for i, v in enumerate(scores)]
        if len(scores) < len(scene):
            gaps.extend([None] * (len(scene) - len(scores)))
            fields.extend([None] * (len(scene) - len(scores)))
        panels.append(dict(name=name, x=scene.tolist(), gap=gaps, fields=fields))

    stop = summary["support_frames"][0]
    supported = first[: max(0, stop + 1)] if events else first
    initial = data(supported, False) if len(supported) else ([], np.empty((0, H, W, 3)))
    emit(names[0], first, *initial, stop=stop)
    emit(names[1] + " forecast", base, *data(base))
    fixed = scenes["fixed"]
    scores, fields = data(fixed)
    if "response" in scenes:
        response = scenes["response_only"]
        emit(names[1] + " response", response, *data(response))
        # The fourth panel shows the fixed surroundings for spatial reference.
        # Only scores and the uncompressed fields are averaged.
        p = summary["response_weight"]
        g, f = data(scenes["response"])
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
        field=field.geometry,
        before=summary["baseline"],
        after=summary["mean"],
    )
    render(folder / "intervention.html", "Defensive coverage", doc)
