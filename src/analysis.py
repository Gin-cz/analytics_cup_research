"""Generate coupled attack forecasts and search defensive runs for one match frame."""

import json

import numpy as np
import torch

from .data import ACTOR_ID, DEFENDER_ID, FUTURE, MID, PITCH, RECEIVER_ID, T
from .defense import rolling
from .explorer import bundle
from .generators import Condition
from .generators.attack import interpolate
from .interventions import PATHS, endpoints, path_gap
from .ownership import owners
from .planner import CONTROLS, exclusion, search, support
from .train import write_csv
from .viewer import write_event_viewers, write_viewers

SEED = 1925299


def load_case(cache, device):
    with np.load(cache / "case.npz", allow_pickle=False) as z:
        history = z["x"]
        ids = z["ids"].tolist()
        meta = dict(
            actor=ids.index(ACTOR_ID),
            receiver=ids.index(RECEIVER_ID),
            defender=ids.index(DEFENDER_ID),
            goal=0,
            gka=int(z["gka"]),
            gkd=int(z["gkd"]),
        )
        hist = torch.as_tensor(history, dtype=torch.float32, device=device)
        mask = torch.as_tensor(z["detect"], device=device)
        profile = z["profile"]

    def slot(key):
        return torch.tensor([meta[key]], device=device)

    request = Condition(
        (hist - hist.new_tensor(PITCH / 2))[None],
        mask[None],
        slot("actor"),
        slot("receiver"),
        hist.new_ones(1),
    )
    return request, history, profile, meta, ids


def sweep(model, request, origin, events=None, *, draws=32):
    """Nine action settings share exactly one latent draw in each group."""
    device = request.history.device
    count = 1 if model.noise_shape == (0,) else draws
    rng = torch.Generator(device=device).manual_seed(SEED)
    noise = model.noise(count, rng)
    levels = torch.arange(9, device=device) / 8
    if events is None:
        inputs = request.repeat(count * 9)._replace(action=levels.repeat(count))
    else:
        inputs = interpolate(request, *events, levels.repeat(count))
    pred = model.generate(inputs, noise.repeat_interleave(9, 0))
    if pred.shape != (count * 9, FUTURE, 23, 2) or not torch.isfinite(pred).all():
        raise ValueError("Generator must return finite [batch,64,23,2] forecasts")
    xy = torch.cat(
        [pred.new_tensor(origin).expand(len(pred), 1, 23, 2), pred + pred.new_tensor(PITCH / 2)], 1
    )
    return xy.reshape(count, 9, FUTURE + 1, 23, 2).cpu().numpy(), noise


def pass_end(path, actor, paired):
    # Joint response compares a full 2 s in both worlds. A fixed-only search
    # can stop one frame before a turnover, as long as it reaches the kick.
    return 20 if paired else min(20, support(path[:21], actor))


def select_draw(worlds, meta, paired, draw=None):
    """Display screen uses generated motion only. Never rank by gains or factual error."""
    if draw is not None and not 1 <= draw <= len(worlds):
        raise ValueError(f"Choose a draw from 1 to {len(worlds)}")
    scorable = []
    preferred = []
    for i, group in enumerate(worlds, 1):
        events = "end_event" in meta
        end = 20 if events else pass_end(group[-1], meta["actor"], paired)
        if end < 10 or exclusion(group[-1, : end + 1].astype(float), meta):
            continue
        scorable.append(i)
        if events:
            # Only use the common two-second window for display eligibility.
            if support(group[0, :21], meta["actor"]) >= 20:
                preferred.append(i)
            continue
        on_pitch = ((group >= 0) & (group <= PITCH)).all()
        if on_pitch and (owners(group[0])[10:26] == meta["actor"]).all():
            preferred.append(i)
    index = draw or (preferred or scorable or [1])[0]
    return index, preferred, scorable


def level_scores(tracks, history, profile, meta):
    """Keep the unedited baseline at each level. Blank unsupported 2 s intervals."""
    for i, xy in enumerate(tracks):
        level = i / 8
        first = xy[:21]
        end = support(first, meta["actor"])
        gap = np.full(21, np.nan)
        if end >= 0:
            gap[:end + 1] = path_gap(first[:end + 1], history, profile, meta, level)
        yield dict(
            level=level, last_valid_frame=end,
            mean_gap_2s=float(rolling(gap)) if end == 20 else None,
            **{f"gap_{j:02d}": float(v) if np.isfinite(v) else None for j, v in enumerate(gap)},
        )


def common_draw(reports):
    """Maximize feasible comparisons, break ties by start support and then draw order."""
    def count(i, key):
        return sum(i in report[key] for report in reports)

    return max(
        range(1, len(reports[0]["worlds"]) + 1),
        key=lambda i: (count(i, "scorable"), count(i, "preferred") == len(reports)),
    )


@torch.no_grad()
def analyze(model, cache, out, device, workers=1, draw=None, fixed_only=False,
            *, intervention=None, receiver=19, alternative=14):
    """Generate all requested paths first so that comparisons can share one noise draw."""
    model.eval()
    request, history, profile, info, ids = load_case(cache, device)
    paired = not fixed_only and callable(model.react)
    if intervention:
        with np.load(cache / "case.npz") as z:
            if "shirts" not in z:
                raise ValueError("Prepare the event cache first")
            info["shirts"] = z["shirts"].tolist()
    paths = PATHS if intervention == "all" else [intervention]
    reports = []
    for path in paths:
        meta = info.copy()
        pair = None
        root = out
        end_request = request
        if path:
            pair = endpoints(path, meta, receiver, alternative)
            meta.update(start_event=pair[0], end_event=pair[1], receiver=pair[1]["receiver"])
            end_request = interpolate(request, *pair, request.history.new_ones(1))
            suffix = "".join(f"-{n}" for n in dict.fromkeys(
                meta["shirts"][e["receiver"]] for e in pair if e["kind"] == "pass"
            ))
            root = out / (path + suffix)
        worlds, noise = sweep(model, request, history[-1], pair)
        pick, preferred, valid = select_draw(worlds, meta, paired, draw)
        reports.append(dict(path=path, meta=meta, root=root, request=end_request, worlds=worlds,
                            noise=noise, chosen=pick, preferred=preferred, scorable=valid))

    if len(reports) > 1 and draw is None:
        chosen = common_draw(reports)
        for report in reports:
            report["chosen"] = chosen
    entries = []
    for report in reports:
        folder, planned = export(model, history, profile, ids, out.name, workers, paired, **report)
        if intervention:
            meta = report["meta"]
            title = " → ".join(meta[key]["label"] for key in ("start_event", "end_event"))
            entries.append((title, folder, planned))
    if intervention == "all":
        mode = "paired" if paired else "fixed"
        file = out / f"comparisons-{receiver}-{alternative}-{draw or 'auto'}-{mode}.html"
        bundle(file, entries)
        print("Event explorer", file)


def export(model, history, profile, ids, generator, workers, paired, *,
           root, request, path, worlds, meta, noise, chosen, preferred, scorable):
    tracks = worlds[chosen - 1].astype(float)
    z = noise[chosen - 1 : chosen]
    folder = root / f"draw-{chosen}-{'paired' if paired else 'fixed'}"
    if path and chosen not in scorable:
        # Never pair a new unsupported forecast with an older successful plan.
        folder = folder.with_name(folder.name + "-unplanned")
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        folder / "forecasts.npz",
        xy=worlds,
        noise=noise.cpu().numpy(),
        **{("level" if path else "action"): np.arange(9) / 8},
        ids=ids,
    )
    summary = dict(
        generator=generator,
        match=MID,
        frame=T,
        seed=SEED,
        draw=chosen,
        display_candidates=preferred,
        scorable_draws=scorable,
        support_frames=[support(y, meta["actor"]) for y in tracks],
    )

    if path:
        summary.update(intervention=path, start_event=meta["start_event"],
                       end_event=meta["end_event"], shirts=meta["shirts"])
        levels = list(level_scores(tracks, history[-7:-1], profile, meta))
        write_csv(folder / "levels.csv", levels)

    def react(offsets):
        delta = model.react(request, z, meta["defender"], z.new_tensor(offsets))
        return delta.cpu().numpy().astype(float)

    scenes = None
    if chosen in scorable:
        end = 20 if path else pass_end(tracks[-1], meta["actor"], paired)
        summary["seconds"] = end / 10
        controls = [c for c in CONTROLS if c[0] <= end - 4]
        result, trials, weights, scenes = search(
            tracks[-1, : end + 1],
            history[-7:-1],
            profile,
            meta,
            react if paired else None,
            workers,
            controls,
        )
        if path:
            np.testing.assert_allclose(levels[-1]["mean_gap_2s"], result["baseline"], atol=1e-8)
        summary.update(result)
        write_csv(folder / "trials.csv", trials)
        if weights:
            write_csv(folder / "weights.csv", weights)
        np.savez_compressed(folder / "plans.npz", **scenes)
    else:
        summary["skipped"] = exclusion(tracks[-1, :21], meta)
        print("No valid reference for this draw. Search skipped.")
    viewer = write_event_viewers if path else write_viewers
    viewer(folder, tracks, history[-7:-1], profile, meta, scenes, summary)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Analysis", folder, summary)
    return folder, scenes is not None
