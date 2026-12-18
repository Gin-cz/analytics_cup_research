"""Generate the carry-to-pass sweep and search defensive runs for one match frame."""

import json

import numpy as np
import torch

from .data import ACTOR_ID, DEFENDER_ID, FUTURE, MID, PITCH, RECEIVER_ID, T
from .generators import Condition
from .ownership import owners
from .planner import CONTROLS, exclusion, search, support
from .train import write_csv
from .viewer import write_viewers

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


def sweep(model, request, origin):
    """Nine action settings share exactly one latent draw in each group."""
    device = request.history.device
    count = 1 if model.noise_shape == (0,) else 32
    rng = torch.Generator(device=device).manual_seed(SEED)
    noise = model.noise(count, rng)
    levels = torch.arange(9, device=device) / 8
    inputs = request.repeat(count * 9)._replace(action=levels.repeat(count))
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
        end = pass_end(group[-1], meta["actor"], paired)
        if end < 10 or exclusion(group[-1, : end + 1].astype(float), meta):
            continue
        scorable.append(i)
        on_pitch = ((group >= 0) & (group <= PITCH)).all()
        if on_pitch and (owners(group[0])[10:26] == meta["actor"]).all():
            preferred.append(i)
    index = draw or (preferred or scorable or [1])[0]
    return index, preferred, scorable


@torch.no_grad()
def analyze(model, cache, out, device, workers=1, draw=None, fixed_only=False):
    model.eval()
    request, history, profile, meta, ids = load_case(cache, device)
    worlds, noise = sweep(model, request, history[-1])
    paired = not fixed_only and callable(model.react)
    chosen, preferred, scorable = select_draw(worlds, meta, paired, draw)
    tracks = worlds[chosen - 1].astype(float)
    z = noise[chosen - 1 : chosen]
    folder = out / f"draw-{chosen}-{'paired' if paired else 'fixed'}"
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        folder / "forecasts.npz",
        xy=worlds,
        noise=noise.cpu().numpy(),
        action=np.arange(9) / 8,
        ids=ids,
    )
    summary = dict(
        generator=out.name,
        match=MID,
        frame=T,
        seed=SEED,
        draw=chosen,
        display_candidates=preferred,
        scorable_draws=scorable,
        support_frames=[support(y, meta["actor"]) for y in tracks],
    )

    def react(offsets):
        delta = model.react(request, z, meta["defender"], z.new_tensor(offsets))
        return delta.cpu().numpy().astype(float)

    scenes = None
    if chosen in scorable:
        end = pass_end(tracks[-1], meta["actor"], paired)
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
        summary.update(result)
        write_csv(folder / "trials.csv", trials)
        if weights:
            write_csv(folder / "weights.csv", weights)
        np.savez_compressed(folder / "plans.npz", **scenes)
    else:
        summary["skipped"] = exclusion(tracks[-1, :21], meta)
        print("No valid reference pass for this draw. Search skipped.")
    write_viewers(folder, tracks, history[-7:-1], profile, meta, scenes, summary)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Analysis", folder, summary)
