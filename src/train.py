"""Match-disjoint fitting and factual, action-conditional forecast errors."""

import csv
import math

import numpy as np
import torch

from .data import DEV, FUTURE, HISTORY, PITCH, TEST, TRAIN
from .generators import ALL_MODELS, EVENT_MODELS, Condition
from .generators.attack import labelled
from .generators.base import velocity


def load_matches(cache, ids, device, events=False):
    keys = ("x", "detect", "action", "actor", "target", "goal")
    if events:
        keys += ("release",)
    values = {key: [] for key in keys}
    for mid in ids:
        with np.load(cache / f"{mid}.npz", allow_pickle=False) as raw:
            if ("release" in raw) != events:
                raise ValueError("Wrong data schema. Rebuild the cache for this generator.")
            for key in keys:
                values[key].append(raw[key])
    data = {
        key: torch.as_tensor(np.concatenate(items), device=device) for key, items in values.items()
    }
    x = data["x"]
    x -= x.new_tensor(PITCH / 2)
    x[..., 0] *= torch.where(data["goal"] == 0, 1.0, -1.0)[:, None, None]
    action, receiver = data["action"], data["target"]
    legal = (action >= 0) & (action <= (2 if events else 1))
    outlet = (receiver >= 0) & (receiver < 11) & (receiver != data["actor"])
    legal &= torch.where(action == 1, outlet, receiver == -1)
    if events:
        t = data["release"]
        legal &= torch.where(action == 0, t == 0, (t == 5) | (t == 10) | (t == 15))
    if not x.isfinite().all() or not legal.all():
        raise ValueError("Invalid coordinates or receiver labels")
    return data


def batches(data, size, augment=False):
    n = len(data["x"])
    device = data["x"].device
    indices = torch.randperm(n, device=device) if augment else torch.arange(n, device=device)
    for i in indices.split(size):
        x = data["x"][i]
        if augment:
            x[..., 1] *= torch.where(torch.rand(len(i), device=device) < 0.5, -1.0, 1.0)[
                :, None, None
            ]
        condition = Condition(
            x[:, :HISTORY],
            data["detect"][i, :HISTORY],
            data["actor"][i],
            data["target"][i],
            data["action"][i].float(),
        )
        if "release" in data:
            condition = labelled(condition, data["release"][i])
        yield condition, x[:, HISTORY:], data["detect"][i, HISTORY:]


def checkpoint(root, name):
    return root / name / "checkpoint.pt"


def read_weights(name, path, device):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved.get("generator", name) != name or saved["train"] != TRAIN or saved["dev"] != DEV:
        raise ValueError(f"Generator or match split mismatch in {path}")
    return saved["model"]


def restore(name, path, device):
    model = ALL_MODELS[name]().to(device)
    model.load_state_dict(read_weights(name, path, device))
    return model.eval()


@torch.no_grad()
def validation_loss(model, data, device):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(73737)
    return sum(float(model.loss(c, y, m, rng)) * len(y) for c, y, m in batches(data, 256)) / len(
        data["x"]
    )


def fit(name, cache, root, device):
    cls = ALL_MODELS[name]
    prior = getattr(cls, "prior_name", "transformer")
    prior_path = checkpoint(root, prior)
    if cls.needs_prior and not prior_path.exists():
        fit(prior, cache, root, device)
    torch.manual_seed(cls.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = cls().to(device)
    if cls.needs_prior:
        model.prior.load_state_dict(read_weights(prior, prior_path, device))
    train = load_matches(cache, TRAIN, device, name in EVENT_MODELS)
    model.calibrate(batches(train, 192))
    path = checkpoint(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)

    def save(epoch, loss):
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                generator=name,
                model=model.state_dict(),
                epoch=epoch,
                seed=cls.seed,
                train=TRAIN,
                dev=DEV,
                loss=loss,
            ),
            tmp,
        )
        tmp.replace(path)
        print("Saved", path, "epoch", epoch)

    if cls.epochs == 0:
        save(0, None)
        return
    dev = load_matches(cache, DEV, device, name in EVENT_MODELS)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cls.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cls.epochs, eta_min=cls.min_lr)
    best = math.inf
    for epoch in range(1, cls.epochs + 1):
        model.train()
        total = 0.0
        for c, y, mask in batches(train, 192, augment=True):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(c, y, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(y)
        sched.step()
        score = validation_loss(model, dev, device)
        if not math.isfinite(score):
            raise ValueError("Non-finite validation loss")
        print(f"{name} {epoch:02d} train {total/len(train['x']):.6f} validation {score:.6f}")
        if score < best:
            best, chosen = score, epoch
            save(epoch, best)
        elif epoch - chosen >= cls.patience:
            break


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


@torch.no_grad()
def evaluate(model, name, cache, out, device):
    """No selection on the held-out match. Only directly detected targets count."""
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    data = load_matches(cache, TEST, device, name in EVENT_MODELS)
    rng = torch.Generator(device=device).manual_seed(74444)
    errors = {}
    count = 8 if model.noise_shape != (0,) else 1
    for inputs, y, _ in batches(data, 48):
        noise = model.noise(count * len(y), rng)
        samples = model.generate(inputs.repeat(count), noise).reshape(len(y), count, FUTURE, 23, 2)
        clock = torch.arange(1, FUTURE + 1, device=device).view(1, -1, 1, 1) * 0.1
        cv = inputs.history[:, -1:] + clock * velocity(inputs.history)[:, None]
        forecasts = {"constant_velocity": cv, name: samples[:, 0]}
        if count > 1:
            forecasts[name + "_mean_8"] = samples.mean(1)
        for label, pred in forecasts.items():
            errors.setdefault(label, []).append((pred - y).norm(dim=-1).cpu().numpy())

    rows = []
    actions = data["action"].cpu().numpy()
    observed = data["detect"][:, HISTORY:].cpu().numpy()
    for label, items in errors.items():
        distance = np.concatenate(items)
        groups = {"all": np.ones(len(actions), bool), "carry": actions == 0, "pass": actions == 1}
        if "release" in data:
            release = data["release"].cpu().numpy()
            groups["shot"] = actions == 2
            for k in ("pass", "shot"):
                for delay in (5, 10, 15):
                    groups[f"{k}_{delay / 10:.1f}s"] = groups[k] & (release == delay)
        for action, sel in groups.items():
            for t in (10, 20, FUTURE):
                row = dict(model=label, action=action, windows=int(sel.sum()), seconds=t / 10)
                for entity, slots in (("player", slice(0, 22)), ("ball", 22)):
                    d = distance[sel, :t, slots]
                    m = observed[sel, :t, slots]
                    row[entity + "_ADE_m"] = float(d[m].mean()) if m.any() else None
                    row[entity + "_FDE_m"] = (
                        float(d[:, -1][m[:, -1]].mean()) if m[:, -1].any() else None
                    )
                    row[entity + "_detections"] = int(m.sum())
                rows.append(row)
    write_csv(out / "evaluation.csv", rows)
    print("Evaluated", len(actions), "held-out windows in", out)
