"""Read only the 20 Cup matches and preserve native player identities and detection masks."""

import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

# SkillCorner × PySport Analytics Cup football, 2024/25 A-League.
# Keep complete matches disjoint, including for calibration and early stopping.
TRAIN = [
    "1874553",
    "1899585",
    "1927964",
    "1953632",
    "1959846",
    "1986691",
    "1996436",
    "2006229",
    "2006363",
    "2007448",
    "2007721",
    "2010085",
    "2011166",
    "2013725",
    "2015213",
    "2017461",
]
DEV = ["1886347", "1996435", "2016236"]
TEST = ["1925299"]
MID = TEST[0]
T = 44257
PITCH = np.array([105.0, 68.0])
HISTORY = 108
FUTURE = 64
ACTOR_ID = 795533
RECEIVER_ID = 11897
DEFENDER_ID = 560983
RELEASE_FRAMES = (5, 10, 15)


def paths(raw, mid):
    for suffix in ("match.json", "dynamic_events.csv", "tracking_extrapolated.jsonl"):
        path = raw / mid / f"{mid}_{suffix}"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Pass --matches pointing to the Cup data/matches directory."
            )
        yield path


def meta_for(raw):
    meta = json.loads(raw.read_bytes())
    team = {p["id"]: p for p in meta["players"]}
    scale = PITCH / np.array([meta["pitch_length"], meta["pitch_width"]])
    return team, scale


def profiles(x, vis, period):
    # Speed and acceleration quantiles, with 600 frames of team-level shrinkage.
    ok = np.logical_and.reduce([vis[i : len(x) - 6 + i] for i in range(7)])
    ok &= (period[6:] == period[:-6])[:, None]
    speed = np.linalg.norm(x[3:] - x[:-3], axis=-1) / 0.3
    accel = (speed[3:] - speed[:-3]) / 0.3
    result = np.zeros((x.shape[1], 3))
    for j, (v, mask, q) in enumerate(
        [(speed[3:], ok, 99), (accel, ok & (accel > 0), 95), (-accel, ok & (accel < 0), 95)]
    ):
        base = np.percentile(v[mask], q)
        for i in range(x.shape[1]):
            u = v[mask[:, i], i]
            n = len(u)
            result[i, j] = (base * 600 + (np.percentile(u, q) * n if n else 0)) / (600 + n)
    return result


def tracking(path, players, scale):
    # One storage slot per stable provider ID, including substitutes. Ball uses ID 0.
    slots = {pid: i for i, pid in enumerate(sorted(players))}
    slots[0] = len(slots)
    n = 90000
    xy = np.full((n, len(slots), 2), np.nan)
    direct = np.zeros((n, len(slots)), dtype=bool)
    period = np.zeros(n, dtype=np.int8)
    with path.open("rb") as fp:
        for t, line in enumerate(fp):
            row = json.loads(line)
            if t != row["frame"] or t >= n:
                raise ValueError(f"Unexpected frame at row {t} of {path}")
            period[t] = row["period"] or 0
            for p in row["player_data"]:
                i = slots.get(p["player_id"])
                if i is not None and None not in (p["x"], p["y"]):
                    xy[t, i, 0] = p["x"]
                    xy[t, i, 1] = p["y"]
                    direct[t, i] = p["is_detected"] is True
            p = row["ball_data"]
            if None not in (p["x"], p["y"]):
                xy[t, -1, 0] = p["x"]
                xy[t, -1, 1] = p["y"]
                direct[t, -1] = p["is_detected"] is True
    n = t + 1
    xy = xy[:n]
    xy *= scale
    xy += PITCH / 2
    return slots, xy, direct[:n], period[:n]


def save_case(cache, players, slots, x, direct, period, *, with_events=False):
    # The held-out example stores history only. The pass and recipient are requested inputs.
    team = players[ACTOR_ID]["team_id"]
    present = [pid for pid, k in slots.items() if pid != 0 and np.isfinite(x[T, k]).all()]
    ids = sorted(present, key=lambda pid: (players[pid]["team_id"] != team, pid)) + [0]
    if len(ids) != 23 or [ids[i] for i in (8, 0, 16)] != [ACTOR_ID, RECEIVER_ID, DEFENDER_ID]:
        raise ValueError("Unexpected lineup at the reference frame")
    order = [slots[i] for i in ids]
    roles = [players[i]["player_role"]["acronym"] for i in ids[:-1]]
    history = slice(T - HISTORY + 1, T + 1)
    pro = profiles(x[:T, order[:-1]], direct[:T, order[:-1]], period[:T])
    if not (np.isfinite(x[history][:, order]).all() and np.isfinite(pro).all() and (pro > 0).all()):
        raise ValueError("Incomplete history or motion profile")
    case = dict(
        x=x[history][:, order],
        detect=direct[history][:, order],
        profile=pro,
        ids=ids,
        gka=roles.index("GK"),
        gkd=roles.index("GK", 11),
    )
    if with_events:
        case["shirts"] = [int(players[i]["number"]) for i in ids[:-1]]
    np.savez_compressed(cache / "case.npz", **case)


def anchors(event, mid, *, with_events=False):
    # Targets and action labels are retrospective annotations only. No success filter.
    with event.open(encoding="utf-8-sig", newline="") as fp:
        for r in csv.DictReader(fp):
            if r["event_type"] != "player_possession" or r["attacking_side"] not in (
                "right_to_left",
                "left_to_right",
            ):
                continue
            if not r["player_id"].isdigit() or not r["team_id"].isdigit():
                continue
            a, b = int(r["frame_start"]), int(r["frame_end"])
            # Carry requires 2 s of continuing possession. Pick one reproducible offset among eligible times.
            if b - a >= 25:
                key = (mid + "|" + r["event_id"]).encode()
                t = (
                    a
                    + 5
                    + int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (b - a - 24)
                )
                assert a + 5 <= t <= b - 20
                yield t, 0, -1, r
            if r["is_player_possession_end_matched"] != "True":
                continue
            if r["end_type"] == "pass" and r["player_targeted_id"].isdigit():
                action, target = 1, int(r["player_targeted_id"])
            elif with_events and r["end_type"] == "shot":
                action, target = 2, -1
            else:
                continue
            # The ball carrier must already have controlled the ball for >= 0.5 s.
            # All offsets from the same possession stay together in its match split.
            for ahead in (RELEASE_FRAMES if with_events else (10,)):
                if b - ahead >= a + 5:
                    yield b - ahead, action, target, r


def one(mid, raw, cache, *, with_events=False):
    match, events, track = paths(raw, mid)
    players, scale = meta_for(match)
    slots, x, direct, period = tracking(track, players, scale)
    if mid == MID:
        save_case(cache, players, slots, x, direct, period, with_events=with_events)
    available = np.isfinite(x).all(-1)
    anchors_seen = 0
    reasons = Counter()
    rows = []
    for t, act, recv, r in anchors(events, mid, with_events=with_events):
        anchors_seen += 1
        start = t - HISTORY + 1
        stop = t + FUTURE + 1
        per = int(r["period"])
        if start < 0 or stop > len(period) or per <= 0 or np.any(period[start:stop] != per):
            reasons["incomplete_period"] += 1
            continue
        team = int(r["team_id"])
        actor = int(r["player_id"])
        ids = [pid for pid, i in slots.items() if pid and available[t, i]]
        primary = [pid for pid in ids if players[pid]["team_id"] == team]
        if len(ids) != 22 or len(primary) != 11:
            reasons["lineup"] += 1
            continue
        if actor not in primary or (act == 1 and (recv not in primary or recv == actor)):
            reasons["actor_or_target"] += 1
            continue
        ids = primary + [pid for pid in ids if players[pid]["team_id"] != team] + [0]
        columns = [slots[pid] for pid in ids]
        if not available[start:stop][:, columns].all():
            reasons["missing_coordinates"] += 1
            continue
        goal = 0 if r["attacking_side"] == "right_to_left" else 105
        ahead = int(r["frame_end"]) - t
        assert ahead in RELEASE_FRAMES if act else ahead >= 20
        rows.append(
            dict(
                x=x[start:stop][:, columns].astype(np.float32),
                detect=direct[start:stop][:, columns],
                ids=ids,
                frame=t,
                actor=ids.index(actor),
                target=ids.index(recv) if act == 1 else -1,
                action=act,
                goal=goal,
                period=per,
                event=r["event_id"],
            )
        )
        if with_events:
            rows[-1]["release"] = ahead if act else 0
    if not rows or len(rows) + sum(reasons.values()) != anchors_seen:
        raise ValueError(f"No usable windows or inconsistent event count in {mid}")
    pack = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    assert pack["x"].shape == (len(rows), 172, 23, 2)
    assert pack["detect"].shape == (len(rows), 172, 23)
    actions = set(pack["action"])
    assert np.isfinite(pack["x"]).all() and {0, 1} <= actions <= ({0, 1, 2} if with_events else {0, 1})
    assert (pack["actor"] < 11).all() and np.array_equal(pack["target"] == -1, pack["action"] != 1)
    assert all(len(set(ids)) == 23 and ids[-1] == 0 for ids in pack["ids"])
    if mid == MID:
        (k,) = np.flatnonzero((pack["frame"] == T) & (pack["action"] == 1))
        assert pack["actor"][k] == 8 and pack["target"][k] == 0
        with np.load(cache / "case.npz") as c:
            assert np.array_equal(pack["ids"][k], c["ids"])
            assert np.array_equal(pack["detect"][k, :HISTORY], c["detect"])
            assert np.array_equal(pack["x"][k, :HISTORY], c["x"].astype(np.float32))
    output = cache / (mid + ".npz")
    tmp = output.with_suffix(".part.npz")
    np.savez_compressed(tmp, **pack)
    tmp.replace(output)
    passed = int((pack["action"] == 1).sum())

    print(mid, len(rows), "windows,", passed, "passes, excluded", dict(reasons), flush=True)
    return len(rows)


def _prepare(raw, cache, workers, with_events):
    raw, cache = Path(raw), Path(cache)
    ids = TRAIN + DEV + TEST
    for mid in ids:
        tuple(paths(raw, mid))
        output = cache / f"{mid}.npz"
        if output.is_file():
            with np.load(output, allow_pickle=False) as old:
                if ("release" in old.files) != with_events:
                    raise ValueError("Use separate cache folders for event and carry/pass windows")
    if (cache / "case.npz").is_file():
        with np.load(cache / "case.npz", allow_pickle=False) as old:
            if ("shirts" in old.files) != with_events:
                raise ValueError("Use separate cache folders for event and carry/pass windows")
    cache.mkdir(exist_ok=True, parents=True)
    extract = partial(one, raw=raw, cache=cache, with_events=with_events)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts = list(pool.map(extract, ids))
    print(sum(counts), "windows from", len(counts), "matches")


def prepare(raw, cache, workers=1):
    """Original carry and +1 s pass experiment."""
    _prepare(raw, cache, workers, with_events=False)


def prepare_events(raw, cache, workers=1):
    """Carry (0), pass (1) or shot (2). Release is in 10 Hz frames, zero for carry."""
    _prepare(raw, cache, workers, with_events=True)
    for split, matches in (("train", TRAIN), ("dev", DEV), ("test", TEST)):
        counts = Counter()
        unique = Counter()
        for mid in matches:
            with np.load(Path(cache) / f"{mid}.npz", allow_pickle=False) as z:
                action, release = z["action"], z["release"]
                counts.update(zip(action.tolist(), release.tolist()))
                unique.update(a for a, _ in set(zip(action.tolist(), z["event"].tolist())))
        print(split, "windows by (action, release)", dict(sorted(counts.items())))
        print(split, "distinct possessions by action", dict(sorted(unique.items())))
