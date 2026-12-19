"""Recompute the README comparisons from exported forecasts and run scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import DEFENDER_ID


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run_comparison(root):
    """Transfer the first draw's chosen instruction without optimizing it again."""
    first = root / "draw-6-paired"
    other = root / "draw-25-paired"
    summaries = [json.loads((p / "summary.json").read_text()) for p in (first, other)]
    if not all("winner" in s for s in summaries):
        print("Run comparison unavailable. At least one forecast lacks a valid two-second plan.")
        return
    winner = summaries[0]["winner"]
    weights = rows(first / "weights.csv")
    wins = sum(int(row["winner_index"]) == winner for row in weights)
    print(f"Draw 6 selected instruction {winner} at {wins}/{len(weights)} response weights.")
    for folder, summary in zip((first, other), summaries):
        trial = next(r for r in rows(folder / "trials.csv") if int(r["index"]) == winner)
        if trial["fixed_exclusion"] or trial["response_exclusion"]:
            print(f"Draw {summary['draw']} excludes instruction {winner}.")
            continue
        gap = (float(trial["fixed_gap"]) + float(trial["response_gap"])) / 2
        print(f"Draw {summary['draw']} mean Team Gap at p=0.5: {summary['baseline']:.2f} -> {gap:.2f}")


def shifts(path):
    """Distance between the defender's two endpoint forecasts after two seconds."""
    folder = path / "draw-5-paired"
    if not folder.is_dir():
        # A draw can lack a valid defensive plan and still contain all forecasts.
        folder = path / "draw-5-paired-unplanned"
    with np.load(folder / "forecasts.npz") as data:
        slot = data["ids"].tolist().index(DEFENDER_ID)
        xy = data["xy"][:, :, 20, slot]
        return np.linalg.norm(xy[:, -1] - xy[:, 0], axis=-1), data["noise"]


def report(output):
    flow = output / "flow_matching"
    for row in rows(flow / "evaluation.csv"):
        if row["action"] == "all" and float(row["seconds"]) == 2:
            print(f"{row['model']} ({row['windows']} windows), two-second ADE in metres: "
                  f"players {float(row['player_ADE_m']):.2f}, ball {float(row['ball_ADE_m']):.2f}")
    run_comparison(flow)
    events = output / "event_flow"
    receiver, noise = shifts(events / "switch-receiver-19-14")
    timing, other_noise = shifts(events / "pass-timing-19")
    if not np.array_equal(noise, other_noise):
        raise ValueError("The event forecasts must use identical noise draws.")
    print(f"Median shift for #21: receiver {np.median(receiver):.2f} m, timing {np.median(timing):.2f} m")
    print(f"Receiver shift exceeds timing shift in {(receiver > timing).sum()}/{len(receiver)} draws.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        report(args.output)
    except FileNotFoundError as error:
        parser.error(f"Missing {error.filename}. Run the three main.py commands in README.md first.")
