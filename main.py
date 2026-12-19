"""Run the Analytics Cup defensive positioning experiment."""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.data import ACTOR_ID, DEV, TEST, TRAIN, prepare, prepare_events
from src.generators import ALL_MODELS, EVENT_MODELS
from src.interventions import PATHS, endpoints
from src.train import checkpoint, evaluate, fit, restore


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "stage",
        nargs="?",
        default="run",
        choices=("run", "prepare", "train", "evaluate", "analyze"),
        help="run reuses existing processed matches and checkpoints. Explicit stages rebuild their outputs",
    )
    parser.add_argument(
        "--matches",
        type=Path,
        default=Path("data/matches"),
        help="SkillCorner Cup folder containing 20 match directories",
    )
    parser.add_argument(
        "--cache", type=Path, help="Processed windows. Defaults to data/processed or data/events_v1"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs"),
        help="Parent directory for per-generator results",
    )
    parser.add_argument(
        "--generator",
        "--model",
        choices=ALL_MODELS,
        help="Defaults to flow_matching, or event_flow with --intervention",
    )
    parser.add_argument(
        "--intervention", choices=(*PATHS, "all"),
        help="Generate a nine-level attack path and plan against its final condition",
    )
    parser.add_argument(
        "--receiver", type=int, default=19, help="Attacking teammate's shirt number"
    )
    parser.add_argument(
        "--alternative", type=int, default=14, help="Second shirt for switch-receiver",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Use compatible weights for evaluation or analysis"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="PyTorch backend")
    parser.add_argument(
        "--workers", type=int, default=2, help="CPU workers for extraction and search"
    )
    parser.add_argument(
        "--draw",
        type=int,
        help="One-based forecast index. By default use the first eligible example",
    )
    parser.add_argument(
        "--fixed-only",
        action="store_true",
        help="Keep all other trajectories unchanged during search",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage in ("prepare", "train") and args.checkpoint:
        parser.error("--checkpoint applies to run, evaluate and analyze")
    torch.set_num_threads(min(2, args.workers))
    name = args.generator or ("event_flow" if args.intervention else "flow_matching")
    events = name in EVENT_MODELS
    if args.intervention and not events:
        parser.error("--intervention requires event_flow or event_transformer")
    if events and args.intervention in (None, "all", "switch-receiver"):
        if args.receiver == args.alternative:
            parser.error("Choose two distinct attacking teammates for --receiver and --alternative")
    if not events and (args.receiver != 19 or args.alternative != 14):
        parser.error("Use --intervention to change a receiver")
    cache = args.cache or Path("data/events_v1" if events else "data/processed")
    files = [cache / f"{mid}.npz" for mid in TRAIN + DEV + TEST] + [cache / "case.npz"]
    if args.stage == "prepare" or (args.stage == "run" and not all(p.is_file() for p in files)):
        extract = prepare_events if events else prepare
        extract(args.matches, cache, args.workers)
    if args.stage == "prepare":
        return
    weights = args.checkpoint or checkpoint(args.output, name)
    if events and args.stage in ("run", "analyze"):
        with np.load(cache / "case.npz") as case:
            if "shirts" not in case:
                parser.error("Prepare an event cache first with --intervention all")
            info = dict(shirts=case["shirts"].tolist(), actor=case["ids"].tolist().index(ACTOR_ID),
                        gka=int(case["gka"]))
        try:
            for path in PATHS if args.intervention in (None, "all") else [args.intervention]:
                endpoints(path, info, args.receiver, args.alternative)
        except ValueError as exc:
            parser.error(str(exc))
    if args.stage == "train" or (
        args.stage == "run" and not args.checkpoint and not weights.exists()
    ):
        fit(name, cache, args.output, args.device)
    if args.stage == "train":
        return
    out = args.output / name
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = restore(name, weights, args.device)
    if args.stage in ("run", "evaluate"):
        evaluate(model, name, cache, out, args.device)
    if args.stage in ("run", "analyze"):
        from src.analysis import analyze

        analyze(
            model, cache, out, args.device, args.workers, args.draw, args.fixed_only,
            intervention=(args.intervention or "all") if events else None,
            receiver=args.receiver, alternative=args.alternative,
        )


if __name__ == "__main__":
    main()
