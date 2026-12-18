"""Run the Analytics Cup defensive positioning experiment."""

import argparse
from pathlib import Path

import torch

from src.data import DEV, TEST, TRAIN, prepare
from src.generators import GENERATORS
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
        "--cache", type=Path, default=Path("data/processed"), help="Processed match windows"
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
        choices=GENERATORS,
        default="flow_matching",
        help="Joint trajectory generator",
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
    name = args.generator
    cache = args.cache
    files = [cache / f"{mid}.npz" for mid in TRAIN + DEV + TEST] + [cache / "case.npz"]
    if args.stage == "prepare" or (args.stage == "run" and not all(p.is_file() for p in files)):
        prepare(args.matches, cache, args.workers)
    if args.stage == "prepare":
        return
    weights = args.checkpoint or checkpoint(args.output, name)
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

        analyze(model, cache, out, args.device, args.workers, args.draw, args.fixed_only)


if __name__ == "__main__":
    main()
