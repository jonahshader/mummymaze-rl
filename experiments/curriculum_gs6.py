"""Curriculum training experiment — grid size 6.

A command-line wrapper over `src/train/curriculum_loop.py`, which holds the
loop; the viewer's Curriculum tab runs the same function through the
WebSocket server. Its flags are the function's keyword arguments.

Design, and the commands and results of past runs: docs/CURRICULUM_TRAINING.md

Usage:
  uv run python -m experiments.curriculum_gs6
  uv run python -m experiments.curriculum_gs6 --seed 42 --n-rounds 5
"""

import argparse
import json
from pathlib import Path

from src.train.curriculum_loop import curriculum_loop


def main() -> None:
  parser = argparse.ArgumentParser(description="Curriculum training on gs=6")
  parser.add_argument("--maze-dir", type=Path, default=Path("mazes"))
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--n-rounds", type=int, default=10)
  parser.add_argument("--epochs-per-eval", type=int, default=1)
  parser.add_argument("--win-prob-threshold", type=float, default=0.80)
  parser.add_argument("--max-epochs-per-round", type=int, default=20)
  parser.add_argument(
    "--target-log-wp",
    type=float,
    default=-1.0,
    help="Target log10(policy_win_prob) for GA fitness",
  )
  parser.add_argument("--n-random-levels", type=int, default=100)
  parser.add_argument("--ga-generations", type=int, default=50)
  parser.add_argument("--ga-pop-size", type=int, default=64, help="Per-run pop size")
  parser.add_argument("--n-ga-runs", type=int, default=32)
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--arch", type=str, default="cnn")
  parser.add_argument("--hparams", type=str, default=None, help="JSON hparams dict")
  parser.add_argument(
    "--checkpoint", type=Path, default=None, help="Resume from checkpoint"
  )
  parser.add_argument("--checkpoint-dir", type=Path, default=None)
  parser.add_argument("--wandb-project", type=str, default=None)
  args = parser.parse_args()

  curriculum_loop(
    args.maze_dir,
    seed=args.seed,
    n_rounds=args.n_rounds,
    epochs_per_eval=args.epochs_per_eval,
    win_prob_threshold=args.win_prob_threshold,
    max_epochs_per_round=args.max_epochs_per_round,
    target_log_wp=args.target_log_wp,
    n_random_levels=args.n_random_levels,
    ga_generations=args.ga_generations,
    ga_pop_size=args.ga_pop_size,
    n_ga_runs=args.n_ga_runs,
    batch_size=args.batch_size,
    lr=args.lr,
    arch=args.arch,
    hparams=json.loads(args.hparams) if args.hparams else None,
    checkpoint=args.checkpoint,
    checkpoint_dir=args.checkpoint_dir,
    wandb_project=args.wandb_project,
  )


if __name__ == "__main__":
  main()
