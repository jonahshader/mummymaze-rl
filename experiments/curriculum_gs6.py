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
  parser.add_argument("--n-rounds", type=int, default=200)
  parser.add_argument("--epochs-per-eval", type=int, default=1)
  parser.add_argument("--win-prob-threshold", type=float, default=0.75)
  parser.add_argument("--max-epochs-per-round", type=int, default=50)
  parser.add_argument(
    "--target-log-wp",
    type=float,
    default=-0.3,
    help="Target log10(policy_win_prob) for GA fitness",
  )
  parser.add_argument("--n-random-levels", type=int, default=1024)
  parser.add_argument("--ga-generations", type=int, default=20)
  parser.add_argument("--ga-pop-size", type=int, default=16, help="Per-run pop size")
  parser.add_argument("--n-ga-runs", type=int, default=64)
  parser.add_argument(
    "--level-source",
    choices=["ga", "real"],
    default="ga",
    help="Where a round's new levels come from: the multi-GA (ga), or, as "
    "the control, --n-ga-runs real training levels not drawn before in the "
    "run, treated from there as GA levels are, with no GA run (real)",
  )
  parser.add_argument(
    "--ga-structure-weight",
    type=float,
    default=1.0,
    help="Weight of a level's distance from a real level's solution length "
    "and state count in the GA fitness; 0 scores on policy win prob alone",
  )
  parser.add_argument(
    "--no-ga-stratified-targets",
    action="store_true",
    help="Draw each GA run's real level independently, not one from each "
    "stratum of the real levels' solution lengths",
  )
  parser.add_argument(
    "--no-ga-carry-over",
    action="store_true",
    help="Start every round's GA from random levels alone",
  )
  parser.add_argument(
    "--ga-min-return-distance",
    type=int,
    default=8,
    help="Wall segments and entity positions by which a GA run's returned "
    "level must differ from every level it returned before; a run with none "
    "returns nothing and restarts from random levels. 0 for no minimum",
  )
  parser.add_argument(
    "--no-ga-restart-empty-runs",
    action="store_true",
    help="A GA run that returns nothing keeps its population into the next "
    "round, instead of restarting from random levels",
  )
  parser.add_argument(
    "--ga-novelty-weight",
    type=float,
    default=0.3,
    help="Fitness penalty, inside a GA run, of a copy of a level the run "
    "returned before, falling linearly to 0 at --ga-min-return-distance. "
    "In decades, as the fitness's other terms. 0 for none",
  )
  parser.add_argument(
    "--holdout-frac",
    type=float,
    default=0.25,
    help="Share of each round's levels held out of training for the threshold",
  )
  parser.add_argument(
    "--real-replay-ratio",
    type=float,
    default=1.0,
    help="Real training states replayed per GA training state; 0 for none",
  )
  parser.add_argument(
    "--epoch-ga-states",
    type=int,
    default=100_000,
    help="GA training states drawn into each epoch from all accumulated so "
    "far (all of them while fewer); 0 trains on every GA state every epoch",
  )
  parser.add_argument(
    "--no-dihedral-augment",
    action="store_true",
    help="Don't train on the GA levels' 180° rotations and mirrors",
  )
  parser.add_argument(
    "--state-weighting",
    choices=["uniform", "lambda"],
    default="uniform",
    help="How much each GA training state counts in the BC loss: the same "
    "(uniform), or by its expected visits under the current policy, the "
    "adjoint of its level's win-probability solve, recomputed every epoch "
    "(lambda)",
  )
  parser.add_argument("--batch-size", type=int, default=2048)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--weight-decay", type=float, default=0.01)
  parser.add_argument("--arch", type=str, default="cnn")
  parser.add_argument(
    "--hparams",
    type=str,
    default=None,
    help="JSON hparams dict. A new model is a CanonicalPolicy unless it has "
    '"canonical": false; with --checkpoint the flag is the checkpoint\'s',
  )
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
    level_source=args.level_source,
    ga_structure_weight=args.ga_structure_weight,
    ga_stratified_targets=not args.no_ga_stratified_targets,
    ga_carry_over=not args.no_ga_carry_over,
    ga_min_return_distance=args.ga_min_return_distance,
    ga_restart_empty_runs=not args.no_ga_restart_empty_runs,
    ga_novelty_weight=args.ga_novelty_weight,
    holdout_frac=args.holdout_frac,
    real_replay_ratio=args.real_replay_ratio,
    epoch_ga_states=args.epoch_ga_states,
    dihedral_augment=not args.no_dihedral_augment,
    state_weighting=args.state_weighting,
    batch_size=args.batch_size,
    lr=args.lr,
    weight_decay=args.weight_decay,
    arch=args.arch,
    hparams=json.loads(args.hparams) if args.hparams else None,
    checkpoint=args.checkpoint,
    checkpoint_dir=args.checkpoint_dir,
    wandb_project=args.wandb_project,
  )


if __name__ == "__main__":
  main()
