"""Rate checkpoints on the real levels: mean policy win probability.

For each checkpoint directory, grid size and split, prints the mean win
probability of the checkpoint's policy over the split's real levels that BFS
can solve, the number of those levels, and how many of them read 0. A level
with no solution is left out, since it scores 0 under any policy; a solvable
level the policy cannot win counts as 0. This is the curriculum loop's
validation metric (`curriculum/val_mean_win_prob`), computed the same way,
by `compute_policy_win_probs_batched`.

A checkpoint is loaded as what its file says it is: a `CanonicalPolicy`, or
a legacy 10-channel network (`src/train/checkpoint.py`).

Recorded ratings: docs/CURRICULUM_TRAINING.md.

Usage:
  uv run python -m experiments.rate_checkpoint checkpoints/resnet-attn-width4/epoch050
  uv run python -m experiments.rate_checkpoint CKPT [CKPT ...] \\
      --grid-sizes 6 8 10 --split both
"""

import argparse
from pathlib import Path

import numpy as np

import mummymaze_rust
from src.train.checkpoint import load_model_weights
from src.train.dataset import (
  load_bc_dataset,
  real_levels,
  restrict_grid_sizes,
  solvable,
)
from src.train.ga import compute_policy_win_probs_batched

# Levels per call of the batched evaluation: bounds the states held at once
# on the larger grid sizes, and is a power of 2, so the stacked level data
# keeps one shape and the forward compiles once per grid size.
LEVELS_PER_CALL = 256


def rate(
  model: object, levels: list[mummymaze_rust.Level], grid_size: int
) -> tuple[float, int, int]:
  """(mean win probability, levels, levels reading 0) of `model` over `levels`."""
  win_probs: list[float] = []
  for start in range(0, len(levels), LEVELS_PER_CALL):
    chunk = levels[start : start + LEVELS_PER_CALL]
    log_wps = compute_policy_win_probs_batched(chunk, model, grid_size)
    win_probs += [10.0**lwp for lwp in log_wps]  # 10 ** -inf is 0
  wp = np.asarray(win_probs)
  return float(wp.mean()) if len(wp) else float("nan"), len(wp), int((wp == 0).sum())


def main() -> None:
  parser = argparse.ArgumentParser(
    description="Mean policy win probability of checkpoints on the real levels"
  )
  parser.add_argument("checkpoints", type=Path, nargs="+", help="Checkpoint dirs")
  parser.add_argument("--grid-sizes", type=int, nargs="+", default=[6])
  parser.add_argument("--split", choices=["val", "train", "both"], default="val")
  parser.add_argument("--maze-dir", type=Path, default=Path("mazes"))
  parser.add_argument(
    "--arch", type=str, default=None, help="Override the checkpoint's architecture"
  )
  args = parser.parse_args()

  datasets, sources = load_bc_dataset(args.maze_dir)
  datasets = restrict_grid_sizes(datasets, args.grid_sizes)
  splits = ["train", "val"] if args.split == "both" else [args.split]

  # (grid size, split) -> the split's solvable levels, and how many were left out
  rated: dict[tuple[int, str], tuple[list[mummymaze_rust.Level], int]] = {}
  for gs, ds in datasets.items():
    for split in splits:
      indices = ds.bank.val_indices if split == "val" else ds.bank.train_indices
      levels = real_levels(sources[gs], indices, args.maze_dir)
      kept = solvable(levels)
      rated[gs, split] = (kept, len(levels) - len(kept))

  for path in args.checkpoints:
    model = load_model_weights(path, arch=args.arch)
    for (gs, split), (levels, n_unsolvable) in rated.items():
      mean, n, n_zero = rate(model, levels, gs)
      print(
        f"{path} gs={gs} {split}: mean win prob {mean:.3f} over {n} solvable "
        f"levels ({n_unsolvable} unsolvable left out), {n_zero} reading 0",
        flush=True,
      )


if __name__ == "__main__":
  main()
