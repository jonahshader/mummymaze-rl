"""`experiments/rate_checkpoint.py`: the levels it rates and the numbers it gives."""

from pathlib import Path

import jax
import numpy as np
import pytest

import mummymaze_rust
from experiments.rate_checkpoint import rate
from src.train.dataset import load_bc_dataset, real_levels, solvable
from src.train.ga import compute_policy_win_probs_batched
from src.train.model import make_model

MAZES = Path(__file__).resolve().parent.parent / "mazes"


def test_validation_levels_are_the_solvable_ones() -> None:
  """gs=6: 176 validation levels, of which BFS solves 168."""
  datasets, sources = load_bc_dataset(MAZES)
  levels = real_levels(sources[6], datasets[6].bank.val_indices, MAZES)
  assert len(levels) == 176
  kept = solvable(levels)
  assert len(kept) == 168
  assert all(mummymaze_rust.solve(lev) is not None for lev in kept)


@pytest.mark.parametrize("canonical", [True, False])
def test_rate_counts_an_unwinnable_level_as_zero(canonical: bool) -> None:
  """The mean is over every level given, zeros included, for a canonical
  model and a legacy one, on levels of both movement rules."""
  model = make_model("cnn", jax.random.key(0), canonical=canonical)
  levels = mummymaze_rust.generate_random_solvable(12, grid_size=6, seed=1)
  levels += solvable(mummymaze_rust.parse_file(str(MAZES / "B-3.dat")))[:4]
  assert any(lev.flip for lev in levels) and not all(lev.flip for lev in levels)

  mean, n, n_zero = rate(model, levels, 6)
  log_wps = compute_policy_win_probs_batched(levels, model, 6)
  wps = np.array([10.0**x for x in log_wps])
  assert n == 16
  assert n_zero == int((wps == 0).sum())
  assert mean == pytest.approx(wps.sum() / 16)
  assert 0.0 <= mean <= 1.0
