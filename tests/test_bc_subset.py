"""BC on some grid sizes and on a seeded fraction of the training levels."""

import math
from pathlib import Path

import numpy as np
import pytest

from src.train.dataset import (
  BCDataset,
  epoch_batches,
  load_bc_dataset,
  restrict_grid_sizes,
  subset_train_levels,
)
from src.train.reporter import _BaseStreamReporter
from src.train.session import setup_training

MAZES = Path(__file__).resolve().parent.parent / "mazes"


class _Collect(_BaseStreamReporter):
  """Keeps the events; not a FileReporter, so setup prints nothing."""

  def __init__(self) -> None:
    super().__init__()
    self.events: list[dict] = []

  def _emit(self, msg: dict) -> None:
    self.events.append(msg)

  def check_command(self) -> str | None:
    return None


@pytest.fixture(scope="module")
def full() -> dict[int, BCDataset]:
  return load_bc_dataset(MAZES)[0]


def _levels(ds: BCDataset, mask: object) -> set[int]:
  """Bank indices of the levels with a state under `mask`."""
  return set(np.unique(np.asarray(ds.level_idx)[np.asarray(mask)]).tolist())


def _train_bank(ds: BCDataset) -> set[int]:
  return set(np.asarray(ds.bank.train_indices).tolist())


@pytest.mark.parametrize("fraction", [0.25, 0.5])
def test_subset_keeps_whole_training_levels(
  full: dict[int, BCDataset], fraction: float
) -> None:
  sub = subset_train_levels(full, fraction, subset_seed=0)
  assert sub.keys() == full.keys()
  for gs, ds in sub.items():
    whole = full[gs]
    n_train = len(_train_bank(whole))
    kept = _train_bank(ds)
    # ceil(f * n) of the training split's levels, and only those
    assert len(kept) == math.ceil(fraction * n_train)
    assert kept < _train_bank(whole)
    assert len(np.asarray(ds.bank.train_indices)) == len(kept)

    level_idx = np.asarray(ds.level_idx)
    train_mask = np.asarray(ds.train_mask)
    # Every state of a kept level that was a training state still is, and no
    # state of any other level is: no level is kept in part
    expected = np.asarray(whole.train_mask) & np.isin(level_idx, sorted(kept))
    np.testing.assert_array_equal(train_mask, expected)
    assert _levels(ds, train_mask) <= kept
    for lev in list(_levels(ds, train_mask))[:50]:
      assert train_mask[level_idx == lev].all()

    # Validation is as it was, and shares nothing with training
    np.testing.assert_array_equal(ds.val_mask, whole.val_mask)
    np.testing.assert_array_equal(ds.bank.val_indices, whole.bank.val_indices)
    assert not (train_mask & np.asarray(ds.val_mask)).any()
    assert not kept & set(np.asarray(ds.bank.val_indices).tolist())

    # Nothing else moves: the arrays and the bank's levels are the same
    assert ds.n_states == whole.n_states and ds.n_levels == whole.n_levels
    np.testing.assert_array_equal(ds.state_tuples, whole.state_tuples)
    assert ds.bank.h_walls_base is whole.bank.h_walls_base
    # About the asked share of the states, since levels differ in size
    share = train_mask.sum() / np.asarray(whole.train_mask).sum()
    assert abs(share - fraction) < 0.05, (gs, share)


def test_fractions_are_nested_for_one_seed(full: dict[int, BCDataset]) -> None:
  quarter = subset_train_levels(full, 0.25, subset_seed=3)
  half = subset_train_levels(full, 0.5, subset_seed=3)
  for gs in full:
    assert _train_bank(quarter[gs]) < _train_bank(half[gs]) < _train_bank(full[gs])
    q, h = np.asarray(quarter[gs].train_mask), np.asarray(half[gs].train_mask)
    assert (h[q]).all() and h.sum() > q.sum()


def test_subset_seed_and_grid_size_change_the_draw(full: dict[int, BCDataset]) -> None:
  a = subset_train_levels(full, 0.25, subset_seed=0)
  again = subset_train_levels(full, 0.25, subset_seed=0)
  b = subset_train_levels(full, 0.25, subset_seed=1)
  for gs in full:
    assert _train_bank(a[gs]) == _train_bank(again[gs])
    assert _train_bank(a[gs]) != _train_bank(b[gs])
  # One grid size's draw does not depend on which others are loaded
  alone = subset_train_levels(restrict_grid_sizes(full, [8]), 0.25, subset_seed=0)
  assert _train_bank(alone[8]) == _train_bank(a[8])


def test_whole_fraction_and_bad_fractions(full: dict[int, BCDataset]) -> None:
  assert subset_train_levels(full, 1.0, subset_seed=5) is full
  for bad in (0.0, -0.1, 1.5):
    with pytest.raises(ValueError, match="train_fraction"):
      subset_train_levels(full, bad, subset_seed=0)


def test_restrict_grid_sizes(full: dict[int, BCDataset]) -> None:
  only = restrict_grid_sizes(full, [6])
  assert list(only) == [6] and only[6] is full[6]
  assert list(restrict_grid_sizes(full, [10, 6])) == [6, 10]
  with pytest.raises(ValueError, match="grid size"):
    restrict_grid_sizes(full, [6, 7])


def test_setup_training_on_a_quarter_of_gs6(full: dict[int, BCDataset]) -> None:
  """Only gs=6 is trained on, on a quarter of its training levels and their
  dihedral variants, and the schedule is as long as that dataset."""
  batch_size, epochs = 256, 3
  reporter = _Collect()
  session = setup_training(
    MAZES,
    arch="cnn",
    epochs=epochs,
    batch_size=batch_size,
    grid_sizes=[6],
    train_fraction=0.25,
    subset_seed=0,
    dihedral_augment=True,
    reporter=reporter,
  )
  assert list(session.datasets) == [6] and list(session.sources) == [6]
  ds = session.datasets[6]
  quarter = subset_train_levels(restrict_grid_sizes(full, [6]), 0.25, 0)[6]
  kept = _train_bank(quarter)
  n_real = full[6].n_levels

  # The real part is the quarter; what was added is variants of kept levels
  # only: three for each kept level that has a solution
  train_mask = np.asarray(ds.train_mask)
  np.testing.assert_array_equal(train_mask[: quarter.n_states], quarter.train_mask)
  assert train_mask[quarter.n_states :].all()
  kept_solvable = _levels(quarter, quarter.train_mask)
  assert ds.n_levels - n_real == 3 * len(kept_solvable)
  np.testing.assert_array_equal(ds.val_mask[: quarter.n_states], full[6].val_mask)
  assert not np.asarray(ds.val_mask)[quarter.n_states :].any()
  assert _train_bank(ds) == kept | set(range(n_real, ds.n_levels))

  # About four times the quarter's states, far fewer than the whole split's
  n_train = int(train_mask.sum())
  n_quarter = int(np.asarray(quarter.train_mask).sum())
  assert 3.5 * n_quarter < n_train <= 4 * n_quarter
  assert n_train < 4 * int(np.asarray(full[6].train_mask).sum()) / 3

  # The step count, which sets the cosine schedule's length, is this dataset's
  (init,) = [e for e in reporter.events if e["type"] == "init"]
  steps_per_epoch = epoch_batches(n_train, batch_size)
  assert init["steps_per_epoch"] == steps_per_epoch
  assert init["total_train_states"] == n_train
  whole_steps = epoch_batches(int(np.asarray(full[6].train_mask).sum()), batch_size)
  assert steps_per_epoch < 1.4 * whole_steps  # not the 4x of the whole split
