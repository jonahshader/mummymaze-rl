"""Tests for random solvable level generation."""

import mummymaze_rust

from src.train.curriculum_loop import round_seeds
from src.train.seeds import derive_seed


def test_generate_random_solvable_basic():
  """Generate levels and verify they are all BFS-solvable."""
  levels = mummymaze_rust.generate_random_solvable(20, grid_size=6, seed=123)
  assert len(levels) == 20
  for lev in levels:
    sol = mummymaze_rust.solve(lev)
    assert sol is not None, "Generated level should be solvable"
    assert sol > 0, "Solution should require at least 1 move"


def test_generate_random_solvable_grid_sizes():
  """Verify generation works for all three grid sizes."""
  for gs in [6, 8, 10]:
    levels = mummymaze_rust.generate_random_solvable(5, grid_size=gs, seed=42)
    assert len(levels) == 5
    for lev in levels:
      d = lev.to_dict()
      assert d["grid_size"] == gs
      assert mummymaze_rust.solve(lev) is not None


def test_generate_random_solvable_deterministic():
  """Same seed should produce identical levels."""
  a = mummymaze_rust.generate_random_solvable(5, grid_size=6, seed=99)
  b = mummymaze_rust.generate_random_solvable(5, grid_size=6, seed=99)
  for la, lb in zip(a, b):
    assert la.fingerprint() == lb.fingerprint()


def test_generate_random_solvable_entity_probs():
  """With high entity probs, most levels should have extras."""
  levels = mummymaze_rust.generate_random_solvable(
    50,
    grid_size=8,
    seed=0,
    mummy2_prob=0.9,
    scorpion_prob=0.9,
    trap1_prob=0.9,
    gate_prob=0.9,
  )
  assert len(levels) == 50

  n_mummy2 = sum(1 for lev in levels if lev.to_dict()["mummy2"] is not None)
  n_scorpion = sum(1 for lev in levels if lev.to_dict()["scorpion"] is not None)
  n_gate = sum(1 for lev in levels if lev.to_dict()["gate"] is not None)
  n_traps = sum(1 for lev in levels if len(lev.to_dict()["traps"]) > 0)

  # With 90% probs, at least some should have each entity type
  assert n_mummy2 > 10, f"Expected many mummy2s, got {n_mummy2}/50"
  assert n_scorpion > 10, f"Expected many scorpions, got {n_scorpion}/50"
  assert n_gate > 5, f"Expected some gates, got {n_gate}/50"
  assert n_traps > 10, f"Expected many traps, got {n_traps}/50"


def test_generate_random_solvable_no_extras():
  """With zero entity probs, levels should only have player + mummy1."""
  levels = mummymaze_rust.generate_random_solvable(
    20,
    grid_size=6,
    seed=0,
    mummy2_prob=0.0,
    scorpion_prob=0.0,
    trap1_prob=0.0,
    gate_prob=0.0,
  )
  assert len(levels) == 20

  for lev in levels:
    d = lev.to_dict()
    assert d["mummy2"] is None
    assert d["scorpion"] is None
    assert d["gate"] is None
    assert len(d["traps"]) == 0


def test_generate_random_solvable_default_priors_follow_grid_size():
  """Omitted probabilities take the real levels' rates for the grid size.

  The real rates are in `RandomLevelConfig::for_grid_size` (random_level.rs);
  gs=6 has a gate in 0.424 of levels and red mummies in 0.264, gs=10 a
  scorpion in 0.373.
  """
  gs6 = mummymaze_rust.generate_random_solvable(1000, grid_size=6, seed=5)
  n_gate = sum(lev.has_gate for lev in gs6)
  n_red = sum(lev.flip for lev in gs6)
  assert abs(n_gate / 1000 - 0.424) < 0.06, n_gate
  assert abs(n_red / 1000 - 0.264) < 0.06, n_red

  gs10 = mummymaze_rust.generate_random_solvable(500, grid_size=10, seed=5)
  n_scorpion = sum(lev.to_dict()["scorpion"] is not None for lev in gs10)
  assert abs(n_scorpion / 500 - 0.373) < 0.08, n_scorpion


def test_generate_random_solvable_none_means_default():
  """Passing None for a probability is the same as omitting it."""
  a = mummymaze_rust.generate_random_solvable(5, grid_size=8, seed=3)
  b = mummymaze_rust.generate_random_solvable(
    5, grid_size=8, seed=3, mummy2_prob=None, gate_prob=None
  )
  assert [x.fingerprint() for x in a] == [x.fingerprint() for x in b]


def test_mutate_gate_and_flip_weights():
  """w_add_gate, w_remove_gate and w_flip each select their operator."""
  zero = dict(
    w_wall=0.0,
    w_move_entity=0.0,
    w_move_player=0.0,
    w_add_entity=0.0,
    w_remove_entity=0.0,
    w_move_exit=0.0,
    w_move_gate=0.0,
    w_add_gate=0.0,
    w_remove_gate=0.0,
    w_flip=0.0,
    extra_wall_prob=0.0,
  )
  levels = mummymaze_rust.generate_random_solvable(20, grid_size=6, seed=11)
  flipped = mummymaze_rust.mutate_batch(levels, 0, **{**zero, "w_flip": 1.0})
  assert [x.flip for x in flipped] == [not x.flip for x in levels]
  added = mummymaze_rust.mutate_batch(levels, 0, **{**zero, "w_add_gate": 1.0})
  assert all(x.has_gate for x in added)
  removed = mummymaze_rust.mutate_batch(levels, 0, **{**zero, "w_remove_gate": 1.0})
  assert not any(x.has_gate for x in removed)


def test_rounds_and_adjacent_run_seeds_share_no_random_level():
  """Each round of a run, and each run, draws its own random levels.

  With `seed + round` for the batch and `seed + i` for its level i, two
  consecutive rounds, or one round of two adjacent run seeds, shared 1,023
  of 1,024 levels.
  """
  n = 1024
  batches = {
    (seed, round_idx): {
      lev.fingerprint()
      for lev in mummymaze_rust.generate_random_solvable(
        n, grid_size=6, seed=round_seeds(seed, round_idx)[0]
      )
    }
    for seed in (0, 1)
    for round_idx in (None, 0, 1, 2)
  }

  keys = list(batches)
  for i, a in enumerate(keys):
    assert len(batches[a]) > n - 8, f"{a} repeats levels within its batch"
    for b in keys[i + 1 :]:
      assert not batches[a] & batches[b], f"{a} and {b} share a level"


def test_derived_seeds_are_distinct_and_repeatable():
  """No two of a run's rounds and GA runs, nor of two runs', get one seed."""
  seeds = [
    s
    for seed in range(4)
    for round_idx in (None, *range(64))
    for s in (
      *round_seeds(seed, round_idx),
      *(derive_seed(round_seeds(seed, round_idx)[1], "ga_run", r) for r in range(64)),
    )
  ]
  assert len(set(seeds)) == len(seeds)
  assert all(0 <= s < 2**63 for s in seeds)
  assert round_seeds(3, 5) == round_seeds(3, 5)
  # What `seed + round` gave the same seed to
  assert round_seeds(0, 1) != round_seeds(1, 0)
