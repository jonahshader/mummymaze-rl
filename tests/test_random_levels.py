"""Tests for random solvable level generation."""

from pathlib import Path

import jax
import mummymaze_rust
import pytest

from src.env.canonical import require_canonicalizable
from src.train.augment import _level_to_bank_arrays, augment_dataset
from src.train.curriculum_loop import round_seeds
from src.train.dataset import load_bc_dataset
from src.train.ga import (
  compute_policy_win_probs_batched,
  level_to_level_data,
  run_ga,
  run_multi_ga,
)
from src.train.model import make_model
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
  gs=6 has a gate in 0.424 of levels, gs=10 a scorpion in 0.373. No level
  is `flip=True`, though 0.264 of the real gs=6 levels are: the model sees
  those transposed, as `flip=False` levels.
  """
  gs6 = mummymaze_rust.generate_random_solvable(1000, grid_size=6, seed=5)
  n_gate = sum(lev.has_gate for lev in gs6)
  assert abs(n_gate / 1000 - 0.424) < 0.06, n_gate
  assert not any(lev.flip for lev in gs6)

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


def test_random_levels_and_the_ga_make_no_flip_level():
  """500 random gs=6 levels and a short multi-GA hold no `flip=True` level:
  not in what the GA returns, nor in any population on the way."""
  levels = mummymaze_rust.generate_random_solvable(500, grid_size=6, seed=11)
  assert len(levels) == 500
  assert not any(lev.flip for lev in levels)
  assert any(lev.has_gate for lev in levels)

  # Mutation at the default weights, which is what `run_ga` and
  # `run_multi_ga` use: they do not pass `w_flip`.
  mutated = levels
  for step in range(5):
    mutated = mummymaze_rust.mutate_batch(mutated, step)
    assert not any(lev.flip for lev in mutated)

  result = run_multi_ga(
    4,
    levels[:64],
    model=make_model("cnn", jax.random.key(0)),
    grid_size=6,
    pop_size=8,
    generations=3,
    fitness_expr="-abs(log_policy_win_prob - (-0.3))",
    seed=0,
  )
  made = [ind.level for ind in result.best_per_run]
  made += [ind.level for pop in result.populations for ind in pop]
  assert len(result.best_per_run) == 4 and all(result.populations)
  assert not any(lev.flip for lev in made)


def test_a_ga_seeded_with_real_levels_makes_no_flip_level():
  """Real seeds are of both kinds, and crossover between a `flip=True` level
  and one with a gate would make a level that cannot be canonicalized. The
  GAs take a `flip=True` seed as its transpose instead."""
  red = mummymaze_rust.parse_file("mazes/B-3.dat")[:16]
  gated = mummymaze_rust.parse_file("mazes/B-18.dat")[:16]
  assert all(lev.flip and not lev.has_gate for lev in red)
  assert all(lev.has_gate and not lev.flip for lev in gated)
  model = make_model("cnn", jax.random.key(0))
  expr = "-abs(log_policy_win_prob - (-0.3))"

  population, _ = run_ga(
    red + gated,
    model=model,
    grid_size=6,
    pop_size=32,
    generations=4,
    crossover_rate=0.8,
    fitness_expr=expr,
    seed=0,
  )
  assert population and not any(ind.level.flip for ind in population)

  result = run_multi_ga(
    2,
    red + gated,
    model=model,
    grid_size=6,
    pop_size=16,
    generations=4,
    crossover_rate=0.8,
    fitness_expr=expr,
    seed=0,
  )
  made = [ind.level for pop in result.populations for ind in pop]
  assert made and not any(lev.flip for lev in made)
  assert any(lev.has_gate for lev in made)


def test_a_flip_level_with_a_gate_is_refused():
  """Where a level becomes model input or training data, one that cannot be
  canonicalized raises; a red level without a gate and a white one with a
  gate pass."""
  gated = mummymaze_rust.generate_random_solvable(
    1, grid_size=6, seed=2, gate_prob=1.0
  )[0]
  assert gated.has_gate and not gated.flip
  red_gated_dict = gated.to_dict()
  red_gated_dict["flip"] = True
  red_gated = mummymaze_rust.Level.from_dict(red_gated_dict)
  assert red_gated.has_gate and red_gated.flip
  red = mummymaze_rust.generate_random_solvable(
    1, grid_size=6, seed=2, gate_prob=0.0, flip_prob=1.0
  )[0]
  assert red.flip and not red.has_gate

  for fn in (level_to_level_data, _level_to_bank_arrays, require_canonicalizable):
    fn(gated)
    fn(red)
    with pytest.raises(ValueError, match="cannot be canonicalized"):
      fn(red_gated)

  model = make_model("cnn", jax.random.key(0))
  with pytest.raises(ValueError, match="cannot be canonicalized"):
    compute_policy_win_probs_batched([gated, red_gated], model, 6)
  real = load_bc_dataset(Path("mazes"))[0][6]
  with pytest.raises(ValueError, match="cannot be canonicalized"):
    augment_dataset({6: real}, [gated, red_gated])
  assert augment_dataset({6: real}, [gated, red])[6].n_levels == real.n_levels + 2
