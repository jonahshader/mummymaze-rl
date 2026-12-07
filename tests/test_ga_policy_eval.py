"""Batched policy evaluation in the GA: agrees with the per-level path, and
its padding changes nothing."""

import jax
import mummymaze_rust
import numpy as np

from src.train.ga import (
  _policy_logits_fn,
  compute_policy_win_probs,
  compute_policy_win_probs_batched,
  run_multi_ga,
)
from src.train.inference import make_obs_and_forward
from src.train.model import make_model

GRID_SIZE = 6


def _levels(n: int) -> list[mummymaze_rust.Level]:
  return mummymaze_rust.generate_random_solvable(n, grid_size=GRID_SIZE, seed=7)


def _win_probs(log_wps: list[float]) -> np.ndarray:
  return 10.0 ** np.array(log_wps)


def test_batched_matches_per_level() -> None:
  """Both paths feed the same states to the same model and the same solver."""
  model = make_model("cnn", jax.random.key(0))
  levels = _levels(48)

  batched = _win_probs(compute_policy_win_probs_batched(levels, model, GRID_SIZE))
  per_level = _win_probs(compute_policy_win_probs(levels, make_obs_and_forward(model)))

  assert batched.shape == (48,)
  np.testing.assert_allclose(batched, per_level, atol=1e-4)


def test_padding_does_not_change_results() -> None:
  """A level's result depends on neither the chunk padding nor the other levels.

  40 and 36 levels both stack to 64 and differ only in the last chunk's tail,
  so the same compiled forward runs and the results are identical. 24 levels
  stack to 32, and a small batch_size splits levels across chunks: each is a
  different compiled forward, so those agree only to float32 round-off.
  """
  model = make_model("cnn", jax.random.key(0))
  levels = _levels(40)

  full = _win_probs(compute_policy_win_probs_batched(levels, model, GRID_SIZE))
  same_shape = compute_policy_win_probs_batched(levels[:36], model, GRID_SIZE)
  other_shape = compute_policy_win_probs_batched(levels[:24], model, GRID_SIZE)
  small_chunks = compute_policy_win_probs_batched(
    levels, model, GRID_SIZE, batch_size=64
  )

  np.testing.assert_array_equal(_win_probs(same_shape), full[:36])
  np.testing.assert_allclose(_win_probs(other_shape), full[:24], atol=1e-4)
  np.testing.assert_allclose(_win_probs(small_chunks), full, atol=1e-3)


def test_forward_compiles_once_per_shape() -> None:
  """Populations of different sizes reuse one compiled forward.

  A generation whose shapes differ from the last recompiles the network,
  which was most of a GA generation before the shapes were fixed.
  """
  model = make_model("cnn", jax.random.key(0))
  levels = _levels(64)
  policy_logits = _policy_logits_fn(GRID_SIZE)

  compute_policy_win_probs_batched(levels, model, GRID_SIZE, batch_size=2048)
  compiled = policy_logits._cache_size()  # ty: ignore[unresolved-attribute]
  for n in (64, 57, 49, 33):
    compute_policy_win_probs_batched(levels[:n], model, GRID_SIZE, batch_size=2048)

  assert policy_logits._cache_size() == compiled  # ty: ignore[unresolved-attribute]


def test_multi_ga_runs_follow_their_own_fitness() -> None:
  """Each run is scored by its own expression, and a returned population
  continues the same runs when passed back as `per_run_seeds`."""
  model = make_model("cnn", jax.random.key(0))
  exprs = ["bfs_moves", "-bfs_moves"]  # no policy term: the model is unused

  first = run_multi_ga(
    2,
    _levels(32),
    model=model,
    grid_size=GRID_SIZE,
    pop_size=8,
    generations=3,
    per_run_fitness_exprs=exprs,
    seed=0,
  )
  longest, shortest = first.best_per_run
  assert longest.fitness == longest.bfs_moves
  assert shortest.fitness == -shortest.bfs_moves
  assert longest.bfs_moves > shortest.bfs_moves
  assert [len(pop) > 0 for pop in first.populations] == [True, True]

  carried = [[ind.level for ind in pop] for pop in first.populations]
  second = run_multi_ga(
    2,
    [],
    model=model,
    grid_size=GRID_SIZE,
    pop_size=8,
    generations=2,
    per_run_fitness_exprs=exprs,
    per_run_seeds=carried,
    seed=1,
  )
  # Elites pass through, so a continued run never does worse than it had.
  assert second.best_per_run[0].bfs_moves >= longest.bfs_moves
  assert second.best_per_run[1].bfs_moves <= shortest.bfs_moves
