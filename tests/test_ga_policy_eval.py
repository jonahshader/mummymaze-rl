"""Batched policy evaluation in the GA: agrees with the per-level path, its
padding changes nothing, and the policy is taken over legal actions only."""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import mummymaze_rust
import numpy as np
from jaxtyping import Array, Float

from src.train.dataset import load_bc_dataset, make_batch_obs
from src.train.eval import compute_markov_win_probs, parse_rust_levels

from src.train.ga import (
  _policy_logits_fn,
  compute_policy_win_probs,
  compute_policy_win_probs_batched,
  run_multi_ga,
)
from src.train.inference import make_obs_and_forward
from src.train.legal_actions import (
  legal_action_mask,
  legal_action_masks,
  masked_policy_probs,
)
from src.train.model import make_model
from tests.test_policy_win_prob import priority_walk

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


# A policy that wants north above all, then south, east, west and wait, by
# margins far past what a float32 softmax keeps: wherever north is illegal,
# every legal action's probability underflows to exactly 0. Over the legal
# actions it is `priority_walk` to within e^-20 a step, so a level whose
# walk wins or dies has a win probability of 1 or 0. A walk that loops says
# nothing: the policy leaves the loop in the end, by whichever action leaks.
_PRIORITY_LOGITS = (0.0, -200.0, -220.0, -240.0, -260.0)


class _PriorityModel(eqx.Module):
  """The same logits for every observation."""

  def __call__(self, obs: Float[Array, "C H W"]) -> Float[Array, "5"]:
    return jnp.asarray(_PRIORITY_LOGITS)


def test_masked_policy_probs_renormalizes_over_legal() -> None:
  """Legal actions at -200 beside an illegal one at 0 keep their own ratios."""
  logits = np.array(
    [[0.0, -200.0, -201.0, -200.0, -300.0], [1.0, 2.0, 3.0, 4.0, 5.0]], np.float32
  )
  legal = np.array([[False, True, True, False, True], [False] * 5])

  probs = masked_policy_probs(logits, legal)

  assert probs.dtype == np.float32
  e = np.exp(-1.0)
  np.testing.assert_allclose(probs[0], [0, 1 / (1 + e), e / (1 + e), 0, 0], atol=1e-7)
  np.testing.assert_array_equal(probs[1], np.zeros(5))  # no legal action


def test_legal_action_masks_follow_the_given_state_order() -> None:
  levels = _levels(6)
  graphs = [mummymaze_rust.build_graph(lev) for lev in levels]
  rng = np.random.default_rng(0)
  tuples, expected, offsets = [], [], [0]
  for graph in graphs:
    order = rng.permutation(len(graph["states"]))[: max(1, len(graph["states"]) // 2)]
    states = np.array([[int(x) for x in s] for s in graph["states"]], dtype=np.int32)
    tuples.append(states[order])
    expected.append(legal_action_mask(graph)[order])
    offsets.append(offsets[-1] + len(order))

  got = legal_action_masks(levels, np.concatenate(tuples), offsets)

  np.testing.assert_array_equal(got, np.concatenate(expected))


def test_underflowing_legal_actions_are_not_played_at_random() -> None:
  """Where the model's favourite action is illegal, the policy is its own
  ranking of the legal ones, not Rust's uniform fallback."""
  levels = _levels(200)
  walks = [priority_walk(lev) for lev in levels]
  ends = np.array([w != "LOOP" for w, _ in walks])
  expected = np.array([float(w == "WIN") for w, _ in walks])[ends]
  # The test bites: walks that pass a state with north illegal, of both outcomes
  assert {w for w, north_illegal in walks if north_illegal} >= {"WIN", "DEAD"}

  batched = _win_probs(
    compute_policy_win_probs_batched(levels, _PriorityModel(), GRID_SIZE)
  )
  per_level = _win_probs(
    compute_policy_win_probs(
      levels,
      lambda gs, level_data, env_states: jnp.tile(
        jnp.asarray(_PRIORITY_LOGITS), (env_states.done.shape[0], 1)
      ),
    )
  )

  np.testing.assert_allclose(batched[ends], expected, atol=1e-6)
  np.testing.assert_allclose(per_level[ends], expected, atol=1e-6)


def test_validation_win_probs_match_the_ga_evaluation() -> None:
  """`compute_markov_win_probs` and the GA's evaluation rate a level alike,
  under a policy whose legal actions underflow."""
  datasets, sources = load_bc_dataset(Path("mazes"))
  ds = datasets[GRID_SIZE]
  model = _PriorityModel()

  _, updates = compute_markov_win_probs(
    model,
    {GRID_SIZE: ds},
    sources,
    Path("mazes"),
    4096,
    {GRID_SIZE: jax.jit(lambda t, li: make_batch_obs(GRID_SIZE, ds.bank, t, li))},
  )
  by_level = updates[GRID_SIZE]
  level_idx = sorted(by_level)
  levels = parse_rust_levels(Path("mazes"), [sources[GRID_SIZE][i] for i in level_idx])
  ga = _win_probs(compute_policy_win_probs_batched(levels, model, GRID_SIZE))

  assert len(level_idx) > 100
  validation = [float(by_level[i]["agent_win_prob"]) for i in level_idx]  # ty: ignore[invalid-argument-type]
  np.testing.assert_allclose(validation, ga, atol=1e-5)
  walks = [priority_walk(lev)[0] for lev in levels]
  ends = np.array([w != "LOOP" for w in walks])
  expected = np.array([float(w == "WIN") for w in walks])
  assert ends.sum() > 50
  np.testing.assert_allclose(ga[ends], expected[ends], atol=1e-6)
