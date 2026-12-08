"""BC state weights from λ, the adjoint of a level's win-probability solve.

Under a policy, a level's win probability is V[start], where V solves
V = b + P V over the level's winnable states. The adjoint λ solves
λ = e_start + Pᵀ λ: λ[s] is the expected number of visits to s in an episode
from the start, and dV[start]/dπ(a|s) = λ[s] · V(next state), so a state the
policy seldom passes through barely moves the level's win probability
whatever it plays there. Weighting each state's BC loss by λ spends the loss
where the win probability is decided.

Alignment: `mummymaze_rust.solve_v_and_adjoint_batch` builds each level's
graph and Markov chain itself, over the level's winnable states, and returns
λ in the order of the state tuples it is given, with the policy at each
state read from the probabilities given beside it. A BC dataset's states for
a level are exactly its winnable states (`best_actions_for_levels` keeps the
states with a distance to a win), so passing a level's own dataset rows gives
λ for those rows with no lookup on this side, and the policy is evaluated on
the same states the loss is. `tests/test_curriculum_loop.py` checks that the
two state sets are equal and that each weight belongs to its row's tuple.

`experiments/bc_vs_direct.py` holds the earlier λ-weighted BC arm, whose
normalization `normalize_lambda` repeats.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import mummymaze_rust
import numpy as np
from jaxtyping import Array, Float
from src.train.dataset import BCDataset, make_batch_obs
from src.train.legal_actions import legal_action_masks, masked_policy_probs

# States per forward chunk. Every chunk has this size, the last one padded,
# so the forward compiles once.
_CHUNK = 4096


def normalize_lambda(raw: np.ndarray) -> np.ndarray:
  """λ to weights: clip at the 99th percentile, floor at 1% of it, unit mean.

  The floor keeps every state in the loss, and its target positive, so a
  weighted target still marks the same actions as optimal.
  """
  w = np.maximum(raw, 0.0)
  p99 = np.percentile(w[w > 0], 99) if np.any(w > 0) else 1.0
  w = np.clip(w, 0.01 * p99, p99)
  return (w / w.mean()).astype(np.float32)


# Expected visits beyond this are a solve that broke down, not a count.
_MAX_LAMBDA = 1e9


def uniform_where_unsolved(
  lam: np.ndarray, offsets: list[int]
) -> tuple[np.ndarray, int]:
  """Replace the λ of levels whose adjoint solve broke down with 1 per state.

  Where the policy all but never leaves a loop of states (its probability of
  the move out underflows to 0 in float32), the expected visits there are
  astronomically large or infinite, and the solve returns huge values of
  either sign: seen on 2 of 272 GA levels under the starting checkpoint, with
  sums near -1e17 and -1e27. Such a level's λ says nothing about which of its
  states matter, so its states are weighted alike. Returns the repaired λ and
  the number of levels replaced.
  """
  lam = lam.copy()
  n_unsolved = 0
  for start, end in zip(offsets[:-1], offsets[1:], strict=True):
    level = lam[start:end]
    if level.size and (
      not np.all(np.isfinite(level)) or level.min() < -1e-6 or level.max() > _MAX_LAMBDA
    ):
      lam[start:end] = 1.0
      n_unsolved += 1
  return lam, n_unsolved


@functools.cache
def _forward_fn() -> Callable[..., Any]:
  """Jitted policy logits for a chunk of observations."""

  @eqx.filter_jit
  def forward(model: eqx.Module, obs: Float[Array, "B 10 H W"]) -> Float[Array, "B 5"]:
    return jax.vmap(model)(obs)

  return forward


class LevelLambdas:
  """The GA levels of a growing BC dataset, and their states' λ weights.

  Holds what depends only on the levels, across epochs and rounds: each
  level's Rust object, the dataset rows of its states and those states'
  observations. Only the policy forward and the Rust solve run per call
  of `weights`.
  """

  def __init__(self, grid_size: int) -> None:
    self.grid_size = grid_size
    self.levels: list[mummymaze_rust.Level] = []
    self._counts: list[int] = []  # per level, its number of rows
    # Per call of `add`: the new levels' rows, in level order, and their
    # state tuples, legal actions and observations.
    self._rows: list[np.ndarray] = []
    self._tuples: list[np.ndarray] = []
    self._legal: list[np.ndarray] = []
    self._obs: list[jax.Array] = []
    # The same concatenated, with the level offsets and the observations
    # padded to whole chunks; rebuilt after `add`.
    self._flat: (
      tuple[np.ndarray, np.ndarray, np.ndarray, list[int], jax.Array] | None
    ) = None
    # Levels whose λ the last call of `lambdas` could not solve
    self.n_unsolved = 0

  @property
  def rows(self) -> np.ndarray:
    """Dataset rows of every level's states, in the order `weights` returns."""
    return self._concat()[0]

  def add(
    self,
    ds: BCDataset,
    n_levels_before: int,
    levels: list[mummymaze_rust.Level],
  ) -> None:
    """Record `levels`, which `augment_dataset` has just appended to `ds`.

    `levels` is the list `augment_dataset` was given, after any dihedral
    expansion, and `n_levels_before` the dataset's level count before. A
    level with no winnable state gets no bank entry there, and none here.
    """
    n_new = ds.n_levels - n_levels_before
    if n_new != len(levels):
      kept = {e["level_idx"] for e in mummymaze_rust.best_actions_for_levels(levels)}
      levels = [lev for i, lev in enumerate(levels) if i in kept]
    if n_new != len(levels):
      raise ValueError(f"{n_new} levels were added to the dataset, not {len(levels)}")
    if n_new == 0:
      return

    level_idx = np.asarray(ds.level_idx)
    rows = np.flatnonzero(level_idx >= n_levels_before)
    rows = rows[np.argsort(level_idx[rows], kind="stable")]
    counts = np.bincount(level_idx[rows] - n_levels_before, minlength=n_new)
    tuples = np.asarray(ds.state_tuples)[rows]

    obs_fn = jax.jit(lambda t, li: make_batch_obs(self.grid_size, ds.bank, t, li))
    rows_level_idx = level_idx[rows]
    obs = jnp.concatenate(
      [
        obs_fn(
          jnp.asarray(tuples[s : s + _CHUNK]),
          jnp.asarray(rows_level_idx[s : s + _CHUNK]),
        )
        for s in range(0, len(rows), _CHUNK)
      ]
    )

    self.levels.extend(levels)
    self._counts.extend(counts.tolist())
    self._rows.append(rows)
    self._tuples.append(tuples)
    self._legal.append(
      legal_action_masks(levels, tuples, [0, *np.cumsum(counts).tolist()])
    )
    self._obs.append(obs)
    self._flat = None

  def _concat(
    self,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], jax.Array]:
    if self._flat is None:
      if not self._rows:
        raise ValueError("no levels added")
      rows = np.concatenate(self._rows)
      tuples = np.concatenate(self._tuples).astype(np.int32)
      legal = np.concatenate(self._legal)
      offsets = [0, *np.cumsum(self._counts).tolist()]
      obs = jnp.concatenate(self._obs)
      pad = -len(rows) % _CHUNK
      obs = jnp.concatenate([obs, jnp.zeros((pad, *obs.shape[1:]), obs.dtype)])
      self._flat = (rows, tuples, legal, offsets, obs)
    return self._flat

  def lambdas(self, model: eqx.Module) -> np.ndarray:
    """Raw λ under `model`'s policy for every row of `rows`.

    The policy is the softmax of the logits over each state's legal
    actions, as the win-probability evaluation uses (`legal_actions.py`).
    """
    rows, tuples, legal, offsets, obs = self._concat()
    forward = _forward_fn()
    logits = np.concatenate(
      [
        np.asarray(forward(model, obs[s : s + _CHUNK]))
        for s in range(0, obs.shape[0], _CHUNK)
      ]
    )[: len(rows)]
    probs = masked_policy_probs(logits, legal)
    _, lam = mummymaze_rust.solve_v_and_adjoint_batch(
      self.levels, tuples, probs, offsets
    )
    lam, self.n_unsolved = uniform_where_unsolved(lam, offsets)
    # λ[start] >= 1, so a level whose rows sum below 1 did not get its own
    # states: its rows and its level are misaligned.
    per_level = np.add.reduceat(lam, offsets[:-1])
    if np.any(per_level < 1 - 1e-3):
      bad = int(np.argmin(per_level))
      raise RuntimeError(f"λ of level {bad} sums to {per_level[bad]}: misaligned rows")
    return lam

  def weights(self, model: eqx.Module) -> np.ndarray:
    """Normalized λ weights (`normalize_lambda`) for every row of `rows`."""
    return normalize_lambda(self.lambdas(model))
