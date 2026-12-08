"""A `flip=True` level is its transpose with `flip=False`.

Checked on every real `flip=True` level: the same BFS solution length, the
solution with north and west exchanged and south and east replaying to a win
in both engines, and the whole state graph matching state for state and edge
for edge. This is what lets the model see `flip=False` levels only
(`src/env/canonical.py`).
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import mummymaze_rust
import numpy as np
import pytest

from src.env.canonical import TRANSPOSE_ACTIONS, canonical_level, transpose_states
from src.env.step import step
from src.env.types import EnvState, LevelData
from src.train.ga import level_to_level_data
from src.train.legal_actions import ACTION_INDEX
from src.train.wire import state_tuples_to_env_states

MAZE_DIR = Path(__file__).resolve().parent.parent / "mazes"
WAIT = 4


def _real_levels() -> list[tuple[str, mummymaze_rust.Level]]:
  levels = []
  for path in sorted(MAZE_DIR.glob("*.dat")):
    if path.stat().st_size == 0:  # B-100.dat
      continue
    for sub, level in enumerate(mummymaze_rust.parse_file(str(path))):
      levels.append((f"{path.stem}:{sub}", level))
  return levels


_REAL = _real_levels()
_FLIP = [(name, level) for name, level in _REAL if level.flip]
GRID_SIZES = sorted({level.grid_size for _, level in _FLIP})


def _flip_levels(grid_size: int) -> list[tuple[str, mummymaze_rust.Level]]:
  return [(name, lev) for name, lev in _FLIP if lev.grid_size == grid_size]


def _states(graph: mummymaze_rust.Graph) -> np.ndarray:
  return np.array([[int(x) for x in s] for s in graph["states"]], dtype=np.int32)


def _edges(
  graph: mummymaze_rust.Graph, states: np.ndarray, actions: tuple[int, ...]
) -> set[tuple[bytes, int, bytes | str]]:
  """A graph's edges with states by value, not by index, and actions relabelled."""
  keys = [row.tobytes() for row in states]
  return {
    (keys[src], actions[ACTION_INDEX[a]], keys[dst] if isinstance(dst, int) else dst)
    for src, a, dst in graph["edges"]
  }


def test_no_real_flip_level_has_a_gate() -> None:
  """Every real gate level is `flip=False`, so none needs its gate turned."""
  assert len(_REAL) == 10_000
  assert len(_FLIP) == 3_400
  assert [name for name, level in _FLIP if level.has_gate] == []
  assert sum(level.has_gate for _, level in _REAL) == 3_800


def test_canonical_level_leaves_flip_false_alone_and_refuses_a_flip_gate() -> None:
  gate_level = next(lev for _, lev in _REAL if lev.has_gate)
  same, transposed = canonical_level(gate_level)
  assert same is gate_level and not transposed

  flipped = gate_level.to_dict()
  flipped["flip"] = True
  with pytest.raises(ValueError, match="gate"):
    canonical_level(mummymaze_rust.Level.from_dict(flipped))


@pytest.mark.parametrize("grid_size", GRID_SIZES)
def test_transposed_level_has_the_same_solution(grid_size: int) -> None:
  """Same BFS length, and the relabelled solution wins on the transposed
  level in the Rust engine, at its last move and not before."""
  failures = []
  n_solved = 0
  for name, level in _flip_levels(grid_size):
    canon, transposed = canonical_level(level)
    assert transposed and not canon.flip
    actions = mummymaze_rust.solve_actions(level)
    n_moves = mummymaze_rust.solve(canon)
    if (None if actions is None else len(actions)) != n_moves:
      failures.append(
        f"{name}: BFS {actions and len(actions)} moves, transposed {n_moves}"
      )
      continue
    if actions is None:
      continue
    n_solved += 1
    frames = mummymaze_rust.replay_actions(
      canon, [TRANSPOSE_ACTIONS[a] for a in actions]
    )
    results = [f["result"] for f in frames]
    if results[-1] != "win" or len(frames) != len(actions) + 1:
      failures.append(f"{name}: relabelled solution replays to {results}")
      continue
    # Frame by frame it is the original replay with rows and columns exchanged
    for step_idx, (a, b) in enumerate(
      zip(mummymaze_rust.replay_actions(level, actions), frames)
    ):
      swapped = {
        k: (v[1], v[0], *v[2:]) if isinstance(v, tuple) else v for k, v in a.items()
      }
      if swapped != b:
        failures.append(f"{name}: frame {step_idx} is {b}, not {swapped}")
        break

  assert n_solved > 1000
  assert not failures, f"{len(failures)} levels fail:\n" + "\n".join(failures[:20])


@pytest.mark.parametrize("grid_size", GRID_SIZES)
def test_transposed_level_has_the_same_state_graph(grid_size: int) -> None:
  """Every reachable state and every transition, wins and deaths included."""
  failures = []
  for name, level in _flip_levels(grid_size):
    canon, _ = canonical_level(level)
    graph, canon_graph = (mummymaze_rust.build_graph(lev) for lev in (level, canon))
    states = transpose_states(_states(graph))
    canon_states = _states(canon_graph)
    if states[graph["start_idx"]].tolist() != canon_states[
      canon_graph["start_idx"]
    ].tolist() or _edges(graph, states, TRANSPOSE_ACTIONS) != _edges(
      canon_graph, canon_states, (0, 1, 2, 3, 4)
    ):
      failures.append(name)
    elif {r.tobytes() for r in states} != {r.tobytes() for r in canon_states}:
      failures.append(name)

  assert not failures, f"{len(failures)} levels differ: {failures[:20]}"


@pytest.mark.parametrize("grid_size", GRID_SIZES)
def test_relabelled_solution_wins_in_the_jax_env(grid_size: int) -> None:
  """The JAX engine agrees: the relabelled solution wins the transposed
  level at its last move and is not over before it."""
  names, level_data, starts, solutions = [], [], [], []
  for name, level in _flip_levels(grid_size):
    actions = mummymaze_rust.solve_actions(level)
    if actions is None:
      continue
    canon, _ = canonical_level(level)
    graph = mummymaze_rust.build_graph(canon)
    names.append(name)
    level_data.append(level_to_level_data(canon)[1])
    starts.append(_states(graph)[graph["start_idx"]])
    solutions.append([TRANSPOSE_ACTIONS[a] for a in actions])

  n, longest = len(names), max(len(s) for s in solutions)
  padded = np.full((longest, n), WAIT, dtype=np.int32)
  for i, sol in enumerate(solutions):
    padded[: len(sol), i] = sol
  last = np.array([len(s) - 1 for s in solutions])

  @jax.jit
  def replay(
    levels: LevelData, state: EnvState, actions: jax.Array
  ) -> tuple[jax.Array, jax.Array]:
    def body(s: EnvState, a: jax.Array) -> tuple[EnvState, tuple[jax.Array, jax.Array]]:
      s = jax.vmap(lambda lv, st, ac: step(grid_size, lv, st, ac))(levels, s, a)
      return s, (s.done, s.won)

    return jax.lax.scan(body, state, actions)[1]

  done, won = replay(
    jax.tree.map(lambda *xs: jnp.stack(xs), *level_data),
    state_tuples_to_env_states(np.stack(starts)),
    jnp.asarray(padded),
  )
  done, won = np.asarray(done), np.asarray(won)

  cols = np.arange(n)
  ok = won[last, cols] & (done.cumsum(axis=0)[last, cols] == 1)
  assert n > 300
  assert ok.all(), (
    f"{(~ok).sum()} levels fail: {[names[i] for i in np.flatnonzero(~ok)][:20]}"
  )
