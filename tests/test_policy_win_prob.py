"""policy_win_prob_batch: a uniform policy matches analyze_all's win_prob, and a
deterministic one matches playing it out."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

import mummymaze_rust

MAZE_DIR = "mazes"


def _parse_levels(level_keys: list[tuple[str, int]]) -> list[mummymaze_rust.Level]:
  """Parse Level objects from .dat files, grouping by file to avoid re-parsing."""
  by_file: dict[str, list[tuple[int, int]]] = defaultdict(list)
  for i, (stem, sub) in enumerate(level_keys):
    by_file[stem].append((sub, i))

  result: list[mummymaze_rust.Level | None] = [None] * len(level_keys)
  for stem, entries in by_file.items():
    levels = mummymaze_rust.parse_file(str(Path(MAZE_DIR) / f"{stem}.dat"))
    for sub, idx in entries:
      result[idx] = levels[sub]

  return result  # type: ignore[return-value]


def test_uniform_policy_matches_analyze_all():
  """Uniform 1/5 action probs should reproduce the same win_prob as analyze_all."""
  # Get reference win probs from analyze_all
  analyses = mummymaze_rust.analyze_all(MAZE_DIR)
  ref_by_key: dict[tuple[str, int], float] = {}
  for a in analyses:
    ref_by_key[(a["file"], a["sublevel"])] = a["win_prob"]

  # Get all states per level via best_actions_all (only winnable levels)
  all_best = mummymaze_rust.best_actions_all(MAZE_DIR)

  # Build flat arrays grouped for the batch call
  level_keys: list[tuple[str, int]] = []
  all_state_tuples: list[list[int]] = []
  all_action_probs: list[list[float]] = []
  offsets: list[int] = [0]

  for entry in all_best:
    file_stem = entry["file"]
    sublevel = entry["sublevel"]
    states = entry["states"]
    n = len(states)

    level_keys.append((file_stem, sublevel))
    for s in states:
      # Convert state tuple (with bools) to i32 list
      all_state_tuples.append([int(x) for x in s])
      all_action_probs.append([0.2, 0.2, 0.2, 0.2, 0.2])
    offsets.append(offsets[-1] + n)

  state_tuples_np = np.array(all_state_tuples, dtype=np.int32)
  action_probs_np = np.array(all_action_probs, dtype=np.float32)

  rust_levels = _parse_levels(level_keys)

  results = mummymaze_rust.policy_win_prob_batch(
    rust_levels, state_tuples_np, action_probs_np, offsets
  )

  assert len(results) == len(level_keys)

  mismatches = []
  for i, (file_stem, sublevel) in enumerate(level_keys):
    ref_wp = ref_by_key.get((file_stem, sublevel))
    if ref_wp is None:
      continue
    got = results[i]
    if abs(got - ref_wp) > 1e-6:
      mismatches.append((file_stem, sublevel, ref_wp, got))

  if mismatches:
    for file_stem, sublevel, ref_wp, got in mismatches[:10]:
      print(f"  {file_stem} sub {sublevel}: ref={ref_wp:.10f} got={got:.10f}")
    pytest.fail(f"{len(mismatches)} levels have win_prob mismatch > 1e-6")


_ACTIONS = {"N": 0, "S": 1, "E": 2, "W": 3, "wait": 4}


def priority_walk(level: mummymaze_rust.Level) -> tuple[str, bool]:
  """Play the first legal action in the order N, S, E, W, wait from the start.

  Returns ("WIN", "DEAD" or "LOOP", whether the walk passed a state where
  north was illegal).
  """
  graph = mummymaze_rust.build_graph(level)
  moves: dict[int, dict[int, int | str]] = {}
  for src, action, dst in graph["edges"]:
    moves.setdefault(src, {})[_ACTIONS[action]] = dst
  state: int | str = graph["start_idx"]
  seen: set[int] = set()
  north_illegal = False
  while isinstance(state, int) and state not in seen and state in moves:
    seen.add(state)
    north_illegal |= 0 not in moves[state]
    state = moves[state][min(moves[state])]
  return (state if isinstance(state, str) else "LOOP"), north_illegal


def _priority_policy(
  levels: list[mummymaze_rust.Level], rest: float
) -> tuple[np.ndarray, np.ndarray, list[int]]:
  """State tuples, probabilities and offsets for `policy_win_prob_batch`:
  the first legal action in priority order, with `rest` on each other."""
  state_tuples, probs, offsets = [], [], [0]
  for lev in levels:
    graph = mummymaze_rust.build_graph(lev)
    first = np.full(len(graph["states"]), 4)
    for src, action, _dst in graph["edges"]:
      first[src] = min(first[src], _ACTIONS[action])
    state_tuples.append(
      np.array([[int(x) for x in s] for s in graph["states"]], dtype=np.int32)
    )
    probs.append(np.where(np.eye(5, dtype=bool)[first], 1.0, rest).astype(np.float32))
    offsets.append(offsets[-1] + len(first))
  return np.concatenate(state_tuples), np.concatenate(probs), offsets


def test_deterministic_policy_matches_its_walk():
  """A policy of exact zeros and ones wins with probability 1 or 0.

  Such a policy leaves states that can reach a win only through moves it
  never plays. Their win probability is exactly 0, which the log-space
  solver once took for underflow and rescaled until the answer was NaN,
  reported as 0 for the whole level.
  """
  levels = mummymaze_rust.generate_random_solvable(200, grid_size=6, seed=11)

  got = mummymaze_rust.policy_win_prob_batch(levels, *_priority_policy(levels, 0.0))
  # A loop it never leaves is a loss
  expected = [float(priority_walk(lev)[0] == "WIN") for lev in levels]

  assert 20 < sum(expected) < 180  # both outcomes, in number
  np.testing.assert_array_equal(got, expected)


def test_nearly_deterministic_policy_matches_its_walk():
  """With 1e-30 on every other action, a walk that wins or dies still
  decides the level.

  Some state's win probability is then below what an f64 holds. The
  log-space solver rescales for that, and once rescaled until it
  overflowed, which reported such a level as won with probability 1.
  """
  levels = mummymaze_rust.generate_random_solvable(200, grid_size=6, seed=11)

  got = mummymaze_rust.policy_win_prob_batch(levels, *_priority_policy(levels, 1e-30))
  walks = [priority_walk(lev)[0] for lev in levels]
  # A loop is left in the end, by whichever action leaks: the walk says nothing
  ends = np.array([w != "LOOP" for w in walks])
  expected = np.array([float(w == "WIN") for w in walks])

  assert ends.sum() > 100
  np.testing.assert_allclose(np.array(got)[ends], expected[ends], atol=1e-20)
