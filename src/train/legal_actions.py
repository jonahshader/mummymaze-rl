"""Which actions are legal in a state, and the policy over them.

A policy handed to the Rust Markov solvers must already be restricted to
each state's legal actions. Rust renormalizes what it is given over the
legal ones, but a float32 softmax over all five actions can leave them
with no mass at all when the model prefers an illegal one strongly enough,
and Rust then plays the state uniformly at random. So the softmax is taken
over the legal actions only, here.

Legal means what the Rust chain means: the actions with a transition in the
level's state graph (`graph.rs`, `build_graph`). That leaves out a move into
a wall or a closed gate and any action that leaves the state unchanged, and
keeps the ones that win or die.
"""

from __future__ import annotations

import mummymaze_rust
import numpy as np
from jaxtyping import Bool, Float, Int

# build_graph's action names, to the action indices both engines use
ACTION_INDEX = {"N": 0, "S": 1, "E": 2, "W": 3, "wait": 4}


def legal_action_mask(graph: mummymaze_rust.Graph) -> Bool[np.ndarray, "n 5"]:
  """Legal actions of each state of a `build_graph` result, in its state order."""
  mask = np.zeros((len(graph["states"]), 5), dtype=bool)
  for src_idx, action, _dst in graph["edges"]:
    mask[src_idx, ACTION_INDEX[action]] = True
  return mask


def legal_action_masks(
  levels: list[mummymaze_rust.Level],
  state_tuples: Int[np.ndarray, "n 12"],
  offsets: list[int],
) -> Bool[np.ndarray, "n 5"]:
  """Legal actions of states given in any order, level by level.

  `state_tuples[offsets[i]:offsets[i + 1]]` are states of `levels[i]`, the
  layout the Rust batch solvers take. Each level's graph is built to look
  its states up, so call this once for a fixed set of states, not per
  evaluation.
  """
  tuples = np.ascontiguousarray(state_tuples, dtype=np.int32)
  mask = np.zeros((tuples.shape[0], 5), dtype=bool)
  for li, level in enumerate(levels):
    start, end = offsets[li], offsets[li + 1]
    if start == end:
      continue
    graph = mummymaze_rust.build_graph(level)
    graph_tuples = np.array(
      [[int(x) for x in s] for s in graph["states"]], dtype=np.int32
    )
    index = {row.tobytes(): i for i, row in enumerate(graph_tuples)}
    try:
      rows = [index[row.tobytes()] for row in tuples[start:end]]
    except KeyError:
      raise ValueError(f"level {li} was given a state it cannot reach") from None
    mask[start:end] = legal_action_mask(graph)[rows]
  return mask


def masked_policy_probs(
  logits: Float[np.ndarray, "n 5"],
  legal: Bool[np.ndarray, "n 5"],
) -> Float[np.ndarray, "n 5"]:
  """Softmax of `logits` over each state's legal actions, as float32.

  Illegal actions get exactly 0. A state with no legal action gets a row of
  zeros; it has no transition, so no solver reads it.
  """
  masked = np.where(legal, logits.astype(np.float64), -np.inf)
  top = masked.max(axis=-1, keepdims=True)
  # exp(-inf - finite) is 0; a row with no legal action is all 0 here
  exp = np.exp(masked - np.where(np.isfinite(top), top, 0.0))
  total = exp.sum(axis=-1, keepdims=True)
  return (exp / np.where(total > 0, total, 1.0)).astype(np.float32)
