"""One enemy movement rule for the model: a `flip` level, transposed.

An enemy of a `flip=False` level tries its vertical move first and one of a
`flip=True` level its horizontal move first; nothing else differs. Transposing
the map, (row, col) to (col, row), swaps the two rules, so a `flip=True` level
is its transpose with `flip=False`, with north and west exchanged and south
and east. `tests/test_canonical_transpose.py` checks that on every real
`flip=True` level: the two state graphs are the same graph.

The transpose itself is `Level.apply_dihedral(6)` in `parse.rs`, which moves
the walls, exit, player, mummies, scorpion, traps and key and toggles `flip`.

A gate cannot be transposed: it is a barrier on the east edge of its cell,
and its transpose would sit on a south edge, which no level can hold. So
`flip=False` is the canonical class, the one every real gate level is
already in, and a `flip=True` level with a gate, which no real level is, has
no canonical form.
"""

import mummymaze_rust
import numpy as np
from jaxtyping import Int

# The transpose in `Level.apply_dihedral`'s numbering
_TRANSPOSE = 6

# What each action becomes on the transposed map: N<->W, S<->E, wait stays.
# It is its own inverse, so it maps actions and logits both ways.
TRANSPOSE_ACTIONS = (3, 2, 1, 0, 4)


def canonical_level(level: mummymaze_rust.Level) -> tuple[mummymaze_rust.Level, bool]:
  """`level` as a `flip=False` level, and whether it was transposed to get there.

  When it was, a state of `level` is `transpose_states` of it on the result,
  and an action `a` there is `TRANSPOSE_ACTIONS[a]`.
  """
  require_canonicalizable(level)
  if not level.flip:
    return level, False
  return level.apply_dihedral(_TRANSPOSE), True


def require_canonicalizable(level: mummymaze_rust.Level) -> None:
  """Raise ValueError for a `flip=True` level with a gate.

  Called wherever a level becomes model input or training data. Such a
  level cannot be canonicalized: a `CanonicalPolicy` would transpose its gate
  channel into a gate on a south edge, which means nothing. No real level is
  one and the GA no longer makes them; a run's JSONL from before 2026-12-08
  can hold some.
  """
  if level.flip and level.has_gate:
    raise ValueError(
      "a flip=True level with a gate cannot be canonicalized: its transpose "
      "would need a gate on a south edge, which no level can hold"
    )


def transpose_states(state_tuples: Int[np.ndarray, "n 12"]) -> Int[np.ndarray, "n 12"]:
  """State tuples on the transposed map: each (row, col) pair exchanged.

  The dead-entity sentinel (99, 99) is its own transpose.
  """
  # player, mummy 1, alive, mummy 2, alive, scorpion, alive, gate
  return state_tuples[:, [1, 0, 3, 2, 4, 6, 5, 7, 9, 8, 10, 11]]
