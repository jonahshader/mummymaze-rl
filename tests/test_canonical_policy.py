"""`CanonicalPolicy` shows the network a `flip=True` level as its transpose.

The reference is Rust's `Level.apply_dihedral(6)`, the transpose with `flip`
toggled: what the wrapper builds from a `flip=True` observation must be the
observation of that level, and its logits those of the network there, put
back in the caller's frame.
"""

from functools import cache
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jaxtyping import Array, Float

import mummymaze_rust
from src.env.obs import observe
from src.train.checkpoint import load_checkpoint, save_checkpoint
from src.train.dataset import decode_action_masks
from src.train.ga import level_to_level_data
from src.train.model import CanonicalPolicy, MazeCNN, make_model
from src.train.wire import state_tuples_to_env_states

MAZES = Path(__file__).resolve().parent.parent / "mazes"

TRANSPOSE = 6  # in `Level.apply_dihedral`'s numbering
TRANSPOSE_ACTIONS = [3, 2, 1, 0, 4]  # N<->W, S<->E, wait
# Each (row, col) pair of a state tuple exchanged
TRANSPOSE_STATE = [1, 0, 3, 2, 4, 6, 5, 7, 9, 8, 10, 11]

N_LEVELS = 3  # per file: its first solvable sublevels
MAX_STATES = 200  # per level, for the checks that run the network

# One file per grid size of each kind
FLIP_FALSE = [("B-0", 6), ("B-39", 8), ("B-72", 10)]
FLIP_FALSE_GATE = [("B-18", 6), ("B-51", 8), ("B-78", 10)]
FLIP_TRUE = [("B-3", 6), ("B-36", 8), ("B-69", 10)]


@cache
def _levels(stem: str) -> list[mummymaze_rust.Level]:
  """BFS labels no state of an unsolvable level, so those are passed over."""
  levels = mummymaze_rust.parse_file(str(MAZES / f"{stem}.dat"))
  solvable = [lv for lv in levels if mummymaze_rust.solve(lv) is not None]
  assert len(solvable) >= N_LEVELS
  return solvable[:N_LEVELS]


def _states_and_masks(level: mummymaze_rust.Level) -> tuple[np.ndarray, np.ndarray]:
  """Every state BFS labels, as (n, 12) tuples, and its best actions (n, 5)."""
  entry = mummymaze_rust.best_actions_for_levels([level])[0]
  states = np.array(entry["states"], dtype=np.int32).reshape(-1, 12)
  return states, decode_action_masks(entry["action_masks"])


def _subsample(states: np.ndarray) -> np.ndarray:
  """At most MAX_STATES states, spread over the whole list."""
  step = max(1, len(states) // MAX_STATES)
  return states[::step][:MAX_STATES]


def _observe(
  level: mummymaze_rust.Level, states: np.ndarray
) -> Float[Array, "n 10 Np1 Np1"]:
  gs, level_data = level_to_level_data(level)
  env_states = state_tuples_to_env_states(states)
  return jax.vmap(lambda es: observe(gs, level_data, es))(env_states)


@pytest.fixture(scope="module")
def policy() -> CanonicalPolicy:
  model = make_model("cnn", jax.random.key(0), canonical=True)
  assert isinstance(model, CanonicalPolicy)
  return model


def test_make_model_canonical(policy: CanonicalPolicy) -> None:
  assert isinstance(policy.inner, MazeCNN)
  assert policy.inner.conv1.in_channels == 9
  plain = make_model("cnn", jax.random.key(0))
  assert isinstance(plain, MazeCNN)
  assert plain.conv1.in_channels == 10
  with pytest.raises(ValueError, match="in_channels"):
    make_model("cnn", jax.random.key(0), canonical=True, in_channels=9)


@pytest.mark.parametrize(
  "arch,hparams", [("resnet", {}), ("resnet-attn", {"width": 1})]
)
def test_other_architectures_take_nine_channels(arch: str, hparams: dict) -> None:
  model = make_model(arch, jax.random.key(0), canonical=True, **hparams)
  level = _levels("B-3")[0]
  states, _ = _states_and_masks(level)
  logits = jax.vmap(model)(_observe(level, states[:4]))
  assert logits.shape == (4, 5)
  assert bool(jnp.all(jnp.isfinite(logits)))


@pytest.mark.parametrize("stem,grid_size", FLIP_FALSE + FLIP_FALSE_GATE)
def test_flip_false_is_untouched(
  policy: CanonicalPolicy, stem: str, grid_size: int
) -> None:
  """Tests 1: a `flip=False` level, gate or not, reaches the network as is."""
  for level in _levels(stem):
    assert level.grid_size == grid_size
    assert not level.flip
    assert level.has_gate == ((stem, grid_size) in FLIP_FALSE_GATE)
    obs = _observe(level, _subsample(_states_and_masks(level)[0]))
    assert bool(jnp.all(obs[:, 9] == 0.0))

    np.testing.assert_array_equal(jax.vmap(policy.canonical_input)(obs), obs[:, :9])
    np.testing.assert_array_equal(
      jax.vmap(policy)(obs), jax.vmap(policy.inner)(obs[:, :9])
    )


def test_gate_levels_show_both_gate_states() -> None:
  """The gate levels above do exercise an open and a closed gate channel."""
  for stem, _ in FLIP_FALSE_GATE:
    seen: set[float] = set()
    for level in _levels(stem):
      obs = _observe(level, _subsample(_states_and_masks(level)[0]))
      seen |= set(np.unique(np.asarray(obs[:, 8])).tolist())
    assert {-1.0, 1.0} <= seen, stem


@pytest.mark.parametrize("stem,grid_size", FLIP_TRUE)
def test_flip_true_is_seen_transposed(
  policy: CanonicalPolicy, stem: str, grid_size: int
) -> None:
  """Tests 2 and 3: the input is the transposed level's, the logits come back."""
  for level in _levels(stem):
    assert level.grid_size == grid_size
    assert level.flip and not level.has_gate
    transposed = level.apply_dihedral(TRANSPOSE)
    assert not transposed.flip

    states = _subsample(_states_and_masks(level)[0])
    assert len(states) > 10
    obs = _observe(level, states)
    ref = _observe(transposed, states[:, TRANSPOSE_STATE])
    assert bool(jnp.all(obs[:, 9] == 1.0))
    assert bool(jnp.all(ref[:, 9] == 0.0))

    np.testing.assert_array_equal(jax.vmap(policy.canonical_input)(obs), ref[:, :9])
    np.testing.assert_array_equal(
      jax.vmap(policy)(obs),
      jax.vmap(policy.inner)(ref[:, :9])[:, TRANSPOSE_ACTIONS],
    )


def test_transposing_changes_the_input() -> None:
  """The levels above are not symmetric, so equality there is not vacuous."""
  for stem, _ in FLIP_TRUE:
    for level in _levels(stem):
      obs = _observe(level, _subsample(_states_and_masks(level)[0]))
      ref = _observe(level.apply_dihedral(TRANSPOSE), np.zeros((1, 12), np.int32))
      assert not np.array_equal(obs[0, 0], ref[0, 0]), "h_walls unchanged"
      assert not np.array_equal(obs[:, 2], obs[:, 2].swapaxes(1, 2)), "player"


def test_logits_are_not_symmetric(policy: CanonicalPolicy) -> None:
  """The permutation of the logits is visible in a random network's output."""
  level = _levels("B-3")[0]
  obs = _observe(level, _subsample(_states_and_masks(level)[0]))
  logits = np.asarray(jax.vmap(policy)(obs))
  assert not np.array_equal(logits, logits[:, TRANSPOSE_ACTIONS])


@pytest.mark.parametrize(
  "flip_stem,plain_stem,gate_stem",
  [("B-3", "B-0", "B-18"), ("B-36", "B-39", "B-51"), ("B-69", "B-72", "B-78")],
)
def test_mixed_batch_under_jit(
  policy: CanonicalPolicy, flip_stem: str, plain_stem: str, gate_stem: str
) -> None:
  """Test 4: one jitted, vmapped call over both kinds of observation."""
  obs_parts, ref_parts, perm_parts = [], [], []
  for stem in (flip_stem, plain_stem, gate_stem):
    level = _levels(stem)[0]
    states = _subsample(_states_and_masks(level)[0])[:48]
    obs_parts.append(_observe(level, states))
    if level.flip:
      ref = _observe(level.apply_dihedral(TRANSPOSE), states[:, TRANSPOSE_STATE])
      perm = np.tile(TRANSPOSE_ACTIONS, (len(states), 1))
    else:
      ref = obs_parts[-1]
      perm = np.tile(np.arange(5), (len(states), 1))
    ref_parts.append(ref[:, :9])
    perm_parts.append(perm)

  # Interleave the three so the flag changes from row to row
  order = np.random.default_rng(0).permutation(sum(len(p) for p in perm_parts))
  obs = jnp.concatenate(obs_parts)[order]
  ref = jnp.concatenate(ref_parts)[order]
  perm = np.concatenate(perm_parts)[order]
  flags = np.asarray(obs[:, 9, 0, 0])
  assert 0.0 < flags.mean() < 1.0

  inputs = jax.jit(jax.vmap(policy.canonical_input))(obs)
  np.testing.assert_array_equal(inputs, ref)

  logits = jax.jit(jax.vmap(policy))(obs)
  expected = np.asarray(jax.jit(jax.vmap(policy.inner))(ref))
  expected = np.take_along_axis(expected, perm, axis=1)
  np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("stem,grid_size", FLIP_TRUE)
def test_best_actions_transpose(stem: str, grid_size: int) -> None:
  """Test 5: BFS labels of a level, permuted, are those of its transpose.

  So a label of the original level, compared with the wrapper's logits in
  the original frame, is the same comparison the network is trained on in
  the transposed frame.
  """
  for level in _levels(stem):
    states, masks = _states_and_masks(level)
    t_states, t_masks = _states_and_masks(level.apply_dihedral(TRANSPOSE))

    expected = {tuple(s): m for s, m in zip(states[:, TRANSPOSE_STATE].tolist(), masks)}
    got = {tuple(s): m for s, m in zip(t_states.tolist(), t_masks)}
    assert len(expected) == len(states)
    assert expected.keys() == got.keys()
    for s, m in expected.items():
      np.testing.assert_array_equal(got[s], m[TRANSPOSE_ACTIONS], err_msg=str(s))
    assert not np.array_equal(masks, masks[:, TRANSPOSE_ACTIONS])


def test_checkpoint_round_trip(policy: CanonicalPolicy, tmp_path: Path) -> None:
  """The wrapped pytree goes through the checkpoint helpers and an optimizer."""
  optimizer = optax.adam(1e-3)
  opt_state = optimizer.init(eqx.filter(policy, eqx.is_array))
  save_checkpoint(
    tmp_path,
    policy,
    opt_state,
    epoch=1,
    global_step=2,
    arch="cnn",
    key=jax.random.key(1),
    lr=1e-3,
    batch_size=8,
    hparams={"canonical": True},
  )
  ckpt = load_checkpoint(tmp_path, optimizer=optimizer)
  assert isinstance(ckpt.model, CanonicalPolicy)
  assert ckpt.opt_state is not None
  assert eqx.tree_equal(ckpt.model, policy)

  # Without the flag the file is a 9-channel network read as a 10-channel one
  with pytest.raises(RuntimeError):
    load_checkpoint(tmp_path, hparams={})

  level = _levels("B-3")[0]
  obs = _observe(level, _states_and_masks(level)[0][:8])

  def loss(m: CanonicalPolicy) -> Float[Array, ""]:
    return jnp.mean(jax.vmap(m)(obs) ** 2)

  grads = eqx.filter_grad(loss)(policy)
  updates, _ = optimizer.update(grads, opt_state, policy)  # type: ignore[arg-type]
  stepped = eqx.apply_updates(policy, updates)
  assert not eqx.tree_equal(stepped, policy)
