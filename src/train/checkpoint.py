"""Checkpoint save/load with full training state.

Format: a directory containing:
  model.eqx           — model weights (equinox serialization)
  opt_state.eqx        — optimizer state (Adam moments, gradient clip state)
  training_state.json  — epoch, global_step, arch, hyperparams, rng key

Whether the model is a `CanonicalPolicy` is saved as `hparams["canonical"]`,
read off the model itself, and a load builds what the file says. A file
without the flag was saved before it existed and holds a bare 10-channel
network. The flag is the only guard: equinox reads leaves by position, so a
wrapped network and a bare 9-channel one load into each other without error.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from src.train.model import CANONICAL, DEFAULT_ARCH, CanonicalPolicy, make_model


def save_checkpoint(
  path: Path,
  model: eqx.Module,
  opt_state: optax.OptState,
  *,
  epoch: int,
  global_step: int,
  arch: str,
  key: jax.Array,
  lr: float,
  batch_size: int,
  hparams: dict[str, object] | None = None,
) -> None:
  """Save a full checkpoint directory.

  `hparams["canonical"]` is written from `model`, whatever `hparams` holds;
  an `hparams` that says the opposite of the model is an error.
  """
  canonical = isinstance(model, CanonicalPolicy)
  saved_hparams = dict(hparams or {})
  if saved_hparams.setdefault(CANONICAL, canonical) != canonical:
    raise ValueError(
      f"hparams say canonical={saved_hparams[CANONICAL]!r} but the model is "
      f"{'a' if canonical else 'not a'} CanonicalPolicy"
    )
  path.mkdir(parents=True, exist_ok=True)
  eqx.tree_serialise_leaves(path / "model.eqx", model)
  eqx.tree_serialise_leaves(path / "opt_state.eqx", opt_state)

  state: dict[str, object] = {
    "epoch": epoch,
    "global_step": global_step,
    "arch": arch,
    "lr": lr,
    "batch_size": batch_size,
    "rng_key": jax.random.key_data(key).tolist(),
  }
  state["hparams"] = saved_hparams
  (path / "training_state.json").write_text(json.dumps(state, indent=2))


@dataclass(frozen=True, slots=True)
class CheckpointData:
  """Result of loading a checkpoint."""

  model: eqx.Module
  opt_state: optax.OptState | None
  epoch: int
  global_step: int
  arch: str
  key: jax.Array | None
  lr: float
  batch_size: int
  hparams: dict[str, object] = field(default_factory=dict)


def load_checkpoint(
  path: Path,
  arch: str | None = None,
  optimizer: optax.GradientTransformation | None = None,
  hparams: dict[str, object] | None = None,
) -> CheckpointData:
  """Load a checkpoint directory.

  Args:
    path: Path to checkpoint directory containing model.eqx and
      training_state.json.
    arch: Architecture override. If None, read from training_state.json.
    optimizer: If provided and the checkpoint has opt_state.eqx, the
      optimizer state is deserialized using this as the reference structure.
      If None, optimizer state is skipped.
    hparams: Model hparams override. If None, read from training_state.json.
      `canonical` is always the file's: an override without it takes the
      file's value, and one that contradicts it raises ValueError.

  A file with no `canonical` flag is a legacy 10-channel model and is loaded
  unwrapped, with one printed line saying so.
  """
  state_path = path / "training_state.json"
  state = json.loads(state_path.read_text())

  resolved_arch = arch or state.get("arch", DEFAULT_ARCH)
  stored_hparams: dict[str, object] = state.get("hparams", {})
  canonical = stored_hparams.get(CANONICAL)
  if canonical is None:
    print(
      f"!!! LEGACY CHECKPOINT {path}: no `canonical` flag in "
      "training_state.json, loading it as a bare 10-channel network "
      "(not a CanonicalPolicy)"
    )
    canonical = False
  resolved_hparams = dict(hparams if hparams is not None else stored_hparams)
  if resolved_hparams.setdefault(CANONICAL, canonical) != canonical:
    raise ValueError(
      f"hparams override says canonical={resolved_hparams[CANONICAL]!r} but "
      f"checkpoint {path} was saved with canonical={canonical!r}"
    )
  model = make_model(resolved_arch, jax.random.key(0), **resolved_hparams)
  model = eqx.tree_deserialise_leaves(path / "model.eqx", model)

  opt_state = None
  opt_state_path = path / "opt_state.eqx"
  if optimizer is not None and opt_state_path.exists():
    ref_opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    opt_state = eqx.tree_deserialise_leaves(opt_state_path, ref_opt_state)

  key = None
  if "rng_key" in state:
    key_data = jnp.asarray(state["rng_key"], dtype=jnp.uint32)
    key = jax.random.wrap_key_data(key_data)

  return CheckpointData(
    model=model,
    opt_state=opt_state,
    epoch=state.get("epoch", 0),
    global_step=state.get("global_step", 0),
    arch=resolved_arch,
    key=key,
    lr=state.get("lr", 3e-4),
    batch_size=state.get("batch_size", 1024),
    hparams=resolved_hparams,
  )


def load_model_weights(path: Path, arch: str | None = None) -> eqx.Module:
  """Load just model weights from a checkpoint directory."""
  ckpt = load_checkpoint(path, arch=arch)
  return ckpt.model
