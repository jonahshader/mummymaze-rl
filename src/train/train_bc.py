"""Behavioral cloning training script for Mummy Maze."""

import time

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
from collections.abc import Callable
from typing import Any

from tqdm import tqdm

from jaxtyping import Array, Float, Int

import functools
import itertools

from src.train.callbacks import CheckpointFn, LogFn
from src.train.config import (
  LossFn,
  MakeObsFn,
  MetricFn,
  StopFn,
  TrainComponents,
  TrainConfig,
  TrainState,
)
from src.env.level_bank import LevelBank
from src.train.dataset import BCDataset, epoch_batches, make_batch_obs
from src.train.eval import compute_level_metrics, compute_markov_win_probs
from src.train.loss import cross_entropy_loss, top1_accuracy
from src.train.reporter import FileReporter, MetricsReporter


# --- Closure factories for JIT'd train/eval steps ---


@functools.cache
def make_train_step(loss_fn: LossFn, metric_fn: MetricFn) -> Callable[..., Any]:
  """Build a JIT'd training step capturing the given loss and metric functions.

  Cached per (loss_fn, metric_fn): a new function object is a new jit cache,
  so a caller that runs `train_epochs` once per epoch would otherwise
  recompile the step every epoch.
  """

  @eqx.filter_jit
  def train_step(
    model: eqx.Module,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    obs: Float[Array, "B 10 H W"],
    targets: Float[Array, "B 5"],
  ) -> tuple[
    eqx.Module,
    optax.OptState,
    Float[Array, ""],
    Float[Array, ""],
    Float[Array, "B 5"],
  ]:
    def _loss(m: eqx.Module) -> tuple[Float[Array, ""], Float[Array, "B 5"]]:
      logits = jax.vmap(m)(obs)
      loss = loss_fn(logits, targets)
      return loss, logits

    (loss, logits), grads = eqx.filter_value_and_grad(_loss, has_aux=True)(model)
    updates, new_opt_state = optimizer.update(grads, opt_state, model)  # type: ignore[arg-type]
    new_model = eqx.apply_updates(model, updates)
    acc = metric_fn(logits, targets)
    return new_model, new_opt_state, loss, acc, logits

  return train_step


@functools.cache
def make_eval_step(loss_fn: LossFn, metric_fn: MetricFn) -> Callable[..., Any]:
  """Build a JIT'd eval step capturing the given loss and metric functions.

  Cached for the same reason as `make_train_step`.
  """

  @eqx.filter_jit
  def eval_step(
    model: eqx.Module,
    obs: Float[Array, "B 10 H W"],
    targets: Float[Array, "B 5"],
  ) -> tuple[Float[Array, ""], Float[Array, ""]]:
    logits = jax.vmap(model)(obs)
    loss = loss_fn(logits, targets)
    acc = metric_fn(logits, targets)
    return loss, acc

  return eval_step


# Backward-compatible module-level versions (used by model_server.py)
train_step = make_train_step(cross_entropy_loss, top1_accuracy)
eval_step = make_eval_step(cross_entropy_loss, top1_accuracy)


# (obs_fn, grid_size) -> (bank, jitted obs builder closed over that bank)
_JIT_OBS: dict[tuple[MakeObsFn, int], tuple[LevelBank, Callable[..., Any]]] = {}


def _jit_obs_fn(
  obs_fn: MakeObsFn, grid_size: int, bank: LevelBank
) -> Callable[..., Any]:
  """The jitted observation builder for `bank`, reused while the bank is the same.

  The bank is closed over, so it is compiled in as constants: a new bank
  needs a new function, but calling `train_epochs` again on the same
  datasets does not.
  """
  cached = _JIT_OBS.get((obs_fn, grid_size))
  if cached is not None and cached[0] is bank:
    return cached[1]
  fn = jax.jit(lambda tuples, lidx: obs_fn(grid_size, bank, tuples, lidx))
  _JIT_OBS[(obs_fn, grid_size)] = (bank, fn)
  return fn


def train_epochs(
  state: TrainState,
  config: TrainConfig,
  datasets: dict[int, BCDataset],
  sources: dict[int, list[tuple[str, int]]],
  reporter: MetricsReporter,
  *,
  log_fn: LogFn | None = None,
  checkpoint_fn: CheckpointFn | None = None,
  components: TrainComponents | None = None,
  inner_stop: StopFn | None = None,
) -> TrainState:
  """Run training epochs. Mutates and returns state.

  If inner_stop is provided, it controls when training stops (called with
  state and epoch index). Otherwise, runs for config.epochs epochs.
  config.max_steps is always respected as a safety cap.
  """
  # Resolve components (default to standard BC loss/metric/obs)
  if components is None:
    components = TrainComponents(
      loss_fn=cross_entropy_loss,
      metric_fn=top1_accuracy,
      make_obs_fn=make_batch_obs,
    )

  _train_step = make_train_step(components.loss_fn, components.metric_fn)
  _eval_step = make_eval_step(components.loss_fn, components.metric_fn)

  use_tqdm = isinstance(reporter, FileReporter)
  batch_size = config.batch_size

  # Pre-extract train/val indices per grid_size
  train_indices: dict[int, Int[Array, "n_train"]] = {}
  val_indices: dict[int, Int[Array, "n_val"]] = {}
  for gs, ds in datasets.items():
    train_indices[gs] = jnp.where(ds.train_mask, size=int(ds.train_mask.sum()))[0]
    val_indices[gs] = jnp.where(ds.val_mask, size=int(ds.val_mask.sum()))[0]

  # JIT observation builder per grid_size (traces once per level bank)
  jit_make_obs: dict[int, Callable[..., Any]] = {
    gs: _jit_obs_fn(components.make_obs_fn, gs, ds.bank) for gs, ds in datasets.items()
  }

  # Pre-allocate logits buffers for accumulation
  logits_buffers: dict[int, np.ndarray] = {}
  for gs, ds in datasets.items():
    logits_buffers[gs] = np.zeros((ds.n_states, 5), dtype=np.float32)

  jitted_grid_sizes: set[int] = set()

  stop_requested = False

  steps_per_epoch = sum(
    epoch_batches(int(ds.train_mask.sum()), batch_size) for ds in datasets.values()
  )
  if use_tqdm:
    total_steps = steps_per_epoch * config.epochs
    print(f"\nTraining for {config.epochs} epochs ({total_steps} steps)...")

  for epoch_rel in itertools.count():
    if stop_requested:
      break
    # Check inner stopping condition (or default epoch count)
    if inner_stop is not None:
      if inner_stop(state, epoch_rel):
        break
    elif epoch_rel >= config.epochs:
      break
    # Safety cap: max_steps always respected
    if config.max_steps is not None and state.global_step >= config.max_steps:
      break

    epoch = state.epoch_offset + epoch_rel
    epoch_t0 = time.time()
    epoch_losses: list[float] = []
    epoch_accs: list[float] = []
    reporter.report_epoch_start(
      epoch + 1, state.epoch_offset + config.epochs, steps_per_epoch
    )

    # Build train batches across all grid sizes for a single progress bar
    # Each entry: (grid_size, jax_indices, numpy_indices_for_scatter)
    train_batches: list[tuple[int, Int[Array, "B"], np.ndarray]] = []
    for gs in sorted(datasets):
      ds = datasets[gs]
      ti = train_indices[gs]
      n_train = ti.shape[0]
      if n_train == 0:
        continue
      state.key, shuffle_key = jr.split(state.key)
      perm = jr.permutation(shuffle_key, n_train)
      n_batches = epoch_batches(n_train, batch_size)
      # Wrap around to fill the last batch (see epoch_batches)
      shuffled = jnp.resize(ti[perm], (n_batches * batch_size,))
      shuffled_np = np.array(shuffled)
      for b in range(n_batches):
        slc = slice(b * batch_size, (b + 1) * batch_size)
        train_batches.append((gs, shuffled[slc], shuffled_np[slc]))

    if use_tqdm:
      total_epochs = state.epoch_offset + config.epochs
      pbar = tqdm(train_batches, desc=f"Epoch {epoch + 1}/{total_epochs}", unit="batch")
    else:
      pbar = train_batches
    epoch_step = 0
    for gs, batch_idx, batch_idx_np in pbar:
      # Check for stop command or step budget
      cmd = reporter.check_command()
      if cmd == "stop":
        stop_requested = True
        break
      if config.max_steps is not None and state.global_step >= config.max_steps:
        break

      ds = datasets[gs]
      batch_tuples = ds.state_tuples[batch_idx]
      batch_targets = ds.action_targets[batch_idx]
      batch_level_idx = ds.level_idx[batch_idx]

      if gs not in jitted_grid_sizes:
        reporter.report_status(f"Jitting grid_size={gs}...")
        jitted_grid_sizes.add(gs)

      obs = jit_make_obs[gs](batch_tuples, batch_level_idx)
      state.model, state.opt_state, loss, acc, logits = _train_step(
        state.model, state.opt_state, state.optimizer, obs, batch_targets
      )
      # Scatter logits into buffer for level metrics
      logits_buffers[gs][batch_idx_np] = np.array(logits)
      state.global_step += 1
      epoch_step += 1

      loss_val = float(loss)
      acc_val = float(acc)
      epoch_losses.append(loss_val)
      epoch_accs.append(acc_val)

      if use_tqdm:
        pbar.set_postfix(loss=f"{loss_val:.3f}", acc=f"{acc_val:.3f}", gs=gs)  # type: ignore[union-attr]

      reporter.report_batch(state.global_step, epoch_step, loss_val, acc_val, gs)

      if log_fn is not None:
        log_fn(
          state.global_step,
          {
            "train/loss": loss_val,
            "train/accuracy": acc_val,
            "train/grid_size": float(gs),
          },
        )

    if stop_requested:
      break

    # Validation
    reporter.report_status("Validating...")
    val_batches: list[tuple[int, Int[Array, "B"]]] = []
    for gs in sorted(datasets):
      vi = val_indices[gs]
      n_val = vi.shape[0]
      if n_val == 0:
        continue
      for start in range(0, n_val, batch_size):
        end = min(start + batch_size, n_val)
        val_batches.append((gs, vi[start:end]))

    val_losses: list[float] = []
    val_accs: list[float] = []
    if use_tqdm:
      val_iter = tqdm(val_batches, desc="  Validating", unit="batch")
    else:
      val_iter = val_batches
    for gs, batch_idx in val_iter:
      ds = datasets[gs]
      batch_tuples = ds.state_tuples[batch_idx]
      batch_targets = ds.action_targets[batch_idx]
      batch_level_idx = ds.level_idx[batch_idx]

      obs = jit_make_obs[gs](batch_tuples, batch_level_idx)
      loss, acc = _eval_step(state.model, obs, batch_targets)
      val_losses.append(float(loss))
      val_accs.append(float(acc))

    mean_train_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
    mean_train_acc = float(np.mean(epoch_accs)) if epoch_accs else 0.0
    mean_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
    mean_val_acc = float(np.mean(val_accs)) if val_accs else 0.0
    epoch_time = time.time() - epoch_t0

    if use_tqdm:
      print(
        f"  train loss={mean_train_loss:.4f} acc={mean_train_acc:.4f} — "
        f"val loss={mean_val_loss:.4f} acc={mean_val_acc:.4f} ({epoch_time:.1f}s)"
      )

    reporter.report_epoch_end(
      epoch + 1,
      mean_train_loss,
      mean_train_acc,
      mean_val_loss,
      mean_val_acc,
      epoch_time,
    )

    if log_fn is not None:
      log_fn(
        state.global_step,
        {
          "epoch": float(epoch + 1),
          "val/loss": mean_val_loss,
          "val/accuracy": mean_val_acc,
          "train/epoch_loss": mean_train_loss,
          "train/epoch_accuracy": mean_train_acc,
        },
      )

    if checkpoint_fn is not None:
      checkpoint_fn(state, epoch + 1, config)

    # Per-level metrics (expensive — disabled by default, viewer enables it)
    all_metrics: dict[int, dict[int, dict[str, object]]] = {}
    if config.level_metrics:
      reporter.report_status("Computing level metrics...")
      total_val_states = sum(int(ds.val_mask.sum()) for ds in datasets.values())
      if use_tqdm:
        metrics_pbar = tqdm(
          total=total_val_states,
          desc="  Level metrics",
          unit="state",
        )
      else:
        metrics_pbar = None
      for gs, ds in datasets.items():
        all_metrics[gs] = compute_level_metrics(
          state.model,
          ds,
          batch_size,
          metrics_pbar,
          logits_buffer=logits_buffers[gs],
          jit_make_obs_fn=jit_make_obs[gs],
        )
      if metrics_pbar is not None:
        metrics_pbar.close()

    # Compute agent win% via Markov solver (validation levels only)
    reporter.report_status("Computing agent win%...")
    all_win_probs, wp_updates = compute_markov_win_probs(
      state.model,
      datasets,
      sources,
      config.maze_dir,
      batch_size,
      jit_make_obs,
      reporter_log=reporter.report_log,
      use_tqdm=use_tqdm,
    )
    # Merge win prob updates into level metrics
    for gs, gs_updates in wp_updates.items():
      for lvl_idx, update in gs_updates.items():
        if lvl_idx in all_metrics.get(gs, {}):
          all_metrics[gs][lvl_idx].update(update)

    if config.level_metrics:
      reporter.report_level_metrics(
        state.global_step, config.run_id, all_metrics, sources
      )

    if log_fn is not None and all_win_probs:
      log_fn(
        state.global_step,
        {
          "eval/mean_win_prob": float(np.mean(all_win_probs)),
          "eval/median_win_prob": float(np.median(all_win_probs)),
          "eval/min_win_prob": float(np.min(all_win_probs)),
          "eval/max_win_prob": float(np.max(all_win_probs)),
          "eval/n_levels": float(len(all_win_probs)),
        },
      )

  return state
