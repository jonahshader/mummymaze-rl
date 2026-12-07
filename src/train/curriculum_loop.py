"""Curriculum training on grid size 6: train on GA levels at the policy's frontier.

Trains a policy on generated levels only, from scratch or from `checkpoint`.
The real levels are held out for validation. Each round:
  1. Train until mean win prob on the round's levels exceeds the threshold
  2. Run the multi-GA to generate new levels at `target_log_wp` policy win prob
  3. Augment the dataset with the generated levels
  4. Repeat

Design, and the commands and results of past runs: docs/CURRICULUM_TRAINING.md.
Run from the command line by `experiments/curriculum_gs6.py`, and from the
viewer through `ws_server.py`'s `curriculum` message.

Events passed to `on_event` (plain JSON-serializable dicts, keyed by "type"):
  phase           round (None before round 0), phase: "initial_levels" |
                  "training" | "evaluating" | "ga"
  ga_generation   round (None for the initial GA), generation, generations,
                  best_fitness, avg_fitness, solvable_rate, total_pop
  initial_levels  source ("ga" | "random"), levels (Level.to_json() strings),
                  levels_path (str | None), n_val_levels
  round_start     round, n_rounds, n_round_levels, n_total_states
  eval            round, epoch_in_round (0-based), epoch (cumulative epochs
                  trained this run), round_mean_win_prob, val_mean_win_prob,
                  win_prob_threshold
  round_end       round, levels (the GA levels made at this round's end, empty
                  on the last round), levels_path (str | None), timings
                  ({section: seconds} for this round), threshold_reached,
                  epochs_in_round
  done            stopped (bool), rounds_completed
"""

import threading
import time
from collections.abc import Callable
from pathlib import Path

import jax.numpy as jnp
import mummymaze_rust
import numpy as np
import optax

from src.train.augment import augment_dataset
from src.train.dataset import BCDataset
from src.train.ga import (
  MultiGAGenerationResult,
  compute_policy_win_probs_batched,
  run_multi_ga,
)
from src.train.reporter import MetricsReporter
from src.train.session import setup_training
from src.train.stopping import stop_after
from src.train.timer import SectionTimer
from src.train.train_bc import train_epochs

GRID_SIZE = 6

EventFn = Callable[[dict], None]


class _StopRequested(Exception):
  """Raised inside the loop when the stop flag is set, to unwind to one exit."""


def curriculum_loop(
  maze_dir: Path = Path("mazes"),
  *,
  seed: int = 0,
  n_rounds: int = 10,
  epochs_per_eval: int = 1,
  win_prob_threshold: float = 0.80,
  max_epochs_per_round: int = 20,
  target_log_wp: float = -1.0,
  n_random_levels: int = 100,
  ga_generations: int = 50,
  ga_pop_size: int = 64,
  n_ga_runs: int = 32,
  batch_size: int = 1024,
  lr: float = 3e-4,
  arch: str = "cnn",
  hparams: dict[str, object] | None = None,
  checkpoint: Path | None = None,
  checkpoint_dir: Path | None = None,
  wandb_project: str | None = None,
  reporter: MetricsReporter | None = None,
  on_event: EventFn | None = None,
  stop_flag: threading.Event | None = None,
) -> None:
  """Run curriculum training. Defaults are `experiments/curriculum_gs6.py`'s.

  `max_epochs_per_round` counts evaluations: each one follows
  `epochs_per_eval` epochs of training.

  `stop_flag` is checked between epochs, rounds and phases, and is passed to
  the GA, which checks it each generation. A run that stops discards the
  levels of a GA it interrupted. Training stops mid-epoch only through a
  `reporter` whose `check_command()` returns "stop", such as a
  `WebSocketReporter` built on the same flag.
  """
  grid_size = GRID_SIZE
  total_round_epochs = n_rounds * max_epochs_per_round

  def emit(event: dict) -> None:
    if on_event is not None:
      on_event(event)

  def check_stop() -> None:
    if stop_flag is not None and stop_flag.is_set():
      raise _StopRequested

  def ga_generation_fn(
    round_idx: int | None,
  ) -> Callable[[MultiGAGenerationResult], None]:
    def on_gen(r: MultiGAGenerationResult) -> None:
      emit(
        {
          "type": "ga_generation",
          "round": round_idx,
          "generation": r.generation,
          "generations": ga_generations,
          "best_fitness": r.best_overall.fitness,
          "avg_fitness": r.avg_fitness,
          "solvable_rate": r.solvable_rate,
          "total_pop": r.total_pop,
        }
      )

    return on_gen

  # --- Setup ---
  # Constant LR for curriculum: dataset size changes each round so cosine
  # schedule (which needs total_steps upfront) doesn't apply.
  constant_optimizer = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adam(lr),
  )

  print(f"Setting up curriculum training (gs={grid_size}, {n_rounds} rounds)")
  session = setup_training(
    maze_dir=maze_dir,
    arch=arch,
    hparams=hparams,
    checkpoint=checkpoint,
    epochs=epochs_per_eval,
    batch_size=batch_size,
    lr=lr,
    seed=seed,
    wandb_project=wandb_project,
    checkpoint_dir=checkpoint_dir,
    reporter=reporter,
    schedule_epochs=total_round_epochs,
    optimizer=constant_optimizer,
  )

  state = session.state
  timer = SectionTimer()
  stopped = False
  rounds_completed = 0

  try:
    check_stop()

    # Extract gs=6 validation levels from real data, then discard real
    # training data. Curriculum trains ONLY on GA-generated levels.
    val_levels_gs6 = _get_val_levels(
      session.datasets, session.sources, grid_size, maze_dir
    )
    print(f"Validation set: {len(val_levels_gs6)} real gs={grid_size} levels")

    datasets = _empty_curriculum_datasets(session.datasets, grid_size)
    sources: dict[int, list[tuple[str, int]]] = {grid_size: []}

    # --- Initial levels: GA-generated when resuming, random otherwise ---
    emit({"type": "phase", "round": None, "phase": "initial_levels"})
    if checkpoint is not None:
      # Warm model — go straight to GA for initial level generation
      print("\nResuming from checkpoint — running multi-GA for initial levels...")
      fitness_expr = f"-abs(log_policy_win_prob - ({target_log_wp}))"

      seed_levels = mummymaze_rust.generate_random_solvable(
        n_random_levels,
        grid_size=grid_size,
        seed=seed,
      )
      best_per_run = run_multi_ga(
        n_ga_runs,
        seed_levels,
        model=state.model,
        grid_size=grid_size,
        pop_size=ga_pop_size,
        generations=ga_generations,
        fitness_expr=fitness_expr,
        seed=seed,
        on_generation=ga_generation_fn(None),
        stop_flag=stop_flag,
      )
      check_stop()
      initial_levels = [ind.level for ind in best_per_run]
      print(f"  Multi-GA: {len(initial_levels)} levels")
    else:
      # Cold start — random levels
      n_rand = n_random_levels
      print(f"\nGenerating {n_rand} random solvable levels (gs={grid_size})...")
      t0 = time.time()
      initial_levels = mummymaze_rust.generate_random_solvable(
        n_random_levels,
        grid_size=grid_size,
        seed=seed,
      )
      print(f"  Generated in {time.time() - t0:.1f}s")

    datasets = augment_dataset(datasets, initial_levels)
    n_states = datasets[grid_size].n_states
    print(f"  Dataset after augment: {n_states} states (gs={grid_size})")

    # Save initial levels
    levels_dir = checkpoint_dir / "levels" if checkpoint_dir else None
    initial_path: Path | None = None
    if levels_dir:
      levels_dir.mkdir(parents=True, exist_ok=True)
      initial_path = levels_dir / "round_initial.jsonl"
      _save_levels_jsonl(initial_path, initial_levels)
      print(f"  Saved {len(initial_levels)} levels to {initial_path}")

    emit(
      {
        "type": "initial_levels",
        "source": "ga" if checkpoint is not None else "random",
        "levels": [lev.to_json() for lev in initial_levels],
        "levels_path": str(initial_path) if initial_path else None,
        "n_val_levels": len(val_levels_gs6),
      }
    )

    # --- Curriculum loop ---
    # Track current round's levels for threshold evaluation
    round_levels: list[mummymaze_rust.Level] = list(initial_levels)
    total_epochs = 0

    for round_idx in range(n_rounds):
      check_stop()
      print(f"\n{'=' * 60}")
      print(f"Round {round_idx}/{n_rounds - 1}")
      print(f"{'=' * 60}")
      emit(
        {
          "type": "round_start",
          "round": round_idx,
          "n_rounds": n_rounds,
          "n_round_levels": len(round_levels),
          "n_total_states": datasets[grid_size].n_states,
        }
      )

      # Train until model masters current round's levels or max epochs
      round_mean = 0.0
      threshold_reached = False
      epochs_in_round = 0
      for epoch_in_round in range(max_epochs_per_round):
        check_stop()
        emit({"type": "phase", "round": round_idx, "phase": "training"})
        with timer("train"):
          state = train_epochs(
            state,
            session.config,
            datasets,
            sources,
            session.reporter,
            log_fn=session.log_fn,
            checkpoint_fn=session.checkpoint_fn,
            inner_stop=stop_after(epochs_per_eval),
          )
          state.epoch_offset += epochs_per_eval
        # A reporter-driven stop leaves the epoch unfinished: don't evaluate it.
        check_stop()
        total_epochs += epochs_per_eval
        epochs_in_round = epoch_in_round + 1

        emit({"type": "phase", "round": round_idx, "phase": "evaluating"})
        # Threshold check: win prob on THIS ROUND'S levels only
        with timer("eval_round"):
          round_log_wps = compute_policy_win_probs_batched(
            round_levels,
            state.model,
            grid_size,
          )
        round_wps = [10**lwp for lwp in round_log_wps if lwp > float("-inf")]
        round_mean = float(np.mean(round_wps)) if round_wps else 0.0

        # Monitoring: win prob on real validation levels (not used for stopping)
        with timer("eval_val"):
          val_log_wps = compute_policy_win_probs_batched(
            val_levels_gs6,
            state.model,
            grid_size,
          )
        val_wps = [10**lwp for lwp in val_log_wps if lwp > float("-inf")]
        val_mean = float(np.mean(val_wps)) if val_wps else 0.0

        print(
          f"  Epoch {epoch_in_round + 1}: "
          f"round_wp={round_mean:.4f} val_wp={val_mean:.4f} "
          f"(threshold={win_prob_threshold})"
        )
        emit(
          {
            "type": "eval",
            "round": round_idx,
            "epoch_in_round": epoch_in_round,
            "epoch": total_epochs,
            "round_mean_win_prob": round_mean,
            "val_mean_win_prob": val_mean,
            "win_prob_threshold": win_prob_threshold,
          }
        )

        if session.log_fn is not None:
          session.log_fn(
            state.global_step,
            {
              "curriculum/round_mean_win_prob": round_mean,
              "curriculum/val_mean_win_prob": val_mean,
              "curriculum/round": float(round_idx),
              "curriculum/epoch_in_round": float(epoch_in_round),
              "curriculum/n_round_levels": float(len(round_levels)),
              "curriculum/n_total_states": float(datasets[grid_size].n_states),
            },
          )

        if round_mean >= win_prob_threshold:
          print(f"  Threshold reached after {epoch_in_round + 1} epochs")
          threshold_reached = True
          break
      else:
        print(
          f"  Max epochs ({max_epochs_per_round}) reached (round_wp={round_mean:.4f})"
        )

      # Skip GA on last round
      if round_idx == n_rounds - 1:
        print("\nLast round — skipping level generation.")
        emit(
          _round_end_event(
            round_idx, [], None, timer.round_times(), threshold_reached, epochs_in_round
          )
        )
        rounds_completed += 1
        continue

      check_stop()
      # --- GA phase: generate new challenging levels ---
      print(
        f"\n--- Multi-GA Phase "
        f"({n_ga_runs} runs × {ga_pop_size}, "
        f"targeting log_wp={target_log_wp}) ---"
      )
      emit({"type": "phase", "round": round_idx, "phase": "ga"})
      fitness_expr = f"-abs(log_policy_win_prob - ({target_log_wp}))"

      # Fresh random seeds for GA each round
      seed_levels = mummymaze_rust.generate_random_solvable(
        n_random_levels,
        grid_size=grid_size,
        seed=seed + round_idx + 1000,
      )

      emit_gen = ga_generation_fn(round_idx)

      def _on_gen(r: MultiGAGenerationResult) -> None:
        print(
          f"  Gen {r.generation}: best={r.best_overall.fitness:.3f} "
          f"avg={r.avg_fitness:.3f} pop={r.total_pop} "
          f"solvable={r.solvable_rate:.0%}"
        )
        emit_gen(r)

      with timer("ga"):
        best_per_run = run_multi_ga(
          n_ga_runs,
          seed_levels,
          model=state.model,
          grid_size=grid_size,
          pop_size=ga_pop_size,
          generations=ga_generations,
          fitness_expr=fitness_expr,
          seed=seed + round_idx + 1,
          on_generation=_on_gen,
          stop_flag=stop_flag,
        )
      # An interrupted GA's levels are not the round's levels: discard them.
      check_stop()

      round_levels = [ind.level for ind in best_per_run]
      n_new = len(round_levels)
      print(f"  Multi-GA: {n_new} levels (1 best per run)")

      round_path: Path | None = None
      if round_levels:
        with timer("augment"):
          datasets = augment_dataset(datasets, round_levels)
        n_train = int(datasets[grid_size].train_mask.sum())
        print(f"  Dataset after augment: {n_train} train states (gs={grid_size})")

        if levels_dir:
          round_path = levels_dir / f"round_{round_idx:03d}.jsonl"
          _save_levels_jsonl(round_path, round_levels)
          print(f"  Saved {len(round_levels)} levels to {round_path}")

      # Log per-round timing
      round_times = timer.round_times()
      timing_str = " | ".join(f"{k}={v:.1f}s" for k, v in round_times.items() if v > 0)
      print(f"  Timing: {timing_str}")

      if session.log_fn is not None:
        session.log_fn(
          state.global_step,
          {f"timing/{k}": v for k, v in round_times.items()},
        )
      emit(
        _round_end_event(
          round_idx,
          round_levels,
          round_path,
          round_times,
          threshold_reached,
          epochs_in_round,
        )
      )
      rounds_completed += 1
  except _StopRequested:
    stopped = True
    print("\nStop requested — ending the run.")

  print(f"\n{timer.summary()}")
  session.finish()
  print("\nCurriculum training complete.")
  emit({"type": "done", "stopped": stopped, "rounds_completed": rounds_completed})


def _save_levels_jsonl(
  path: Path,
  levels: list[mummymaze_rust.Level],
) -> None:
  """Save levels as JSONL (one JSON-serialized level per line)."""
  with open(path, "w") as f:
    for level in levels:
      f.write(level.to_json() + "\n")


def _get_val_levels(
  datasets: dict,
  sources: dict,
  grid_size: int,
  maze_dir: Path,
) -> list[mummymaze_rust.Level]:
  """Extract real validation levels for a grid size as Rust Level objects."""
  if grid_size not in datasets or grid_size not in sources:
    return []

  ds = datasets[grid_size]
  bank = ds.bank
  val_set = set(int(x) for x in np.array(bank.val_indices))
  src_list = sources[grid_size]

  # Group by file to avoid re-parsing
  by_file: dict[str, list[tuple[int, int]]] = {}
  for idx in val_set:
    if idx < len(src_list):
      stem, sub = src_list[idx]
      by_file.setdefault(stem, []).append((sub, idx))

  levels = []
  for stem, entries in by_file.items():
    try:
      all_in_file = mummymaze_rust.parse_file(str(maze_dir / f"{stem}.dat"))
      for sub, _idx in entries:
        if sub < len(all_in_file):
          levels.append(all_in_file[sub])
    except Exception:
      continue

  return levels


def _empty_curriculum_datasets(
  real_datasets: dict,
  grid_size: int,
) -> dict:
  """Build a gs=6-only dataset dict with zero training states.

  Keeps the LevelBank (needed for obs computation when augment_dataset
  appends GA levels) but clears all state arrays and masks. The first
  augment_dataset call populates it with GA-generated training data.
  """
  real_ds = real_datasets[grid_size]
  bank = real_ds.bank

  empty = BCDataset(
    grid_size=grid_size,
    n_levels=bank.n_levels,
    n_states=0,
    bank=bank,
    state_tuples=jnp.zeros((0, 12), dtype=jnp.int32),
    action_targets=jnp.zeros((0, 5), dtype=jnp.float32),
    level_idx=jnp.zeros(0, dtype=jnp.int32),
    train_mask=jnp.zeros(0, dtype=jnp.bool_),
    val_mask=jnp.zeros(0, dtype=jnp.bool_),
  )
  return {grid_size: empty}


def _round_end_event(
  round_idx: int,
  levels: list[mummymaze_rust.Level],
  levels_path: Path | None,
  timings: dict[str, float],
  threshold_reached: bool,
  epochs_in_round: int,
) -> dict:
  """The `round_end` event: the levels made at the round's end, and its timings."""
  return {
    "type": "round_end",
    "round": round_idx,
    "levels": [lev.to_json() for lev in levels],
    "levels_path": str(levels_path) if levels_path else None,
    "timings": timings,
    "threshold_reached": threshold_reached,
    "epochs_in_round": epochs_in_round,
  }
