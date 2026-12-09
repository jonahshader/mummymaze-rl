"""Curriculum training on grid size 6: train on GA levels at the policy's frontier.

Trains a policy on generated levels, from scratch or from `checkpoint`. The
real validation levels are held out and are the goal metric. Each round:
  1. Train until mean win prob on the round's held-out levels reaches the
     threshold, each epoch on a fixed-size sample of the GA levels' states
     so far plus a replay sample of the real training levels' states
  2. Run the multi-GA to generate new levels at `target_log_wp` policy win
     prob, each run aiming at the solution length and state count of a real
     level and continuing from its population of the round before
  3. Add the new levels to the dataset
  4. Repeat

With `level_source="real"` no GA runs: step 2 draws real training levels
instead (`curriculum_loop`'s docstring), a control for the GA's levels.

Design, and the commands and results of past runs: docs/CURRICULUM_TRAINING.md.
Run from the command line by `experiments/curriculum_gs6.py`, and from the
viewer through `ws_server.py`'s `curriculum` message.

The validation levels are the real validation split's levels that have a
solution (168 of 176 at grid size 6). A mean win prob counts a level the
policy cannot win at all as 0. The `*_nonzero` fields leave such levels out,
as every number recorded before 2026-12-07 did, and exist only to compare
with those.

Events passed to `on_event` (plain JSON-serializable dicts, keyed by "type"):
  phase           round (None before round 0), phase: "initial_levels" |
                  "training" | "evaluating" | "ga"
  ga_generation   round (None for the initial GA), generation, generations,
                  best_fitness, avg_fitness, solvable_rate, total_pop
  initial_levels  source ("ga" | "real" | "random"), levels (Level.to_json() strings),
                  levels_path (str | None), n_val_levels, n_holdout, ga_stats
  baseline        val_mean_win_prob, val_mean_win_prob_nonzero, n_val_zero:
                  the starting model on the validation levels, before training
  round_start     round, n_rounds, n_round_levels, n_holdout, n_total_states
                  (GA training states, the pool an epoch draws from)
  eval            round, epoch_in_round (0-based), epoch (cumulative epochs
                  trained this run), round_mean_win_prob (the threshold
                  metric: on the round's held-out levels, or on its training
                  levels when nothing is held out), round_train_win_prob,
                  val_mean_win_prob, val_mean_win_prob_nonzero, n_val_zero,
                  win_prob_threshold, and the epoch's sizes: n_epoch_ga_states,
                  n_epoch_real_states, n_epoch_states (their sum),
                  n_total_states (the pool)
  round_end       round, levels (the GA levels made at this round's end, empty
                  on the last round), levels_path (str | None), timings
                  ({section: seconds} for this round), threshold_reached,
                  epochs_in_round, ga_stats, n_runs_returned (how many GA
                  runs returned a level), return_distance_median (median
                  `level_distance` of a returned level from its run's
                  nearest earlier one, None when no run had one); the last
                  two are None on the last round. With `level_source="real"`
                  `levels` are the real levels drawn, `n_runs_returned` how
                  many, and `ga_stats` and `return_distance_median` None
  done            stopped (bool), rounds_completed

With `level_source="real"` there are no `ga_generation` events and no "ga"
phase.

`ga_stats` is None or {bfs_moves_median, n_states_median}: the solution
length and state count of the levels a GA returned.
"""

import dataclasses
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
import mummymaze_rust
import numpy as np
import optax

from src.env.types import MAX_TRAPS
from src.train.augment import augment_dataset, dihedral_variants
from src.train.dataset import BCDataset, real_levels, solvable
from src.train.ga import (
  Individual,
  MultiGAGenerationResult,
  compute_policy_win_probs_batched,
  run_multi_ga,
)
from src.train.lambda_weights import LevelLambdas
from src.train.seeds import derive_seed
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
  n_rounds: int = 200,
  epochs_per_eval: int = 1,
  win_prob_threshold: float = 0.75,
  max_epochs_per_round: int = 50,
  target_log_wp: float = -0.3,
  n_random_levels: int = 1024,
  ga_generations: int = 20,
  ga_pop_size: int = 16,
  n_ga_runs: int = 64,
  level_source: Literal["ga", "real"] = "ga",
  ga_structure_weight: float = 1.0,
  ga_stratified_targets: bool = True,
  ga_carry_over: bool = True,
  ga_min_return_distance: int = 8,
  ga_restart_empty_runs: bool = True,
  ga_novelty_weight: float = 0.3,
  holdout_frac: float = 0.25,
  real_replay_ratio: float = 1.0,
  epoch_ga_states: int | None = 100_000,
  dihedral_augment: bool = True,
  state_weighting: str = "uniform",
  batch_size: int = 2048,
  lr: float = 3e-4,
  weight_decay: float = 0.01,
  arch: str = "cnn",
  hparams: dict[str, object] | None = None,
  checkpoint: Path | None = None,
  checkpoint_dir: Path | None = None,
  wandb_project: str | None = None,
  reporter: MetricsReporter | None = None,
  on_event: EventFn | None = None,
  stop_flag: threading.Event | None = None,
) -> None:
  """Run curriculum training.

  The defaults are the recommended settings, and those of
  `experiments/curriculum_gs6.py` and the viewer's Curriculum tab: run 2's
  sizes (docs/CURRICULUM_TRAINING.md), which every run since has used. The
  model is the exception: `arch`, `hparams` and `checkpoint` are the
  caller's, and must agree with each other. A new model is a
  `CanonicalPolicy` unless `hparams` says `canonical: False`; a checkpoint's
  model is whichever its file says.

  `max_epochs_per_round` counts evaluations: each one follows
  `epochs_per_eval` epochs of training.

  What shapes the levels and the training, each with the value that turns it
  off (all off is the loop as runs 1 to 3 ran it):
    ga_structure_weight  Weight of the distance, in decades, between a
      level's solution length and state count and those of the real level
      its GA run aims at. 0 scores a level on policy win prob alone.
    ga_stratified_targets  The runs' real levels are drawn one from each of
      `n_ga_runs` equal-count strata of the real training levels' solution
      lengths (`ga_size_targets`), so that every seed's targets
      cover the real spread. False draws them independently, which gave
      seed 0 a median target of 11 moves against the real levels' 20.
      Either way a run keeps its target for the whole run.
    ga_carry_over  Each GA run continues from its population of the round
      before, with `n_random_levels` fresh random levels dealt in. False
      starts every round from the random levels alone.
    ga_min_return_distance  With `ga_carry_over`, a run returns its best
      level that is at least this far (`level_distance`) from every level
      it returned before. A run with none returns nothing that round and,
      with `ga_restart_empty_runs`, starts the next from the fresh random
      levels alone. 0 lets a run return a small edit of its last level, as
      before.
    ga_restart_empty_runs  A run that returns nothing drops its population.
      False keeps it: the run carries it into the next round and tries
      again, as a run that returned a level does.
    ga_novelty_weight  With `ga_carry_over` and `ga_min_return_distance`,
      a level's fitness inside a GA run is lowered by `novelty_penalty`:
      the weight times max(0, 1 - d / ga_min_return_distance), d its
      `level_distance` from the nearest level its run returned before, and
      nothing for a run that has returned none. It pushes a population away
      from its run's earlier levels while it evolves; which level a run
      returns is still decided by `pick_returns`, over the penalized
      fitness. The fitness's other terms are in decades: |log10 policy win
      prob - target_log_wp|, plus `ga_structure_weight` times the
      |log10| ratios of solution length and of state count to the run's
      target. A weight of 0.3 makes a copy of an earlier level cost as much
      as a win prob a factor of 2 off target (0.25 or 1.0 for a 0.5
      target) or, at structure weight 1, a level half or twice its
      target's length; 1 as much as a factor of 10. 0.3, the default, is
      the only weight tried: with it 61 to 64 of 64 runs returned a level a
      round where the restart alone gave 41 to 47. 0 adds nothing, as
      before.
    holdout_frac  Share of each round's levels kept out of training until
      the next round; the threshold is checked on them. 0 checks it on the
      levels just trained on.
    real_replay_ratio  Real training states sampled into each epoch per GA
      training state in it. 0 trains on GA levels alone.
    epoch_ga_states  GA training states in each epoch: a sample without
      replacement of all accumulated so far, or all of them while there are
      fewer, drawn afresh with the replay sample before each
      `epochs_per_eval` epochs. Below the 147,908 real training states it keeps
      replay at `real_replay_ratio` and epochs from growing with the round.
      0 or None trains on every GA state every epoch.
    dihedral_augment  Train on each GA level's 180° rotation and two mirrors
      too (`dihedral_variants`).

  `state_weighting` sets how much each GA training state counts in the BC
  loss. "uniform" counts every state the same. "lambda" weights each by its
  λ under the current policy (`src/train/lambda_weights.py`): the expected
  number of visits to the state in an episode from its level's start, the
  adjoint of the level's win-probability solve. λ is clipped at its 99th
  percentile, floored at 1% of that and scaled to mean 1 over the GA training
  states, and recomputed before every `epochs_per_eval` block of training.
  Real replay states keep weight 1, so the GA states' share of the loss is
  unchanged. The weight scales the state's soft target, which scales its
  cross-entropy and leaves top-1 accuracy as it was; the logged training
  loss is the weighted one.

  `level_source="real"` is the control arm: real levels in place of
  generated ones, and no GA. Wherever the loop takes the levels a multi-GA
  returns (the GA before round 0, with a `checkpoint`, and the GA after each
  round) it draws `n_ga_runs` of the solvable real gs=6 training levels
  instead, the set the GA's size targets come from (`draw_real_levels`):
  uniformly, without replacement across the whole run, so that a level is
  drawn at most once, by a generator seeded by the run's `seed` and the
  round. It raises once the training levels left are fewer than
  `n_ga_runs`. From there the drawn levels are treated exactly as GA levels
  are: `holdout_frac` of them held out, joining the pool, with
  `dihedral_augment` their variants, drawn into epochs by
  `epoch_ga_states` with `real_replay_ratio` replay on top, the threshold
  read on the held-out ones, saved to `levels/round_*.jsonl` with `ga_run`
  the level's place in the draw and no target. A drawn real level is then
  in the pool, with its variants, and also in the real training states the
  replay sample is drawn from. So the arm matches the GA arm in epochs,
  augmentation and schedule, and closely in gradient steps, since GA levels
  are sized to real ones, while adding no level the starting checkpoint
  has not trained on. The GA's knobs are unused, but `n_random_levels`
  still sizes the random levels of a cold start (no `checkpoint`).

  `weight_decay` is AdamW's; 0 is plain Adam.

  `stop_flag` is checked between epochs, rounds and phases, and is passed to
  the GA, which checks it each generation. A run that stops discards the
  levels of a GA it interrupted. Training stops mid-epoch only through a
  `reporter` whose `check_command()` returns "stop", such as a
  `WebSocketReporter` built on the same flag.
  """
  if state_weighting not in ("uniform", "lambda"):
    raise ValueError(f"state_weighting must be uniform or lambda: {state_weighting!r}")
  if level_source not in ("ga", "real"):
    raise ValueError(f"level_source must be ga or real: {level_source!r}")
  grid_size = GRID_SIZE
  total_round_epochs = n_rounds * max_epochs_per_round
  knobs: dict[str, object] = {
    "mode": "curriculum",
    "n_rounds": n_rounds,
    "epochs_per_eval": epochs_per_eval,
    "win_prob_threshold": win_prob_threshold,
    "max_epochs_per_round": max_epochs_per_round,
    "target_log_wp": target_log_wp,
    "n_random_levels": n_random_levels,
    "ga_generations": ga_generations,
    "ga_pop_size": ga_pop_size,
    "n_ga_runs": n_ga_runs,
    "level_source": level_source,
    "ga_structure_weight": ga_structure_weight,
    "ga_stratified_targets": ga_stratified_targets,
    "ga_carry_over": ga_carry_over,
    "ga_min_return_distance": ga_min_return_distance,
    "ga_restart_empty_runs": ga_restart_empty_runs,
    "ga_novelty_weight": ga_novelty_weight,
    "holdout_frac": holdout_frac,
    "real_replay_ratio": real_replay_ratio,
    "epoch_ga_states": epoch_ga_states,
    "dihedral_augment": dihedral_augment,
    "state_weighting": state_weighting,
    "weight_decay": weight_decay,
    "checkpoint": str(checkpoint) if checkpoint else None,
  }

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
    optax.adamw(lr, weight_decay=weight_decay) if weight_decay else optax.adam(lr),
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
    wandb_config=knobs,
    checkpoint_dir=checkpoint_dir,
    reporter=reporter,
    schedule_epochs=total_round_epochs,
    optimizer=constant_optimizer,
  )
  if checkpoint_dir is not None:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    recorded = knobs | {"seed": seed, "batch_size": batch_size, "lr": lr}
    # The session's hparams, not the argument: they carry `canonical`, from
    # the checkpoint or from the default for a new model.
    recorded |= {"arch": session.config.arch, "hparams": session.config.hparams}
    (checkpoint_dir / "curriculum_config.json").write_text(
      json.dumps(recorded, indent=2) + "\n"
    )

  state = session.state
  timer = SectionTimer()
  stopped = False
  rounds_completed = 0
  rng = np.random.default_rng(seed)

  def evaluate(levels: list[mummymaze_rust.Level]) -> tuple[float, float, int]:
    """Mean policy win prob over `levels`: (counting zeros, leaving them out, zeros)."""
    if not levels:
      return 0.0, 0.0, 0
    log_wps = compute_policy_win_probs_batched(levels, state.model, grid_size)
    won = [10**lwp for lwp in log_wps if lwp > float("-inf")]
    n_zero = len(log_wps) - len(won)
    nonzero = float(np.mean(won)) if won else 0.0
    return float(np.sum(won)) / len(log_wps), nonzero, n_zero

  try:
    check_stop()

    # The real levels: the validation split is the goal metric, never
    # trained on. The training split is replayed and sets the GA's targets.
    real_ds = session.datasets[grid_size]
    bank = real_ds.bank
    real_sources = session.sources[grid_size]
    # A level with no solution scores 0 under any policy, so it is left out
    # of the validation set: the bank keeps such levels, with no states.
    val_split = real_levels(real_sources, bank.val_indices, maze_dir)
    val_levels_gs6 = solvable(val_split)
    print(
      f"Validation set: {len(val_levels_gs6)} real gs={grid_size} levels "
      f"({len(val_split) - len(val_levels_gs6)} with no solution left out)"
    )
    real_train_states = np.flatnonzero(np.asarray(real_ds.train_mask))

    # The working dataset keeps the real states, with none marked as
    # training: `train_mask` is then exactly the GA states, and each epoch
    # adds its replay sample on top.
    datasets = {
      grid_size: dataclasses.replace(
        real_ds, train_mask=jnp.zeros_like(real_ds.train_mask)
      )
    }
    sources = {grid_size: real_sources}

    def n_ga_states() -> int:
      return int(datasets[grid_size].train_mask.sum())

    # The GA levels in the dataset, for their states' λ weights
    lambdas = LevelLambdas(grid_size) if state_weighting == "lambda" else None

    def add_levels(levels: list[mummymaze_rust.Level]) -> None:
      """Add GA levels, and with `dihedral_augment` their variants, to the dataset."""
      nonlocal datasets
      if dihedral_augment:
        levels = levels + [v for lev in levels for v in dihedral_variants(lev)]
      n_levels_before = datasets[grid_size].n_levels
      datasets = augment_dataset(datasets, levels)
      if lambdas is not None:
        lambdas.add(datasets[grid_size], n_levels_before, levels)

    def epoch_datasets() -> tuple[dict[int, BCDataset], dict[str, int]]:
      """This epoch's training set, and its sizes: the GA states drawn from
      the pool (all of them without a budget) plus the replay sample, the GA
      states' targets scaled by their weights."""
      ds = datasets[grid_size]
      mask, sizes = epoch_train_mask(
        np.asarray(ds.train_mask),
        real_train_states,
        epoch_ga_states,
        real_replay_ratio,
        rng,
      )
      ds = dataclasses.replace(ds, train_mask=jnp.asarray(mask))
      if lambdas is not None:
        with timer("lambda_weights"):
          t0 = time.perf_counter()
          weights = lambdas.weights(state.model)
          rows = lambdas.rows
          # Every GA state, and nothing else, gets a weight.
          assert len(rows) == n_ga_states()
          assert bool(np.asarray(datasets[grid_size].train_mask)[rows].all())
          scale = np.ones(ds.n_states, dtype=np.float32)
          scale[rows] = weights
          ds = dataclasses.replace(
            ds, action_targets=ds.action_targets * jnp.asarray(scale)[:, None]
          )
        print(
          f"  λ weights: {len(rows)} GA states in {time.perf_counter() - t0:.1f}s, "
          f"{np.mean(np.isclose(weights, 0.01 * weights.max())):.0%} at the floor, "
          f"max {weights.max():.1f}, {lambdas.n_unsolved} levels unsolved"
        )
      return {grid_size: ds}, sizes

    # --- GA: one fitness expression per run, and what carries over ---
    fitness_expr = f"-abs(log_policy_win_prob - ({target_log_wp}))"
    run_exprs: list[str] | None = None
    # Each run's (solution length, state count) target, when it has one
    targets: list[tuple[int, int]] | None = None
    if ga_structure_weight > 0 and level_source == "ga":
      real_train = real_levels(real_sources, bank.train_indices, maze_dir)
      # Of the solvable ones: BFS evaluation leaves out the others.
      shapes = [
        (e["bfs_moves"], e["n_states"])
        for e in mummymaze_rust.ga_evaluate_batch(real_train)
      ]
      targets = ga_size_targets(
        shapes, n_ga_runs, stratified=ga_stratified_targets, seed=seed, rng=rng
      )
      run_exprs = [
        fitness_expr
        + f" - {ga_structure_weight} * (abs(log(bfs_moves / {bfs}))"
        + f" + abs(log(n_states / {n_st})))"
        for bfs, n_st in targets
      ]
      if checkpoint_dir is not None:
        (checkpoint_dir / "ga_targets.json").write_text(
          json.dumps(
            [
              {"run": i, "bfs_moves": bfs, "n_states": n_st}
              for i, (bfs, n_st) in enumerate(targets)
            ],
            indent=2,
          )
          + "\n"
        )

    def run_novelty_penalty(run: int, levels: list[mummymaze_rust.Level]) -> np.ndarray:
      """The novelty penalty of a run's levels against what it returned so far."""
      return novelty_penalty(
        np.stack([level_vector(lev) for lev in levels]),
        returned[run],
        ga_min_return_distance,
        ga_novelty_weight,
      )

    # Without carry-over or a minimum the penalty would be 0 everywhere.
    novelty_on = ga_novelty_weight > 0 and ga_carry_over and ga_min_return_distance > 0
    fitness_penalty = run_novelty_penalty if novelty_on else None
    carried: list[list[mummymaze_rust.Level]] | None = None
    # The fingerprints of every level returned so far, and each run's
    # returned levels as `level_vector`s
    used: set[int] = set()
    returned: list[list[np.ndarray]] = [[] for _ in range(n_ga_runs)]

    def run_ga(
      round_idx: int | None,
      on_generation: Callable[[MultiGAGenerationResult], None],
    ) -> tuple[list[Individual], list[int], list[int]]:
      """One multi-GA: the levels it returns, at most one per run and none
      seen before, the run that returned each, and each returned level's
      distance from the nearest level its run returned before (for the runs
      that had returned one)."""
      nonlocal carried
      random_seed, ga_seed = round_seeds(seed, round_idx)
      seed_levels = mummymaze_rust.generate_random_solvable(
        n_random_levels,
        grid_size=grid_size,
        seed=random_seed,
      )
      result = run_multi_ga(
        n_ga_runs,
        seed_levels,
        model=state.model,
        grid_size=grid_size,
        pop_size=ga_pop_size,
        generations=ga_generations,
        fitness_expr=fitness_expr,
        per_run_fitness_exprs=run_exprs,
        per_run_seeds=carried,
        per_run_fitness_penalty=fitness_penalty,
        seed=ga_seed,
        on_generation=on_generation,
        stop_flag=stop_flag,
      )
      # An interrupted GA's levels are not the round's levels: discard them.
      check_stop()
      if not ga_carry_over:
        # A run has a best level exactly when its population is not empty.
        runs = [i for i, pop in enumerate(result.populations) if pop]
        assert len(runs) == len(result.best_per_run)
        return result.best_per_run, runs, []
      carried = [[ind.level for ind in pop] for pop in result.populations]
      # A run that carries over can return a level it returned before, or a
      # small edit of one: take each run's best level that qualifies.
      picks, distances = pick_returns(
        result.populations, returned, used, ga_min_return_distance
      )
      if ga_min_return_distance > 0 and ga_restart_empty_runs:
        # A run with no level far enough from its earlier ones holds a
        # cluster around them: it starts the next round from random levels.
        carried = [c if p is not None else [] for c, p in zip(carried, picks)]
      returning = [(i, p) for i, p in enumerate(picks) if p is not None]
      return [p for _, p in returning], [i for i, _ in returning], distances

    # The control's levels: the solvable real training levels not yet drawn
    undrawn: list[mummymaze_rust.Level] = []
    if level_source == "real":
      undrawn = solvable(real_levels(real_sources, bank.train_indices, maze_dir))

    def draw_real(round_idx: int | None) -> list[mummymaze_rust.Level]:
      """`n_ga_runs` real training levels none drawn before."""
      nonlocal undrawn
      drawn, undrawn = draw_real_levels(undrawn, n_ga_runs, seed, round_idx)
      print(f"  Drew {len(drawn)} real training levels, {len(undrawn)} left")
      return drawn

    def split_holdout(
      levels: list[mummymaze_rust.Level],
    ) -> tuple[list[mummymaze_rust.Level], list[mummymaze_rust.Level]]:
      """(levels to train on now, levels held out until the next round)."""
      n_hold = round(holdout_frac * len(levels))
      if n_hold == 0:
        return levels, []
      held = set(rng.choice(len(levels), size=n_hold, replace=False).tolist())
      return (
        [lev for i, lev in enumerate(levels) if i not in held],
        [lev for i, lev in enumerate(levels) if i in held],
      )

    # --- Initial levels: GA-generated when resuming, random otherwise ---
    emit({"type": "phase", "round": None, "phase": "initial_levels"})
    initial_stats: dict[str, float] | None = None
    initial_runs: list[int] | None = None
    if checkpoint is not None and level_source == "real":
      print("\nResuming from checkpoint — drawing real levels for initial levels...")
      initial_levels = draw_real(None)
      initial_runs = list(range(len(initial_levels)))
    elif checkpoint is not None:
      # Warm model — go straight to GA for initial level generation
      print("\nResuming from checkpoint — running multi-GA for initial levels...")
      individuals, initial_runs, _ = run_ga(None, ga_generation_fn(None))
      initial_levels = [ind.level for ind in individuals]
      initial_stats = _ga_stats(individuals)
      print(f"  Multi-GA: {len(initial_levels)} levels")
    else:
      # Cold start — random levels
      n_rand = n_random_levels
      print(f"\nGenerating {n_rand} random solvable levels (gs={grid_size})...")
      t0 = time.time()
      initial_levels = mummymaze_rust.generate_random_solvable(
        n_random_levels,
        grid_size=grid_size,
        seed=round_seeds(seed, None)[0],
      )
      print(f"  Generated in {time.time() - t0:.1f}s")

    train_levels, held_levels = split_holdout(initial_levels)
    add_levels(train_levels)
    print(f"  Dataset after augment: {n_ga_states()} states (gs={grid_size})")

    # Save initial levels
    levels_dir = checkpoint_dir / "levels" if checkpoint_dir else None
    initial_path: Path | None = None
    if levels_dir:
      levels_dir.mkdir(parents=True, exist_ok=True)
      initial_path = levels_dir / "round_initial.jsonl"
      _save_levels_jsonl(initial_path, initial_levels, initial_runs, targets)
      print(f"  Saved {len(initial_levels)} levels to {initial_path}")

    emit(
      {
        "type": "initial_levels",
        "source": level_source if checkpoint is not None else "random",
        "levels": [lev.to_json() for lev in initial_levels],
        "levels_path": str(initial_path) if initial_path else None,
        "n_val_levels": len(val_levels_gs6),
        "n_holdout": len(held_levels),
        "ga_stats": initial_stats,
      }
    )

    # The starting model on the validation levels: what every later
    # validation number is read against.
    base_val, base_val_nonzero, base_val_zero = evaluate(val_levels_gs6)
    print(
      f"\nBaseline: val_wp={base_val:.4f} "
      f"(val_zero={base_val_zero}, leaving them out {base_val_nonzero:.4f})"
    )
    emit(
      {
        "type": "baseline",
        "val_mean_win_prob": base_val,
        "val_mean_win_prob_nonzero": base_val_nonzero,
        "n_val_zero": base_val_zero,
      }
    )
    if session.log_fn is not None:
      session.log_fn(
        state.global_step,
        {
          "curriculum/val_mean_win_prob": base_val,
          "curriculum/val_mean_win_prob_nonzero": base_val_nonzero,
          "curriculum/n_val_zero": float(base_val_zero),
        },
      )

    # --- Curriculum loop ---
    # The round's levels: `train_levels` are in the dataset, `held_levels`
    # join it when the round ends.
    total_epochs = 0

    for round_idx in range(n_rounds):
      check_stop()
      n_round_levels = len(train_levels) + len(held_levels)
      print(f"\n{'=' * 60}")
      print(f"Round {round_idx}/{n_rounds - 1}")
      print(f"{'=' * 60}")
      emit(
        {
          "type": "round_start",
          "round": round_idx,
          "n_rounds": n_rounds,
          "n_round_levels": n_round_levels,
          "n_holdout": len(held_levels),
          "n_total_states": n_ga_states(),
        }
      )

      # Train until the model masters the round's levels or max epochs
      round_mean = 0.0
      threshold_reached = False
      epochs_in_round = 0
      for epoch_in_round in range(max_epochs_per_round):
        check_stop()
        emit({"type": "phase", "round": round_idx, "phase": "training"})
        train_datasets, epoch_sizes = epoch_datasets()
        print(
          f"  Epoch states: {epoch_sizes['n_epoch_ga_states']} GA "
          f"of {epoch_sizes['n_total_states']} + "
          f"{epoch_sizes['n_epoch_real_states']} real"
        )
        with timer("train"):
          state = train_epochs(
            state,
            session.config,
            train_datasets,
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
        # Threshold check: win prob on THIS ROUND'S levels only, the
        # held-out ones when there are any
        with timer("eval_round"):
          train_mean, _, _ = evaluate(train_levels)
          round_mean = evaluate(held_levels)[0] if held_levels else train_mean

        # Monitoring: win prob on real validation levels (not used for stopping)
        with timer("eval_val"):
          val_mean, val_nonzero, val_zero = evaluate(val_levels_gs6)

        print(
          f"  Epoch {epoch_in_round + 1}: "
          f"round_wp={round_mean:.4f} val_wp={val_mean:.4f} "
          f"(threshold={win_prob_threshold}) "
          f"train_wp={train_mean:.4f} val_zero={val_zero}"
        )
        emit(
          {
            "type": "eval",
            "round": round_idx,
            "epoch_in_round": epoch_in_round,
            "epoch": total_epochs,
            "round_mean_win_prob": round_mean,
            "round_train_win_prob": train_mean,
            "val_mean_win_prob": val_mean,
            "val_mean_win_prob_nonzero": val_nonzero,
            "n_val_zero": val_zero,
            "win_prob_threshold": win_prob_threshold,
            **epoch_sizes,
          }
        )

        if session.log_fn is not None:
          session.log_fn(
            state.global_step,
            {
              "curriculum/round_mean_win_prob": round_mean,
              "curriculum/round_train_win_prob": train_mean,
              "curriculum/val_mean_win_prob": val_mean,
              "curriculum/val_mean_win_prob_nonzero": val_nonzero,
              "curriculum/n_val_zero": float(val_zero),
              "curriculum/round": float(round_idx),
              "curriculum/epoch_in_round": float(epoch_in_round),
              "curriculum/n_round_levels": float(n_round_levels),
            }
            | {f"curriculum/{k}": float(v) for k, v in epoch_sizes.items()},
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
            round_idx,
            [],
            None,
            timer.round_times(),
            threshold_reached,
            epochs_in_round,
            None,
            None,
            None,
          )
        )
        rounds_completed += 1
        continue

      check_stop()
      if level_source == "real":
        # --- The control: real training levels in place of the GA's ---
        round_levels = draw_real(round_idx)
        round_runs = list(range(len(round_levels)))
        ga_stats = None
        distance_median = None
      else:
        # --- GA phase: generate new challenging levels ---
        print(
          f"\n--- Multi-GA Phase "
          f"({n_ga_runs} runs × {ga_pop_size}, "
          f"targeting log_wp={target_log_wp}) ---"
        )
        emit({"type": "phase", "round": round_idx, "phase": "ga"})
        emit_gen = ga_generation_fn(round_idx)

        def _on_gen(r: MultiGAGenerationResult) -> None:
          print(
            f"  Gen {r.generation}: best={r.best_overall.fitness:.3f} "
            f"avg={r.avg_fitness:.3f} pop={r.total_pop} "
            f"solvable={r.solvable_rate:.0%}"
          )
          emit_gen(r)

        # Fresh random levels for the GA each round
        with timer("ga"):
          individuals, round_runs, distances = run_ga(round_idx, _on_gen)

        round_levels = [ind.level for ind in individuals]
        ga_stats = _ga_stats(individuals)
        distance_median = float(np.median(distances)) if distances else None
        print(
          f"  Multi-GA: {len(round_levels)} levels from {n_ga_runs} runs, "
          f"median distance from a run's nearest earlier level {distance_median}"
        )
        if ga_stats is not None:
          print(
            f"  GA levels: median {ga_stats['bfs_moves_median']:.0f} moves, "
            f"{ga_stats['n_states_median']:.0f} states"
          )

      # The levels held out this round are trained on from now on. A GA
      # whose runs all returned nothing leaves the next round no levels.
      joining = held_levels
      train_levels, held_levels = split_holdout(round_levels)
      with timer("augment"):
        add_levels(joining + train_levels)
      print(f"  Dataset after augment: {n_ga_states()} train states (gs={grid_size})")

      round_path: Path | None = None
      if round_levels and levels_dir:
        round_path = levels_dir / f"round_{round_idx:03d}.jsonl"
        _save_levels_jsonl(round_path, round_levels, round_runs, targets)
        print(f"  Saved {len(round_levels)} levels to {round_path}")

      # Log per-round timing
      round_times = timer.round_times()
      timing_str = " | ".join(f"{k}={v:.1f}s" for k, v in round_times.items() if v > 0)
      print(f"  Timing: {timing_str}")

      if session.log_fn is not None:
        round_log = {f"timing/{k}": v for k, v in round_times.items()}
        if ga_stats is not None:
          round_log |= {f"curriculum/ga_{k}": v for k, v in ga_stats.items()}
        round_log["curriculum/ga_n_runs_returned"] = float(len(round_levels))
        if distance_median is not None:
          round_log["curriculum/ga_return_distance_median"] = distance_median
        session.log_fn(state.global_step, round_log)
      emit(
        _round_end_event(
          round_idx,
          round_levels,
          round_path,
          round_times,
          threshold_reached,
          epochs_in_round,
          ga_stats,
          len(round_levels),
          distance_median,
        )
      )
      rounds_completed += 1
  except _StopRequested:
    stopped = True
    print("\nStop requested — ending the run.")
  finally:
    # Also on an exception, so a failed run does not leave wandb open
    session.finish()

  print(f"\n{timer.summary()}")
  print("\nCurriculum training complete.")
  emit({"type": "done", "stopped": stopped, "rounds_completed": rounds_completed})


def level_vector(level: mummymaze_rust.Level) -> np.ndarray:
  """A level as one entry per wall segment (`h_walls` then `v_walls`, the
  border included) and one per entity: the cell of the player, each mummy,
  the scorpion, the gate and the key (-1 when absent), of each trap slot
  (the traps sorted, padded with -1), the exit (side and position), and
  `flip`. `level_distance` counts the entries that differ."""
  d = level.to_dict()
  n = d["grid_size"]

  def cell(p: tuple[int, int] | None) -> int:
    return -1 if p is None else p[0] * n + p[1]

  traps = sorted(cell(t) for t in d["traps"]) + [-1] * (MAX_TRAPS - len(d["traps"]))
  entities = [cell(d[k]) for k in ("player", "mummy1", "mummy2", "scorpion")]
  entities += [cell(d["gate"]), cell(d["key"]), *traps]
  entities += ["NSEW".index(d["exit_side"]) * n + d["exit_pos"], int(d["flip"])]
  return np.array(d["h_walls"] + d["v_walls"] + entities, dtype=np.int32)


def level_distance(a: mummymaze_rust.Level, b: mummymaze_rust.Level) -> int:
  """How many wall segments and entity positions of two levels of one grid
  size differ (`level_vector`): 0 for the same level, 1 for one wall added or
  removed or one entity moved."""
  return int((level_vector(a) != level_vector(b)).sum())


def novelty_penalty(
  vectors: np.ndarray,
  earlier: list[np.ndarray],
  min_distance: int,
  weight: float,
) -> np.ndarray:
  """`weight * max(0, 1 - d / min_distance)` for each row of `vectors`
  (`level_vector`s), d its distance from the nearest of `earlier`: `weight`
  for a copy of an earlier level, falling linearly to 0 at `min_distance`.
  All 0 when `earlier` is empty or `min_distance` is 0."""
  if not earlier or min_distance <= 0:
    return np.zeros(len(vectors))
  nearest = (vectors[:, None, :] != np.stack(earlier)[None, :, :]).sum(axis=2).min(1)
  return weight * np.maximum(0.0, 1.0 - nearest / min_distance)


def pick_returns(
  populations: list[list[Individual]],
  returned: list[list[np.ndarray]],
  used: set[int],
  min_distance: int,
) -> tuple[list[Individual | None], list[int]]:
  """Each run's best level that may be returned, or None where none may.

  A level may be returned if no run has returned it before (its fingerprint
  is not in `used`) and it is at least `min_distance` from every level its
  own run has returned (`returned[run]`, as `level_vector`s). Records each
  pick in `used` and `returned`. Also gives each pick's distance from its
  run's nearest earlier level, for the runs that had one.
  """
  picks: list[Individual | None] = []
  distances: list[int] = []
  for population, earlier in zip(populations, returned):
    pick = None
    for ind in sorted(population, key=lambda x: x.fitness, reverse=True):
      if ind.level.fingerprint() in used:
        continue
      vec = level_vector(ind.level)
      nearest = int((np.stack(earlier) != vec).sum(axis=1).min()) if earlier else None
      if nearest is not None and nearest < min_distance:
        continue
      used.add(ind.level.fingerprint())
      earlier.append(vec)
      if nearest is not None:
        distances.append(nearest)
      pick = ind
      break
    picks.append(pick)
  return picks, distances


def ga_size_targets(
  shapes: list[tuple[int, int]],
  n_runs: int,
  *,
  stratified: bool,
  seed: int,
  rng: np.random.Generator,
) -> list[tuple[int, int]]:
  """One (solution length, state count) target per GA run, from the real
  levels' `shapes`.

  Stratified, the shapes are sorted by solution length, ties by state count,
  and cut into `n_runs` strata of equal count (to within one), and each run
  gets a level drawn from its own stratum by a generator of its own under
  `seed`: together the targets cover the real levels' spread, where
  independent draws can leave whole stretches of it out. Otherwise each is
  an independent draw from `rng`, the loop's generator, as before.
  """
  if not stratified:
    return [shapes[i] for i in rng.integers(len(shapes), size=n_runs)]
  strata_rng = np.random.default_rng(derive_seed(seed, "ga_targets"))
  order = sorted(range(len(shapes)), key=lambda i: shapes[i])
  return [shapes[strata_rng.choice(s)] for s in np.array_split(order, n_runs)]


def draw_real_levels(
  undrawn: list[mummymaze_rust.Level],
  n: int,
  seed: int,
  round_idx: int | None,
) -> tuple[list[mummymaze_rust.Level], list[mummymaze_rust.Level]]:
  """(`n` of `undrawn`, drawn uniformly without replacement, the rest).

  The generator is seeded by `seed` and `round_idx` (None for the levels
  before round 0), so a run's draws repeat with its seed, and each round's
  is its own. Raises when fewer than `n` are left.
  """
  if len(undrawn) < n:
    raise ValueError(
      f"{len(undrawn)} real training levels left undrawn, fewer than the {n} "
      "a round draws: the run has used up the training set"
    )
  index = -1 if round_idx is None else round_idx
  rng = np.random.default_rng(derive_seed(seed, "real_levels", index))
  picks = rng.choice(len(undrawn), size=n, replace=False).tolist()
  taken = set(picks)
  return (
    [undrawn[i] for i in picks],
    [lev for i, lev in enumerate(undrawn) if i not in taken],
  )


def epoch_train_mask(
  ga_mask: np.ndarray,
  real_rows: np.ndarray,
  epoch_ga_states: int | None,
  real_replay_ratio: float,
  rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, int]]:
  """An epoch's training rows, and its sizes for the `eval` event.

  `ga_mask` marks the pool of GA training states. Of them `epoch_ga_states`
  are drawn without replacement, or all while there are no more than that
  or it is 0 or None; then `real_replay_ratio` real states per GA state
  drawn, from `real_rows`, as many as there are at most.
  """
  pool = np.flatnonzero(ga_mask)
  mask = ga_mask.copy()
  if epoch_ga_states and len(pool) > epoch_ga_states:
    mask[:] = False
    mask[rng.choice(pool, size=epoch_ga_states, replace=False)] = True
  n_ga = int(mask.sum())
  n_real = min(len(real_rows), round(real_replay_ratio * n_ga))
  if n_real > 0:
    mask[rng.choice(real_rows, size=n_real, replace=False)] = True
  return mask, {
    "n_epoch_ga_states": n_ga,
    "n_epoch_real_states": n_real,
    "n_epoch_states": n_ga + n_real,
    "n_total_states": len(pool),
  }


def _save_levels_jsonl(
  path: Path,
  levels: list[mummymaze_rust.Level],
  runs: list[int] | None = None,
  targets: list[tuple[int, int]] | None = None,
) -> None:
  """Save levels as JSONL, one `Level.to_json()` per line.

  With `runs`, the GA run that returned each level, each line also carries
  it as `ga_run`, and with `targets` (one per run) that run's target as
  `ga_target_bfs_moves` and `ga_target_n_states`. `Level.from_json` and the
  viewer's `--levels` loader read such a line as the level, ignoring the
  keys they do not know.
  """
  with open(path, "w") as f:
    for i, level in enumerate(levels):
      line = level.to_json()
      if runs is not None:
        extra: dict[str, int] = {"ga_run": runs[i]}
        if targets is not None:
          bfs, n_st = targets[runs[i]]
          extra |= {"ga_target_bfs_moves": bfs, "ga_target_n_states": n_st}
        line = json.dumps(json.loads(line) | extra, separators=(",", ":"))
      f.write(line + "\n")


def round_seeds(seed: int, round_idx: int | None) -> tuple[int, int]:
  """Seeds for a round's random levels and for its GA, under the run's `seed`.

  `round_idx` is None for the initial levels, before round 0. Hashed, so
  that neither two rounds of a run nor two runs with adjacent seeds draw
  the same random levels or mutations (`seeds.py`).
  """
  index = -1 if round_idx is None else round_idx
  return (
    derive_seed(seed, "random_levels", index),
    derive_seed(seed, "ga", index),
  )


def _ga_stats(individuals: list[Individual]) -> dict[str, float] | None:
  """Median solution length and state count of the levels a GA returned."""
  if not individuals:
    return None
  return {
    "bfs_moves_median": float(np.median([ind.bfs_moves for ind in individuals])),
    "n_states_median": float(np.median([ind.n_states for ind in individuals])),
  }


def _round_end_event(
  round_idx: int,
  levels: list[mummymaze_rust.Level],
  levels_path: Path | None,
  timings: dict[str, float],
  threshold_reached: bool,
  epochs_in_round: int,
  ga_stats: dict[str, float] | None,
  n_runs_returned: int | None,
  return_distance_median: float | None,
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
    "ga_stats": ga_stats,
    "n_runs_returned": n_runs_returned,
    "return_distance_median": return_distance_median,
  }
