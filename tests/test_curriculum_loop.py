"""The curriculum loop at tiny settings: its events, its files, and its stop flag."""

import json
import threading
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import mummymaze_rust
import numpy as np
import pytest

from src.train.augment import augment_dataset, dihedral_variants
from src.train.curriculum_loop import (
  curriculum_loop,
  draw_real_levels,
  epoch_train_mask,
  ga_size_targets,
  level_distance,
  level_vector,
  novelty_penalty,
  pick_returns,
)
from src.train.dataset import BCDataset, load_bc_dataset, real_levels, solvable
from src.train.ga import Individual, run_multi_ga
from src.train.lambda_weights import LevelLambdas, uniform_where_unsolved

TINY = dict(
  seed=0,
  n_rounds=2,
  max_epochs_per_round=2,
  # Unreachable, so every round runs to its epoch cap and the event count is fixed.
  win_prob_threshold=1.1,
  n_random_levels=12,
  ga_generations=2,
  ga_pop_size=8,
  n_ga_runs=3,
  batch_size=64,
  arch="cnn",
)


# The settings that shape levels and training, each turned off: the loop as it
# ran before 2026-12-07.
LEGACY: dict[str, object] = dict(
  ga_structure_weight=0.0,
  ga_carry_over=False,
  ga_novelty_weight=0.0,
  holdout_frac=0.0,
  real_replay_ratio=0.0,
  epoch_ga_states=0,
  dihedral_augment=False,
  weight_decay=0.0,
)


def _run(
  tmp_path: Path,
  stop_on: str | None = None,
  overrides: dict[str, object] | None = None,
) -> list[dict]:
  """Run the loop, returning its events. Sets the stop flag at the first event
  of type `stop_on`."""
  events: list[dict] = []
  stop = threading.Event()

  def on_event(event: dict) -> None:
    json.dumps(event)  # must be JSON-serializable as sent
    events.append(event)
    if event["type"] == stop_on:
      stop.set()

  curriculum_loop(
    Path("mazes"),
    checkpoint_dir=tmp_path,
    on_event=on_event,
    stop_flag=stop,
    **(TINY | (overrides or {})),  # type: ignore[arg-type]
  )
  return events


def test_events_and_level_files(tmp_path: Path) -> None:
  events = _run(tmp_path)
  # Phase events are interleaved everywhere; check them separately.
  phases = [(e["round"], e["phase"]) for e in events if e["type"] == "phase"]
  assert phases == [
    (None, "initial_levels"),
    (0, "training"),
    (0, "evaluating"),
    (0, "training"),
    (0, "evaluating"),
    (0, "ga"),
    (1, "training"),
    (1, "evaluating"),
    (1, "training"),
    (1, "evaluating"),
  ]

  rest = [e for e in events if e["type"] != "phase"]
  assert [e["type"] for e in rest] == [
    "initial_levels",
    "baseline",
    "round_start",
    "eval",
    "eval",
    *["ga_generation"] * 3,  # generation 0 is the seeded population
    "round_end",
    "round_start",
    "eval",
    "eval",
    "round_end",
    "done",
  ]
  init, base, r0, e0, e1, g0, g1, g2, end0, r1, e2, e3, end1, done = rest

  assert init["source"] == "random"
  assert len(init["levels"]) == 12
  assert init["levels_path"] == str(tmp_path / "levels" / "round_initial.jsonl")
  # The 176 levels of the validation split, less the 8 with no solution
  assert init["n_val_levels"] == 168
  assert init["n_holdout"] == 3  # a quarter of the 12
  assert init["ga_stats"] is None  # random levels, not a GA's

  # The untrained model on the validation levels, before any training.
  assert 0.0 <= base["val_mean_win_prob"] <= base["val_mean_win_prob_nonzero"] <= 1.0
  assert 0 <= base["n_val_zero"] <= 168

  assert r0 == {
    "type": "round_start",
    "round": 0,
    "n_rounds": 2,
    "n_round_levels": 12,
    "n_holdout": 3,
    "n_total_states": r0["n_total_states"],
  }
  assert r0["n_total_states"] > 0

  for ev, rnd, in_round, cumulative in [
    (e0, 0, 0, 1),
    (e1, 0, 1, 2),
    (e2, 1, 0, 3),
    (e3, 1, 1, 4),
  ]:
    assert ev["round"] == rnd
    assert ev["epoch_in_round"] == in_round
    assert ev["epoch"] == cumulative
    assert 0.0 <= ev["round_mean_win_prob"] <= 1.0
    assert 0.0 <= ev["round_train_win_prob"] <= 1.0
    # A level the policy cannot win counts as 0 in the mean.
    assert 0.0 <= ev["val_mean_win_prob"] <= ev["val_mean_win_prob_nonzero"] <= 1.0
    n_won = 168 - ev["n_val_zero"]
    assert ev["val_mean_win_prob"] == pytest.approx(
      ev["val_mean_win_prob_nonzero"] * n_won / 168
    )
    assert ev["win_prob_threshold"] == 1.1

  assert [g["generation"] for g in (g0, g1, g2)] == [0, 1, 2]
  for g in (g0, g1, g2):
    assert g["round"] == 0
    assert g["generations"] == 2
    assert g["best_fitness"] >= g["avg_fitness"]
    assert 0.0 <= g["solvable_rate"] <= 1.0
    assert g["total_pop"] > 0

  assert end0["round"] == 0
  assert len(end0["levels"]) == 3  # one best per GA run
  assert end0["levels_path"] == str(tmp_path / "levels" / "round_000.jsonl")
  assert {"train", "eval_round", "eval_val", "ga", "augment"} <= set(end0["timings"])
  assert end0["threshold_reached"] is False
  assert end0["epochs_in_round"] == 2
  assert end0["ga_stats"]["bfs_moves_median"] >= 1
  assert end0["ga_stats"]["n_states_median"] >= 1

  assert r1["round"] == 1
  assert r1["n_round_levels"] == 3
  assert r1["n_holdout"] == 1
  assert r1["n_total_states"] > r0["n_total_states"]

  # The last round runs no GA.
  assert end1["round"] == 1
  assert end1["levels"] == []
  assert end1["levels_path"] is None

  assert done == {"type": "done", "stopped": False, "rounds_completed": 2}

  # Files: the levels the events carried, each GA level with its run and
  # the run's target, and a checkpoint per epoch.
  saved = _saved_levels(tmp_path / "levels" / "round_000.jsonl")
  assert [level for level, _ in saved] == end0["levels"]
  targets = json.loads((tmp_path / "ga_targets.json").read_text())
  assert [t["run"] for t in targets] == [0, 1, 2]
  assert [run for _, run in saved] == [
    {
      "ga_run": t["run"],
      "ga_target_bfs_moves": t["bfs_moves"],
      "ga_target_n_states": t["n_states"],
    }
    for t in targets
  ]
  # Random levels have no run.
  initial = _saved_levels(tmp_path / "levels" / "round_initial.jsonl")
  assert initial == [(level, {}) for level in init["levels"]]
  config = json.loads((tmp_path / "curriculum_config.json").read_text())
  assert config["n_ga_runs"] == 3
  assert config["holdout_frac"] == 0.25
  assert config["ga_novelty_weight"] == 0.3
  assert sorted(p.name for p in tmp_path.glob("epoch*")) == [
    "epoch001",
    "epoch002",
    "epoch003",
    "epoch004",
  ]


RUN_KEYS = ("ga_run", "ga_target_bfs_moves", "ga_target_n_states")


def _saved_levels(path: Path) -> list[tuple[str, dict[str, int]]]:
  """A saved round's lines as (the level's `to_json()`, its run's keys).
  Checks that `Level.from_json` reads each line, run keys and all, as the
  level: the viewer's `--levels` loader parses lines with the same serde
  `Level`, which ignores unknown keys."""
  out = []
  for line in path.read_text().splitlines():
    d = json.loads(line)
    run = {k: d.pop(k) for k in RUN_KEYS if k in d}
    level = mummymaze_rust.Level.from_json(json.dumps(d, separators=(",", ":")))
    assert level.to_json() == json.dumps(d, separators=(",", ":"))
    assert mummymaze_rust.Level.from_json(line).to_json() == level.to_json()
    out.append((level.to_json(), run))
  return out


def test_saved_runs_pair_levels_with_runs_when_some_return_nothing(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """With run 1 returning nothing, round 0's file holds the levels of runs 0
  and 2, each with its own run's target."""

  def without_run_1(*args: object) -> tuple[list[Individual | None], list[int]]:
    picks, distances = pick_returns(*args)  # type: ignore[arg-type]
    return [None if i == 1 else p for i, p in enumerate(picks)], distances

  monkeypatch.setattr("src.train.curriculum_loop.pick_returns", without_run_1)
  events = _run(tmp_path, overrides={"n_rounds": 2, "max_epochs_per_round": 1})
  end0 = next(e for e in events if e["type"] == "round_end")
  assert end0["n_runs_returned"] == 2
  saved = _saved_levels(tmp_path / "levels" / "round_000.jsonl")
  assert [level for level, _ in saved] == end0["levels"]
  targets = json.loads((tmp_path / "ga_targets.json").read_text())
  assert [run for _, run in saved] == [
    {
      "ga_run": i,
      "ga_target_bfs_moves": targets[i]["bfs_moves"],
      "ga_target_n_states": targets[i]["n_states"],
    }
    for i in (0, 2)
  ]


@pytest.mark.parametrize("stop_on", ["eval", "ga_generation"])
def test_stop_flag_ends_run_early(tmp_path: Path, stop_on: str) -> None:
  """A stop between epochs, or during the GA, ends the run before round 0
  ends, and an interrupted GA's levels are not saved."""
  events = _run(tmp_path, stop_on=stop_on)
  types = [e["type"] for e in events]

  assert types[-1] == "done"
  assert events[-1] == {"type": "done", "stopped": True, "rounds_completed": 0}
  assert "round_end" not in types
  assert types.count("round_start") == 1
  # Stopped at the first eval: no second epoch. During the GA: one generation.
  assert types.count("eval") == (1 if stop_on == "eval" else 2)
  assert types.count("ga_generation") == (0 if stop_on == "eval" else 1)
  assert (tmp_path / "levels" / "round_initial.jsonl").exists()
  assert not (tmp_path / "levels" / "round_000.jsonl").exists()


def test_legacy_settings_run(tmp_path: Path) -> None:
  """With the settings off, nothing is held out, the threshold is read
  on the levels trained on, and the GA starts each round from random levels."""
  events = _run(tmp_path, overrides=LEGACY)
  by_type: dict[str, list[dict]] = {}
  for e in events:
    by_type.setdefault(e["type"], []).append(e)

  assert by_type["initial_levels"][0]["n_holdout"] == 0
  assert [r["n_holdout"] for r in by_type["round_start"]] == [0, 0]
  for ev in by_type["eval"]:
    assert ev["round_mean_win_prob"] == ev["round_train_win_prob"]
  assert len(by_type["round_end"][0]["levels"]) == 3
  assert by_type["done"][0] == {"type": "done", "stopped": False, "rounds_completed": 2}


def test_dihedral_augment_and_holdout_change_the_training_set(tmp_path: Path) -> None:
  """Round 0 trains on the 9 levels not held out, with their 180° rotations
  and mirrors; with both off it trains on the 12 levels as they are."""
  both = _run(tmp_path / "a", stop_on="round_start")
  neither = _run(
    tmp_path / "b",
    stop_on="round_start",
    overrides={"dihedral_augment": False, "holdout_frac": 0.0},
  )
  n_both = next(e for e in both if e["type"] == "round_start")["n_total_states"]
  n_neither = next(e for e in neither if e["type"] == "round_start")["n_total_states"]
  # 9 of 12 levels, each with 3 variants besides itself
  assert n_both > 2 * n_neither


def _pool(n_states: int, n_ga: int) -> tuple[np.ndarray, np.ndarray]:
  """A dataset of `n_states` rows whose last `n_ga` are the GA pool, and the
  real training rows: the first half of the rest."""
  ga_mask = np.zeros(n_states, dtype=bool)
  ga_mask[n_states - n_ga :] = True
  return ga_mask, np.arange((n_states - n_ga) // 2)


def test_epoch_budget_draws_a_fresh_sample_of_the_pool() -> None:
  """A pool larger than the budget gives the budget's GA states and as many
  real ones, drawn afresh each epoch; a smaller pool is used whole."""
  ga_mask, real = _pool(10_000, 3_000)
  rng = np.random.default_rng(0)
  first, sizes = epoch_train_mask(ga_mask, real, 1_000, 1.0, rng)
  second, _ = epoch_train_mask(ga_mask, real, 1_000, 1.0, rng)
  assert sizes == {
    "n_epoch_ga_states": 1_000,
    "n_epoch_real_states": 1_000,
    "n_epoch_states": 2_000,
    "n_total_states": 3_000,
  }
  for mask in (first, second):
    assert mask[ga_mask].sum() == 1_000
    assert mask[real].sum() == 1_000
    assert mask.sum() == 2_000
  assert not np.array_equal(first[ga_mask], second[ga_mask])
  assert not np.array_equal(first[real], second[real])

  mask, sizes = epoch_train_mask(ga_mask, real, 5_000, 1.0, rng)
  assert mask[ga_mask].all()
  assert sizes["n_epoch_ga_states"] == sizes["n_epoch_real_states"] == 3_000


@pytest.mark.parametrize("off", [0, None])
def test_epoch_budget_off_trains_every_ga_state(off: int | None) -> None:
  """Off, an epoch is the whole pool plus as many real states, capped at the
  real ones: the old sizes, and the old draw of the replay sample."""
  ga_mask, real = _pool(10_000, 3_000)
  mask, sizes = epoch_train_mask(ga_mask, real, off, 1.0, np.random.default_rng(0))
  assert mask[ga_mask].all()
  replay = np.random.default_rng(0).choice(real, size=3_000, replace=False)
  assert set(np.flatnonzero(mask & ~ga_mask)) == set(replay)
  # With more GA states than the 2,000 real ones, replay is all of them.
  ga_mask, real = _pool(10_000, 6_000)
  _, sizes = epoch_train_mask(ga_mask, real, off, 1.0, np.random.default_rng(0))
  assert sizes["n_epoch_ga_states"] == 6_000
  assert sizes["n_epoch_real_states"] == 2_000


@pytest.fixture(scope="module")
def real_shapes() -> list[tuple[int, int]]:
  """(solution length, state count) of the solvable real gs=6 training
  levels, in the order the loop draws its GA targets from."""
  datasets, sources = load_bc_dataset(Path("mazes"))
  train = real_levels(sources[6], datasets[6].bank.train_indices, Path("mazes"))
  return [
    (e["bfs_moves"], e["n_states"]) for e in mummymaze_rust.ga_evaluate_batch(train)
  ]


def test_stratified_targets_cover_the_real_lengths(
  real_shapes: list[tuple[int, int]],
) -> None:
  """Every seed's 64 targets have the real levels' length quartiles, to
  within a move and a half: the real median is 20, and independent draws
  gave seed 0 one of 11."""
  real = np.percentile([bfs for bfs, _ in real_shapes], [25, 50, 75])
  for seed in range(5):
    rng = np.random.default_rng(seed)
    targets = ga_size_targets(real_shapes, 64, stratified=True, seed=seed, rng=rng)
    assert len(targets) == 64
    assert set(targets) <= set(real_shapes)
    got = np.percentile([bfs for bfs, _ in targets], [25, 50, 75])
    np.testing.assert_allclose(got, real, atol=1.5)


def test_independent_targets_are_the_old_draw(
  real_shapes: list[tuple[int, int]],
) -> None:
  """Off, the targets are 64 independent draws by the loop's generator,
  whose medians for seeds 0, 1 and 2 are the ones recorded for the pacing
  sweep (CURRICULUM_TRAINING.md)."""
  assert len(real_shapes) == 1520
  medians = []
  for seed in range(3):
    rng = np.random.default_rng(seed)
    targets = ga_size_targets(real_shapes, 64, stratified=False, seed=seed, rng=rng)
    medians.append(np.median([bfs for bfs, _ in targets]))
  assert medians == [11, 18, 21.5]


def test_epoch_budget_in_the_loop(tmp_path: Path) -> None:
  """Every epoch's sizes reach the `eval` event: with a budget under the pool,
  the budget and as many real states."""
  events = _run(tmp_path, overrides={"epoch_ga_states": 200})
  evals = [e for e in events if e["type"] == "eval"]
  assert len(evals) == 4
  for ev in evals:
    assert ev["n_total_states"] > 200
    assert ev["n_epoch_ga_states"] == ev["n_epoch_real_states"] == 200
    assert ev["n_epoch_states"] == 400


def _edit(level: mummymaze_rust.Level, **changes: object) -> mummymaze_rust.Level:
  """`level` with some fields of its dict replaced; `h_wall` toggles one
  horizontal wall segment by index."""
  d = level.to_dict()
  if "h_wall" in changes:
    i = changes.pop("h_wall")
    d["h_walls"] = [w != (j == i) for j, w in enumerate(d["h_walls"])]
  return mummymaze_rust.Level.from_dict(d | changes)  # type: ignore[arg-type]


def _ind(level: mummymaze_rust.Level, fitness: float) -> Individual:
  return Individual(level, 10, 100, 0.5, -0.3, -0.3, fitness)


def test_level_distance() -> None:
  """0 for the same level, symmetric, and one per wall segment or entity
  that differs."""
  a, b = mummymaze_rust.generate_random_solvable(2, grid_size=6, seed=5)
  assert level_distance(a, a) == 0
  assert level_distance(a, b) == level_distance(b, a) > 0
  # An interior segment of the second row of horizontal walls
  one_wall = _edit(a, h_wall=8)
  assert level_distance(a, one_wall) == 1
  row, col = a.to_dict()["player"]
  moved = _edit(one_wall, player=(row, (col + 1) % 6))
  assert level_distance(a, moved) == level_distance(moved, a) == 2


def test_a_run_cannot_return_a_near_copy() -> None:
  """A run whose population is a cluster of small edits of the level it
  returned cannot return a second one, while another run can return its
  level; with no minimum the cluster's best is returned."""
  base, other = mummymaze_rust.generate_random_solvable(2, grid_size=6, seed=7)
  cluster = [_ind(_edit(base, h_wall=i), fitness=-float(i)) for i in range(7, 12)]

  def pick(min_distance: int) -> tuple[list[Individual | None], list[int]]:
    returned = [[level_vector(base)], []]
    return pick_returns(
      [cluster, [_ind(other, 0.0)]], returned, {base.fingerprint()}, min_distance
    )

  picks, distances = pick(8)
  assert picks[0] is None
  assert picks[1] is not None and picks[1].level.fingerprint() == other.fingerprint()
  assert distances == []  # the second run had returned nothing before
  picks, distances = pick(0)
  assert picks[0] is cluster[0]
  assert distances == [1]


def test_no_minimum_distance_is_the_old_selection() -> None:
  """With a minimum of 0 every run returns its best level whose fingerprint
  no run has returned, round after round, as before the minimum existed."""
  rng = np.random.default_rng(0)
  pool = mummymaze_rust.generate_random_solvable(40, grid_size=6, seed=11)
  returned: list[list[np.ndarray]] = [[], [], []]
  used: set[int] = set()
  old_used: set[int] = set()
  for _ in range(5):
    populations = [
      [_ind(pool[i], float(rng.normal())) for i in rng.choice(40, size=8)]
      for _ in range(3)
    ]
    picks, _ = pick_returns(populations, returned, used, 0)
    for population, got in zip(populations, picks):
      expected = None
      for ind in sorted(population, key=lambda x: x.fitness, reverse=True):
        if ind.level.fingerprint() not in old_used:
          old_used.add(ind.level.fingerprint())
          expected = ind
          break
      assert got is expected
  assert used == old_used


def test_runs_with_no_distant_level_return_nothing(tmp_path: Path) -> None:
  """Round 0's runs have returned nothing before, so each returns a level;
  with a minimum no level can meet, round 1's return none, and round 2 then
  has no levels of its own and runs to its epoch cap."""
  events = _run(
    tmp_path,
    overrides={
      "n_rounds": 3,
      "max_epochs_per_round": 1,
      "ga_min_return_distance": 1000,
    },
  )
  ends = [e for e in events if e["type"] == "round_end"]
  assert [e["n_runs_returned"] for e in ends] == [3, 0, None]
  assert [e["return_distance_median"] for e in ends] == [None, None, None]
  assert len(ends[1]["levels"]) == 0 and ends[1]["levels_path"] is None
  starts = [e for e in events if e["type"] == "round_start"]
  assert [(s["n_round_levels"], s["n_holdout"]) for s in starts] == [
    (12, 3),
    (3, 1),
    (0, 0),
  ]
  # Round 1's held-out level joined training when round 1 ended.
  assert starts[2]["n_total_states"] > starts[1]["n_total_states"]
  assert events[-1] == {"type": "done", "stopped": False, "rounds_completed": 3}


@pytest.mark.parametrize("restart", [True, False])
def test_empty_runs_restart_or_keep_their_population(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restart: bool
) -> None:
  """With a minimum no level can meet, round 1's runs return nothing. By
  default round 2's GA starts them from random levels alone; with
  `ga_restart_empty_runs=False` each starts from its round-1 population.
  The run completes either way, with well-formed `round_end` events."""
  import src.train.curriculum_loop as loop

  calls: list[tuple[list[list[int]] | None, list[list[int]]]] = []
  real_run_multi_ga = loop.run_multi_ga

  def spy(*args: object, **kwargs: object) -> object:
    result = real_run_multi_ga(*args, **kwargs)  # type: ignore[arg-type]
    seeds = kwargs["per_run_seeds"]
    calls.append(
      (
        None if seeds is None else [[lev.fingerprint() for lev in c] for c in seeds],  # type: ignore[union-attr]
        [[ind.level.fingerprint() for ind in pop] for pop in result.populations],
      )
    )
    return result

  monkeypatch.setattr(loop, "run_multi_ga", spy)
  events = _run(
    tmp_path,
    overrides={
      "n_rounds": 4,
      "max_epochs_per_round": 1,
      "ga_min_return_distance": 1000,
      "ga_restart_empty_runs": restart,
    },
  )
  ends = [e for e in events if e["type"] == "round_end"]
  assert [e["n_runs_returned"] for e in ends] == [3, 0, 0, None]
  for e in ends:
    assert e["levels"] == [] or e["round"] == 0
    assert e["threshold_reached"] is False and e["epochs_in_round"] == 1
  assert events[-1] == {"type": "done", "stopped": False, "rounds_completed": 4}

  assert len(calls) == 3  # the GAs of rounds 0, 1 and 2
  # Round 0's runs all returned a level, so round 1 continues every one.
  assert calls[1][0] == calls[0][1]
  round_1_populations = calls[1][1]
  assert all(round_1_populations)
  if restart:
    assert calls[2][0] == [[], [], []]
  else:
    assert calls[2][0] == round_1_populations
  config = json.loads((tmp_path / "curriculum_config.json").read_text())
  assert config["ga_restart_empty_runs"] is restart


def test_novelty_penalty() -> None:
  """`weight` for a copy of the nearest earlier level, falling linearly to 0
  at the minimum distance and staying 0 beyond it; 0 for a run that has
  returned nothing, or with no minimum."""
  base, other = mummymaze_rust.generate_random_solvable(2, grid_size=6, seed=7)
  levels = [base] + [_edit(base, h_wall=7 + i) for i in range(5)]
  # Edits that toggle 0, 1, 2, ... wall segments: distance i from `base`
  for i in range(2, 6):
    levels[i] = _edit(levels[i - 1], h_wall=7 + i)
  vectors = np.stack([level_vector(lev) for lev in levels])
  assert [level_distance(base, lev) for lev in levels] == [0, 1, 2, 3, 4, 5]
  earlier = [level_vector(other), level_vector(base)]

  got = novelty_penalty(vectors, earlier, 4, 0.6)
  np.testing.assert_allclose(got, [0.6, 0.45, 0.3, 0.15, 0.0, 0.0])
  assert (novelty_penalty(vectors, [], 4, 0.6) == 0).all()
  assert (novelty_penalty(vectors, earlier, 0, 0.6) == 0).all()
  assert novelty_penalty(vectors, earlier, 4, 0.6).shape == (6,)


def _structure_ga(
  penalty: object = None,
) -> list[list[tuple[int, float]]]:
  """A small multi-GA scored on solution length alone (no model), as each
  run's final population of (fingerprint, fitness)."""
  result = run_multi_ga(
    2,
    mummymaze_rust.generate_random_solvable(16, grid_size=6, seed=3),
    model=None,
    grid_size=6,
    pop_size=8,
    generations=3,
    fitness_expr="-abs(log(bfs_moves / 10))",
    seed=5,
    per_run_fitness_penalty=penalty,  # type: ignore[arg-type]
  )
  return [[(i.level.fingerprint(), i.fitness) for i in p] for p in result.populations]


def test_fitness_penalty_in_the_ga() -> None:
  """A penalty of 0 everywhere selects exactly what no penalty does; a
  penalty on one run lowers every fitness of that run's levels by it, and is
  asked of each run's newly scored levels."""
  plain = _structure_ga()
  assert _structure_ga(lambda run, levels: np.zeros(len(levels))) == plain

  asked: list[tuple[int, int]] = []

  def penalty(run: int, levels: list[mummymaze_rust.Level]) -> np.ndarray:
    asked.append((run, len(levels)))
    return np.full(len(levels), 5.0 if run == 0 else 0.0)

  penalized = _structure_ga(penalty)
  # The fitness is at most 0 unpenalized, so run 0's is at most -5.
  assert all(f <= -5.0 for _, f in penalized[0])
  assert all(f > -5.0 for _, f in penalized[1])
  # Seeded population, then 3 generations of offspring, for both runs
  assert sorted({run for run, _ in asked}) == [0, 1]
  assert len(asked) == 2 * 4


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_novelty_weight_in_the_loop(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, weight: float
) -> None:
  """Off, the GA gets no penalty, as before; on, it gets one from round 1,
  when its runs have returned levels, and the run completes with well-formed
  `round_end` events."""
  import src.train.curriculum_loop as loop

  penalties: list[list[float]] = []
  real_run_multi_ga = loop.run_multi_ga

  def spy(*args: object, **kwargs: object) -> object:
    fn = kwargs["per_run_fitness_penalty"]
    if fn is None:
      penalties.append([])
    else:
      seeds = mummymaze_rust.generate_random_solvable(4, grid_size=6, seed=1)
      penalties.append([float(x) for r in range(3) for x in fn(r, seeds)])  # type: ignore[operator]
    return real_run_multi_ga(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(loop, "run_multi_ga", spy)
  events = _run(
    tmp_path,
    overrides={"n_rounds": 3, "max_epochs_per_round": 1, "ga_novelty_weight": weight},
  )
  ends = [e for e in events if e["type"] == "round_end"]
  assert [e["round"] for e in ends] == [0, 1, 2]
  for e in ends[:2]:
    assert e["n_runs_returned"] == len(e["levels"]) >= 1
    assert e["ga_stats"] is not None
  assert events[-1] == {"type": "done", "stopped": False, "rounds_completed": 3}
  assert len(penalties) == 2
  if weight == 0:
    assert penalties == [[], []]
  else:
    # Round 0: nothing returned yet. Round 1: random levels lie far from
    # the earlier levels, so in [0, weight] and mostly 0.
    assert penalties[0] == [0.0] * 12
    assert all(0.0 <= x <= weight for x in penalties[1])
  config = json.loads((tmp_path / "curriculum_config.json").read_text())
  assert config["ga_novelty_weight"] == weight


def test_novelty_needs_carry_over(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Without carry-over no run has earlier levels to be pushed off, so the
  GA gets no penalty at the default weight."""
  import src.train.curriculum_loop as loop

  given: list[object] = []
  real_run_multi_ga = loop.run_multi_ga

  def spy(*args: object, **kwargs: object) -> object:
    given.append(kwargs["per_run_fitness_penalty"])
    return real_run_multi_ga(*args, **kwargs)  # type: ignore[arg-type]

  monkeypatch.setattr(loop, "run_multi_ga", spy)
  _run(tmp_path, overrides={"max_epochs_per_round": 1, "ga_carry_over": False})
  assert given == [None]


def test_lambda_weighting_run(tmp_path: Path) -> None:
  """With λ weighting the loop runs the same course, and times the weights."""
  events = _run(tmp_path, overrides={"state_weighting": "lambda"})
  rest = [e["type"] for e in events if e["type"] != "phase"]
  assert rest == [
    "initial_levels",
    "baseline",
    "round_start",
    "eval",
    "eval",
    *["ga_generation"] * 3,
    "round_end",
    "round_start",
    "eval",
    "eval",
    "round_end",
    "done",
  ]
  round_ends = [e for e in events if e["type"] == "round_end"]
  assert all(e["timings"]["lambda_weights"] > 0 for e in round_ends)
  config = json.loads((tmp_path / "curriculum_config.json").read_text())
  assert config["state_weighting"] == "lambda"


class _WaitPolicy(eqx.Module):
  """Waits, all but always, whatever it sees."""

  def __call__(self, obs: jax.Array) -> jax.Array:
    return jnp.array([-20.0, -20.0, -20.0, -20.0, 0.0]) + 0.0 * jnp.sum(obs)


def _dense_lambda(
  level: mummymaze_rust.Level, probs: np.ndarray
) -> tuple[dict[tuple, float], set[tuple]]:
  """λ by a dense solve over the level's winnable states, keyed by state tuple:
  (I - Qᵀ) λ = e_start, with `probs` renormalized over each state's moves.
  Also the states reached from the start by moves of probability over 1e-3."""
  graph = mummymaze_rust.build_graph(level)
  states = [tuple(int(x) for x in s) for s in graph["states"]]
  moves: dict[int, list[tuple[int, int | str]]] = {}
  preds: dict[int, list[int]] = {}
  winnable: set[int] = set()
  for src, action, dst in graph["edges"]:
    moves.setdefault(src, []).append((ACTIONS[action], dst))
    if dst == "WIN":
      winnable.add(src)
    elif isinstance(dst, int):
      preds.setdefault(dst, []).append(src)
  frontier = list(winnable)
  while frontier:
    for p in preds.get(frontier.pop(), []):
      if p not in winnable:
        winnable.add(p)
        frontier.append(p)

  index = {s: i for i, s in enumerate(sorted(winnable))}
  q = np.zeros((len(index), len(index)))
  for s, i in index.items():
    total = sum(probs[a] for a, _ in moves[s])
    for a, dst in moves[s]:
      if isinstance(dst, int) and dst in index:
        q[i, index[dst]] += probs[a] / total
  e_start = np.zeros(len(index))
  e_start[index[graph["start_idx"]]] = 1.0
  lam = np.linalg.solve(np.eye(len(index)) - q.T, e_start)

  reached = {graph["start_idx"]}
  frontier = [graph["start_idx"]]
  while frontier:
    s = frontier.pop()
    total = sum(probs[a] for a, _ in moves[s])
    for a, dst in moves[s]:
      if isinstance(dst, int) and probs[a] / total > 1e-3 and dst not in reached:
        reached.add(dst)
        frontier.append(dst)
  return {states[s]: lam[i] for s, i in index.items()}, {states[s] for s in reached}


ACTIONS = {"N": 0, "S": 1, "E": 2, "W": 3, "wait": 4}


def test_lambda_weights_on_levels() -> None:
  """Weights belong to their rows' states, average 1 over the GA states, and
  a state the policy does not reach from the start gets the floor."""
  real = load_bc_dataset(Path("mazes"))[0][6]
  levels = mummymaze_rust.generate_random_solvable(2, grid_size=6, seed=3)
  levels = levels + [v for lev in levels for v in dihedral_variants(lev)]
  ds = augment_dataset({6: real}, levels)[6]
  lambdas = LevelLambdas(6)
  lambdas.add(ds, real.n_levels, levels)

  rows = lambdas.rows
  assert sorted(rows.tolist()) == list(range(real.n_states, ds.n_states))
  model = _WaitPolicy()
  lam = lambdas.lambdas(model)
  weights = lambdas.weights(model)
  assert (weights > 0).all()
  assert weights.mean() == pytest.approx(1.0, rel=1e-5)
  floor = 0.01 * weights.max()

  probs = np.exp([-20.0, -20.0, -20.0, -20.0, 0.0])
  probs /= probs.sum()
  tuples = np.asarray(ds.state_tuples)[rows]
  bank_idx = np.asarray(ds.level_idx)[rows]
  n_unreached = 0
  for i, level in enumerate(levels):
    mine = bank_idx == real.n_levels + i
    expected, reached = _dense_lambda(level, probs)
    # The level's rows are its winnable states, each with its own λ.
    got = {tuple(t.tolist()): x for t, x in zip(tuples[mine], lam[mine])}
    assert got.keys() == expected.keys()
    for state, x in got.items():
      assert x == pytest.approx(expected[state], rel=1e-3, abs=1e-6)
    # The policy waits wherever waiting is a move (a wait that changes
    # nothing is not one), so a state off its likely moves it reaches with
    # probability 1e-8 or less.
    unreached = np.array([tuple(t.tolist()) not in reached for t in tuples[mine]])
    assert weights[mine][unreached] == pytest.approx(floor, rel=1e-5)
    assert (weights[mine][~unreached] > floor).any()
    n_unreached += int(unreached.sum())
  assert n_unreached > 0


def test_unsolved_levels_get_uniform_lambda() -> None:
  """A level whose adjoint solve broke down (huge values of either sign, or
  not finite) is weighted uniformly; the others keep their λ."""
  lam = np.array([1.0, 0.5, 2.0, 1.0, -2.2e27, 0.3, 1.0, np.inf, 1.0, 5e12])
  offsets = [0, 3, 6, 8, 10]

  repaired, n_unsolved = uniform_where_unsolved(lam, offsets)

  assert n_unsolved == 3
  np.testing.assert_array_equal(repaired[:3], [1.0, 0.5, 2.0])
  np.testing.assert_array_equal(repaired[3:], np.ones(7))


@pytest.fixture(scope="module")
def warm_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
  """A checkpoint the loop wrote, to start a run from: one epoch on random
  levels, with no GA."""
  path = tmp_path_factory.mktemp("warm")
  one_epoch = TINY | {"n_rounds": 1, "max_epochs_per_round": 1}
  curriculum_loop(Path("mazes"), checkpoint_dir=path, **one_epoch)
  return path / "epoch001"


@pytest.fixture(scope="module")
def real_train_levels() -> list[mummymaze_rust.Level]:
  """The solvable real gs=6 training levels, in the loop's order."""
  datasets, sources = load_bc_dataset(Path("mazes"))
  train = real_levels(sources[6], datasets[6].bank.train_indices, Path("mazes"))
  return solvable(train)


def test_real_level_draws(real_train_levels: list[mummymaze_rust.Level]) -> None:
  """Each draw is uniform without replacement over what is left, so a run
  never draws a level twice; a seed draws the same levels again, another
  seed others; and a run that has used up the levels raises."""
  assert len(real_train_levels) == 1520  # the set the GA's targets come from

  def run(seed: int) -> list[list[str]]:
    undrawn, draws = real_train_levels, []
    for round_idx in (None, 0, 1, 2):
      drawn, undrawn = draw_real_levels(undrawn, 64, seed, round_idx)
      assert len(drawn) == 64 and len(undrawn) == 1520 - 64 * len(draws) - 64
      draws.append([lev.to_json() for lev in drawn])
    return draws

  first = run(0)
  flat = [lev for draw in first for lev in draw]
  assert len(set(flat)) == len(flat) == 4 * 64
  assert set(flat) <= {lev.to_json() for lev in real_train_levels}
  assert run(0) == first
  # Two draws of 64 of 1,520 share about 3 levels by chance.
  assert len(set(first[0]) & set(run(1)[0])) < 16
  with pytest.raises(ValueError, match="used up"):
    draw_real_levels(real_train_levels[:5], 6, 0, 3)


def test_real_levels_in_place_of_the_ga(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
  warm_checkpoint: Path,
  real_train_levels: list[mummymaze_rust.Level],
) -> None:
  """With `level_source="real"` no GA runs. Before round 0 and after each
  round but the last the loop draws `n_ga_runs` real training levels, the
  draws of `draw_real_levels` for the run's seed, and treats them as GA
  levels: a quarter held out, the rest and the earlier held-out ones in the
  pool with their variants, saved with their place in the draw."""
  import src.train.curriculum_loop as loop

  def no_ga(*args: object, **kwargs: object) -> object:
    raise AssertionError("a GA ran")

  monkeypatch.setattr(loop, "run_multi_ga", no_ga)
  events = _run(
    tmp_path,
    overrides={
      "level_source": "real",
      "checkpoint": warm_checkpoint,
      "n_rounds": 3,
      "max_epochs_per_round": 1,
    },
  )
  types = [e["type"] for e in events]
  assert "ga_generation" not in types
  assert all(e["phase"] != "ga" for e in events if e["type"] == "phase")
  assert events[-1] == {"type": "done", "stopped": False, "rounds_completed": 3}

  # The draws, in order: before round 0, after round 0, after round 1
  undrawn, expected = real_train_levels, []
  for round_idx in (None, 0, 1):
    drawn, undrawn = draw_real_levels(undrawn, 3, 0, round_idx)
    expected.append([lev.to_json() for lev in drawn])
  init = next(e for e in events if e["type"] == "initial_levels")
  assert init["source"] == "real"
  assert init["levels"] == expected[0]
  ends = [e for e in events if e["type"] == "round_end"]
  assert [e["levels"] for e in ends] == [expected[1], expected[2], []]
  assert [e["n_runs_returned"] for e in ends] == [3, 3, None]
  assert all(e["ga_stats"] is None for e in ends)
  assert all(e["return_distance_median"] is None for e in ends)
  assert all("ga" not in e["timings"] for e in ends)

  # Saved as GA levels are, with the place in the draw as the run and no target
  for name, levels in [
    ("round_initial", expected[0]),
    ("round_000", expected[1]),
    ("round_001", expected[2]),
  ]:
    saved = _saved_levels(tmp_path / "levels" / f"{name}.jsonl")
    assert saved == [(lev, {"ga_run": i}) for i, lev in enumerate(levels)]
  assert not (tmp_path / "ga_targets.json").exists()
  config = json.loads((tmp_path / "curriculum_config.json").read_text())
  assert config["level_source"] == "real"

  # The GA arm's arithmetic for three levels a round: one held out, joining
  # the pool when the round ends.
  starts = [e for e in events if e["type"] == "round_start"]
  assert [(s["n_round_levels"], s["n_holdout"]) for s in starts] == [(3, 1)] * 3
  real = load_bc_dataset(Path("mazes"))[0][6]
  rows = {lev: _pool_rows(real, lev) for draw in expected for lev in draw}
  pool = [s["n_total_states"] for s in starts]
  assert pool[0] in {sum(rows[x] for x in expected[0]) - rows[h] for h in expected[0]}
  assert pool[1] in {
    sum(rows[x] for x in expected[0] + expected[1]) - rows[h] for h in expected[1]
  }
  # Every epoch's sizes are reported, replay on top of the drawn levels' states.
  for ev in (e for e in events if e["type"] == "eval"):
    assert ev["n_epoch_ga_states"] == ev["n_total_states"] > 0
    assert ev["n_epoch_real_states"] == ev["n_epoch_ga_states"]
    assert ev["n_epoch_states"] == 2 * ev["n_epoch_ga_states"]


def _pool_rows(real: BCDataset, level_json: str) -> int:
  """The rows a level and its dihedral variants add to the pool."""
  level = mummymaze_rust.Level.from_json(level_json)
  levels = [level, *dihedral_variants(level)]
  return augment_dataset({6: real}, levels)[6].n_states - real.n_states
