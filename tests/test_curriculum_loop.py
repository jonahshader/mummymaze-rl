"""The curriculum loop at tiny settings: its events, its files, and its stop flag."""

import json
import threading
from pathlib import Path

import pytest

from src.train.curriculum_loop import curriculum_loop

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


# The five settings that shape levels and training, each turned off: the loop
# as it ran before 2026-12-07.
LEGACY: dict[str, object] = dict(
  ga_structure_weight=0.0,
  ga_carry_over=False,
  holdout_frac=0.0,
  real_replay_ratio=0.0,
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
  assert init["n_val_levels"] == 176
  assert init["n_holdout"] == 3  # a quarter of the 12
  assert init["ga_stats"] is None  # random levels, not a GA's

  # The untrained model on the validation levels, before any training.
  assert 0.0 <= base["val_mean_win_prob"] <= base["val_mean_win_prob_nonzero"] <= 1.0
  assert 0 <= base["n_val_zero"] <= 176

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
    n_won = 176 - ev["n_val_zero"]
    assert ev["val_mean_win_prob"] == pytest.approx(
      ev["val_mean_win_prob_nonzero"] * n_won / 176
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

  # Files: the levels the events carried, and a checkpoint per epoch.
  saved = (tmp_path / "levels" / "round_000.jsonl").read_text().splitlines()
  assert saved == end0["levels"]
  initial = (tmp_path / "levels" / "round_initial.jsonl").read_text().splitlines()
  assert initial == init["levels"]
  config = json.loads((tmp_path / "curriculum_config.json").read_text())
  assert config["n_ga_runs"] == 3
  assert config["holdout_frac"] == 0.25
  assert sorted(p.name for p in tmp_path.glob("epoch*")) == [
    "epoch001",
    "epoch002",
    "epoch003",
    "epoch004",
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
  """With the five settings off, nothing is held out, the threshold is read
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
  """Round 0 trains on the 9 levels not held out, with their rotations and
  mirrors; with both off it trains on the 12 levels as they are."""
  both = _run(tmp_path / "a", stop_on="round_start")
  neither = _run(
    tmp_path / "b",
    stop_on="round_start",
    overrides={"dihedral_augment": False, "holdout_frac": 0.0},
  )
  n_both = next(e for e in both if e["type"] == "round_start")["n_total_states"]
  n_neither = next(e for e in neither if e["type"] == "round_start")["n_total_states"]
  # 9 of 12 levels, each with 3 to 7 variants besides itself
  assert n_both > 2 * n_neither
