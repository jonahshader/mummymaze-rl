"""The server's `curriculum` message, end to end over a real WebSocket in-process."""

import asyncio
import json
from pathlib import Path

import websockets
from websockets.asyncio.client import connect

from src.train.model_server import ModelServer
from src.train.ws_server import WsHandler

# A viewer's config: every knob, with the empty strings its text fields send.
TINY = {
  "seed": 0,
  "n_rounds": 2,
  "max_epochs_per_round": 1,
  "epochs_per_eval": 1,
  "win_prob_threshold": 1.1,
  "target_log_wp": -0.3,
  "n_random_levels": 12,
  "ga_generations": 2,
  "ga_pop_size": 8,
  "n_ga_runs": 3,
  "batch_size": 64,
  "lr": 1e-3,
  "arch": "cnn",
  "hparams": None,
  "checkpoint": "",
  "wandb_project": "",
}


async def _serve_and_run(
  config: dict, *, disconnect_on: str | None = None
) -> tuple[list[dict], WsHandler]:
  """Start a server, send `curriculum`, and read messages until the run's
  `done` or `error`, or until a curriculum event of type `disconnect_on`, at
  which the client disconnects. Returns the messages read and the handler."""
  handler = WsHandler(ModelServer(Path("mazes"), arch="cnn"))
  messages: list[dict] = []
  async with websockets.serve(handler.handle, "localhost", 0) as server:
    port = server.sockets[0].getsockname()[1]
    async with connect(f"ws://localhost:{port}", max_size=None) as ws:
      await ws.send(json.dumps({"type": "curriculum", "config": config}))
      async for raw in ws:
        msg = json.loads(raw)
        messages.append(msg)
        if msg["type"] == "curriculum_event":
          if msg["event"]["type"] in ("done", "error", disconnect_on):
            break
    # A finished run's task ends with its thread. A disconnect cancels the
    # task at once, and the thread is waited for by asyncio.run on exit, as
    # the default executor shuts down.
    task = handler._bg_task
    assert task is not None
    await asyncio.wait([task], timeout=120)
  return messages, handler


def test_curriculum_round_trip(tmp_path: Path) -> None:
  config = {**TINY, "checkpoint_dir": str(tmp_path)}
  messages, _ = asyncio.run(_serve_and_run(config))

  cur = [m["event"] for m in messages if m["type"] == "curriculum_event"]
  assert [e["type"] for e in cur if e["type"] != "phase"] == [
    "initial_levels",
    "baseline",
    "round_start",
    "eval",
    *["ga_generation"] * 3,
    "round_end",
    "round_start",
    "eval",
    "round_end",
    "done",
  ]
  assert cur[-1] == {"type": "done", "stopped": False, "rounds_completed": 2}

  # Per-batch training progress arrives as the Training tab's events.
  training = [m["event"]["type"] for m in messages if m["type"] == "training_event"]
  assert "epoch_start" in training
  assert "batch" in training
  assert "epoch_end" in training
  assert (tmp_path / "levels" / "round_000.jsonl").exists()


def test_bad_config_is_reported_as_error(tmp_path: Path) -> None:
  config = {**TINY, "checkpoint_dir": str(tmp_path), "no_such_knob": 1}
  messages, _ = asyncio.run(_serve_and_run(config))
  last = messages[-1]
  assert last["type"] == "curriculum_event"
  assert last["event"]["type"] == "error"
  assert "no_such_knob" in last["event"]["message"]


def test_non_empty_checkpoint_dir_is_refused(tmp_path: Path) -> None:
  (tmp_path / "epoch001").mkdir()
  config = {**TINY, "checkpoint_dir": str(tmp_path)}
  messages, _ = asyncio.run(_serve_and_run(config))
  last = messages[-1]
  assert last["event"]["type"] == "error"
  assert "not empty" in last["event"]["message"]
  assert list(tmp_path.iterdir()) == [tmp_path / "epoch001"]


def test_disconnect_stops_the_run(tmp_path: Path) -> None:
  """A run left behind by its viewer stops instead of running to the end."""
  config = {**TINY, "checkpoint_dir": str(tmp_path), "n_rounds": 50}
  messages, handler = asyncio.run(_serve_and_run(config, disconnect_on="round_start"))
  assert handler._curriculum_stop.is_set()
  # Stopped during round 0, so none of the 50 rounds made levels.
  assert not (tmp_path / "levels" / "round_000.jsonl").exists()
