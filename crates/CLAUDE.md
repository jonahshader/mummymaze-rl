# crates/ — Rust

## mummymaze (core library + PyO3)

Game engine, BFS solver, state graph builder, Markov chain solver. Direct port of the original binary's logic.

CLI: `src/bin/cli.rs` — batch solver and Markov analyzer.

PyO3 bindings (`import mummymaze_rust`): see `src/python.rs` for the full API.

The bindings are typed by a hand-written stub, `mummymaze_rust.pyi`, which maturin installs with the package. Update it in the same commit as any change to a signature or a returned dict in `python.rs`, then reinstall. `tests/test_rust_stubs.py` fails when an exported name or `Level` member is missing from either side, or when the installed stub is stale; it does not check argument or return types.

Action indices match JAX env: N=0, S=1, E=2, W=3, Wait=4.

A dead entity's position is set to the sentinel (99, 99), so that two states differing only in where something died hash as one state.

### Building

`uv sync` builds via maturin automatically. After Rust changes:
```
uv pip install -e crates/mummymaze/
```

A bare `cargo check` or `cargo build` of this crate picks up the system Python, which is newer than PyO3 0.24 supports, and fails in the `pyo3-ffi` build script. Point it at the venv:
```
PYO3_PYTHON=$PWD/.venv/bin/python cargo check --manifest-path crates/mummymaze/Cargo.toml
```

CLI only:
```
cargo build --manifest-path crates/mummymaze/Cargo.toml --no-default-features --bin mummymaze-cli --release
```

## mummymaze-viewer (egui GUI)

Playable maze with undo/redo, filterable level table, 3D force-directed state graph, training metrics scatter plot, agent action probability overlay.

```
cargo run --manifest-path crates/mummymaze-viewer/Cargo.toml --release -- mazes/ [--levels JSONL_DIR]
```

`--levels` also loads GA-generated levels from a directory of JSONL files, such as a curriculum run's `<checkpoint-dir>/levels/`, and shows them under the table's *Generated* filter.

The viewer owns no training loop. Training, the GA and policy evaluation run in the Python WebSocket server (`uv run python -m src.train.ws_server --mazes mazes/`), which the viewer connects to at `MODEL_SERVER_URL`, by default `ws://localhost:8765`. Start the server first for anything that needs a model.

The right-hand panel's tabs are Graph, Training, Level Gen, Adversarial, Curriculum and Logs. The Adversarial and Curriculum tabs are each a state module and a UI module over one server loop: `adversarial.rs` / `adversarial_tab.rs` for `src/train/adversarial_loop.py`, and `curriculum.rs` / `curriculum_tab.rs` for `src/train/curriculum_loop.py`, the loop `experiments/curriculum_gs6.py` runs. The Curriculum tab configures a run (defaults are the loop's recommended settings: run 2's sizes and model from `docs/CURRICULUM_TRAINING.md` with `curriculum_loop()`'s defaults for the rest, into a new timestamped checkpoint directory), starts and stops it, shows its phase, epoch and GA progress, plots validation win probability against epoch with the starting model's (the baseline) as a horizontal line, the held-out and training round win probabilities and the GA's fitness, and lists each round's generated levels with their GA's median solution length and state count; clicking one loads it into the maze panel. Its server events are `CurriculumEvent` in `ws_client.rs`, whose tests hold a captured sample of each; a run's batch progress arrives as training events, which the Training tab ignores unless it has a run of its own.

It opens a window and runs until closed, so don't launch it from a session to verify a change; `cargo check` is the check.
