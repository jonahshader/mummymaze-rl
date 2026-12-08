# mummymaze-rl

PopCap's Mummy Maze Deluxe as a JAX RL testbed.

100 pyramid files of 100 sublevels each (10,000 levels; 6,090 distinct, and 5,373 after also
removing rotations and mirrors: 1,764 at grid size 6, 2,047 at 8, 1,562 at 10; 9,814 are
solvable) with a verified game engine,
BFS solver, Markov analysis, and a gymnax-compatible RL environment.

## Setup

Requires Python 3.13+, uv, and a Rust toolchain (for the maturin-built native crate).

```bash
uv sync
```

This installs all Python dependencies and builds the Rust PyO3 crate (`mummymaze-rust`) via maturin.

## Entry Points

### Python

**`python -m src.train <config>`** — Unified training entry point. A config is a
`.py` file in `config/`, with `--key=value` overrides. Behavioral cloning trains a
model to predict optimal BFS actions from observations; adversarial training adds
rounds of GA level generation against the current policy.

```bash
# Basic training (10 epochs, default config)
uv run python -m src.train config/bc_default.py

# With wandb logging
uv run python -m src.train config/bc_default.py --wandb_project=mummymaze

# Custom settings
uv run python -m src.train config/bc_default.py --epochs=20 --batch_size=2048 --lr=1e-3

# Adversarial training
uv run python -m src.train config/adversarial_default.py

# One grid size, a quarter of its training levels, with rotations and mirrors
uv run python -m src.train config/bc_default.py --grid_sizes=[6] \
    --train_fraction=0.25 --subset_seed=0 --dihedral_augment=true \
    --arch=resnet-attn --hparams="{'attn_res': True, 'width': 4}" \
    --checkpoint_dir=checkpoints/bc-gs6-quarter --run_id=bc-gs6-quarter
```

The keys and their defaults are `DEFAULTS` in `src/train/__main__.py`. Those that
choose the data:

- `grid_sizes` (default `[6,8,10]`) trains on those grid sizes only. The train/val
  split of each is the same whichever are chosen.
- `train_fraction` (default 1.0) and `subset_seed` (default 0) keep a share of each
  grid size's training levels: the levels are shuffled by `subset_seed` and the first
  `ceil(train_fraction * n)` kept, so for one seed a quarter is inside a half is
  inside the whole. Whole levels are kept or dropped, validation is untouched, and
  the number of steps and the learning-rate schedule follow what is left.
- `dihedral_augment` adds each kept training level's 180° rotation and two mirrors.

A new model is canonical (`docs/CURRICULUM_TRAINING.md`, *Model*); `'canonical':
False` in `hparams` builds the 10-channel network instead. With `checkpoint_dir`
set, a checkpoint is saved after every epoch, as `<checkpoint_dir>/epochNNN`.
`wandb_project` turns on wandb logging, and `run_id` names the run (default
`bc-<arch>-<seed>`).

**`src/train/ws_server.py`** — JSON-over-WebSocket server for inference, training,
and the adversarial and curriculum loops. The viewer connects to it for its
Training, Adversarial and Curriculum tabs and the agent probability overlay.

```bash
uv run python -m src.train.ws_server --mazes mazes/ [--port 8765]
```

**`experiments/`** — One-off experiment scripts. `curriculum_gs6.py` trains on
GA-generated levels of increasing difficulty (`docs/CURRICULUM_TRAINING.md`), a
command-line wrapper over `src/train/curriculum_loop.py`;
`bc_vs_direct.py` compares BC against direct win-probability training;
`rate_checkpoint.py` prints a checkpoint's mean win probability over the solvable
real levels of a split, the curriculum's validation metric.

```bash
uv run python -m experiments.curriculum_gs6
uv run python -m experiments.bc_vs_direct
uv run python -m experiments.rate_checkpoint <checkpoint-dir> --grid-sizes 6 8 10 --split val
```

**`solve_all.py`** — Batch BFS solver. Solves all 10,000 sublevels via the Rust engine
and prints summary stats. Used to populate solutions for the replay test.

```bash
uv run python solve_all.py
```

### Rust CLI

**`mummymaze-cli`** — Batch solver and Markov analyzer. Builds state graphs, computes
win probabilities, expected steps, and difficulty metrics for every level.

```bash
# Build (from repo root)
cargo build --manifest-path crates/mummymaze/Cargo.toml \
    --no-default-features --bin mummymaze-cli --release

# Analyze all levels, write CSV
./target/release/mummymaze-cli mazes/ -o results.csv

# Analyze a single sublevel
./target/release/mummymaze-cli mazes/ --file B-0.dat --sublevel 3

# BFS-only (skip Markov analysis)
./target/release/mummymaze-cli mazes/ --file B-0.dat --sublevel 3 --bfs-only
```

### Viewer

**`mummymaze-viewer`** — egui GUI for browsing levels, viewing difficulty metrics,
and playing levels with arrow keys.

```bash
# Build and run (from repo root)
cargo run --manifest-path crates/mummymaze-viewer/Cargo.toml --release -- mazes/

# Also load GA-generated JSONL levels from a directory
cargo run --manifest-path crates/mummymaze-viewer/Cargo.toml --release -- mazes/ --levels <dir>
```

The model features need the WebSocket server running. The viewer reads its address
from `MODEL_SERVER_URL` (default `ws://localhost:8765`).

#### Curriculum training from the viewer

From the repo root, start the server, then the viewer:

```bash
uv run python -m src.train.ws_server --mazes mazes/
cargo run --manifest-path crates/mummymaze-viewer/Cargo.toml --release -- mazes/
```

Open the **Curriculum** tab, press **Configure** to check the settings (they default
to the loop's recommended settings, run 2's sizes and model from
`docs/CURRICULUM_TRAINING.md` with `curriculum_loop()`'s defaults for the rest, writing
to a new `checkpoints/curriculum-gs6-<timestamp>` directory), and press **Start**. The tab
shows the round, the phase, the latest round and validation win probabilities, and
plots validation win probability per epoch; click a generated level to play it. Read
the validation curve against the dashed baseline line, the starting model's validation
win probability before any training.
**Stop** ends the run within about an epoch or a GA generation.

The **Agent policy** overlay in the maze panel shows the model the server was started
with (`--checkpoint`, `--arch`), not the one a curriculum run is training. To see how a
run's model plays its levels, restart the server on one of the run's checkpoints.

The run lives in the server process and is stopped if the viewer disconnects, by
closing it or otherwise. Launch a long research run from the command line instead
(`experiments/curriculum_gs6.py`, commands in `docs/CURRICULUM_TRAINING.md`), and
browse its levels afterwards with `--levels <checkpoint-dir>/levels`.

## Tests

```bash
# Full solver replay — verifies all 9,814 solvable levels through the JAX step function
uv run pytest tests/test_jax_solutions.py -v

# JAX vs Python engine agreement on action sequences
uv run pytest tests/test_step.py -v

# JIT/vmap smoke tests for the RL environment
uv run pytest tests/test_vmap.py -v

# Solution matching against human walkthroughs
uv run pytest tests/test_solutions.py -v

# All tests
uv run pytest -v
```

## Linting

```bash
uv run ruff check --fix && uv run ruff format && uv run ty check
```
