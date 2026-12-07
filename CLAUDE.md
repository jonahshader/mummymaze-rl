# CLAUDE.md

Training an RL agent to play Mummy Maze Deluxe using JAX, in order to generate levels whose difficulty matches what a human perceives. See `docs/IDEAS.md` for goals and research directions, and `docs/TODO.md` for what is open now.

This file holds what nearly every session needs. Rules for one area go in that directory's `CLAUDE.md` (`src/`, `crates/`), and `docs/CLAUDE.md` indexes the docs.

## Project Structure

- `src/` — Python/JAX: game engine, RL environment, training pipeline
- `crates/mummymaze/` — Rust: engine, BFS solver, state graph, Markov analysis (PyO3 bindings)
- `crates/mummymaze-viewer/` — Rust/egui: playable maze, state graph, training metrics
- `config/` — training configs for `python -m src.train`
- `experiments/` — one-off experiment scripts (curriculum, BC vs direct)
- `tests/` — pytest suite; `notebooks/` — analysis notebooks
- `mazes/` — `.dat` level files (100 pyramids, 10,000 sublevels; `B-100.dat` is empty)
- `docs/` — game rules, research ideas, binary analysis notes, `TODO.md`

## Key Design Constraints

- `grid_size` is the only trace-time constant (Python int). Different grid sizes (6/8/10) produce different compiled functions.
- Everything else (is_red, has_key_gate, entity counts) is a runtime value with masks, enabling vmap across heterogeneous levels.
- Both engines (Python/JAX and Rust) must agree exactly. The JAX env is verified against 9,814 BFS solutions via `tests/test_jax_solutions.py`.
- Game rules are subtle — see `docs/GAME_RULES.md` for the full verified spec. Do not change game logic without re-running the solution replay test.

## Code Style Preferences

- Use callbacks/lambdas for side effects (logging, checkpointing, evaluation) rather than threading config values through function signatures. Let the caller construct the callable with whatever it needs captured in the closure.

## Version Control

Commit directly to `main` and push eagerly, as soon as a commit is checked. This is a solo repo with no pull requests, so this overrides the harness defaults of branching first and of pushing only when asked. Keep commits atomic, one logical change each.

## Running Things

The machine is shared with training runs from other projects. Before starting anything that takes the GPU or most of the cores, such as a training run, a release build or the full test suite, check that nothing else is running (`nvidia-smi`, `uptime`), and ask if something is.

A training result is recorded in the tracked docs, not left in a log (`docs/roles/research.md`, *Recording*).

## Documentation Hygiene

Keep docs accurate — when changing code, update any docs that reference it, in the same commit. Prefer pointing to source of truth (code, tests) over duplicating details that go stale. If a document has served its purpose (e.g., a planning doc for completed work), delete it and move anything still open to `docs/TODO.md`. The rules and the index are in `docs/CLAUDE.md`.

When you find a pre-existing problem while working on something else, such as a latent bug, dead code or a stale doc, fix it in its own commit if the fix is obvious and low-risk. Otherwise add it to `docs/TODO.md`. Either way, tell Jonah what you found.

## Working with Claude

Auto-memory is only for facts about this machine, such as driver quirks and local paths. This overrides the harness default. Anything about the project goes in the tracked docs, in the same commit as the work.

In design discussions, work through one fork at a time and give a short recommendation.

## Roles

A session has no role unless its kickoff names one. A named role has a doc to read before doing anything else. A research lead runs the training track with Jonah turn by turn (`docs/roles/research.md`): setting up, running and reading runs, and what a recorded result carries. Its handoff brief is `prompt_training.md`, rewritten at each handoff.
