# src/ — Python/JAX

## Layout

- `game.py` — pure Python game engine (mutable, reference implementation)
- `env/` — JAX port: immutable pytrees, jit/vmap compatible. `step.py` is the full turn pipeline (the core game logic), `mechanics.py` the wall, gate and enemy-movement rules, `obs.py` the 10-channel CNN observation, `env.py` the gymnax-style functional wrapper, `level_load.py` / `level_bank.py` level loading and batched storage, and `canonical.py` a `flip=True` level as its `flip=False` transpose.
- `train/` — training. What holds it together:
  - One entry point, `python -m src.train config/foo.py --key=val`. A config is a `.py` file that is `exec()`'d, plus `--key=value` overrides (`configurator.py`, nanoGPT-style).
  - Every mode runs `setup_training()` (`session.py`) then `training_loop(inner_stop, outer_stop, on_round_end)` (`loop.py`). BC is one round; adversarial training is several rounds with a GA callback as `on_round_end` (`adversarial_loop.py`). Stop conditions are combinators in `stopping.py`.
  - The exception is curriculum training (`curriculum_loop.py`, `docs/CURRICULUM_TRAINING.md`): it calls `setup_training()` and then drives `train_epochs()` itself, with an evaluation after each epoch that can end the round early and a multi-GA between rounds. `experiments/curriculum_gs6.py` is its command-line wrapper.
  - `ga.py` is the GA loop with in-process batched policy inference (`run_ga`, `run_multi_ga`, MAP-Elites archive). Rust does the mutation, crossover, BFS and Markov solves.
  - `legal_actions.py` is which actions are legal in a state and the softmax over them, for a policy handed to a Rust Markov solve.
  - `markov_jax.py` is the differentiable Markov solver (surrogate gradient trick). Its docstring says how many iterations a policy needs and why it must be warm-started.
  - `ws_server.py` is the JSON-over-WebSocket server the viewer connects to, wrapping `model_server.py`.
  - Models are equinox modules registered with `@register_model` in `model.py`. `make_model` wraps a new one in `CanonicalPolicy` unless given `canonical=False`: the wrapper takes the 10-channel observation and gives the network 9, with a `flip=True` level transposed. A checkpoint records which it holds (`checkpoint.py`), and one with no record is a legacy bare network.
- `baselines/random_agent.py` — random policy baseline
- `tui.py` — terminal UI

## Stack

Python 3.13, uv, ruff, ty. Deep learning: jax[cuda13], equinox, optax.

Runtime type and shape checking via jaxtyping + beartype: `src/__init__.py` installs the import hook, so every function and dataclass under `src/` is checked against its annotations on each call, with no per-function decorators. Under `jit` that is once per trace. An annotation is a claim that gets enforced, so it must be true: the pytrees in `env/types.py` carry a leading `*batch` because they are built both single and batched.

`mummymaze_rust` is typed by a hand-written stub, `crates/mummymaze/mummymaze_rust.pyi` (`crates/CLAUDE.md`). Its dict returns are `TypedDict`s that exist only in the stub, so a module that names one in an annotation needs `from __future__ import annotations`.

Notebooks have their outputs stripped by a git filter that runs `uv run jupyter nbconvert`. It needs the `notebooks` dependency group (`uv sync --group notebooks --inexact`); without it every `git status` prints filter errors and the notebooks show as modified.

Avoid `__init__.py` re-exports — vulture can't trace them, causing false negatives. Import directly from submodules.

## Workflow

After any code changes:
```
uv run ruff check --fix && uv run ruff format && uv run ty check
```
All three pass on a clean tree, so any output is yours. Notebooks are outside the format and type checks (`pyproject.toml`).

After moderate/significant refactors:
```
uv run vulture
```
It scans `src/`, `experiments/`, `tests/` and `config/` and passes on a clean tree. A name that is used only by reflection or offered to config files goes in `ignore_names` in `pyproject.toml`, with its reason.

After changes to game logic (`game.py`, `env/step.py`, `env/mechanics.py`):
```
uv run pytest tests/test_jax_solutions.py -v
```
