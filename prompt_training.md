# Handoff: the training track (2026-12-08, mid-morning)

Your role is research lead of the training track (`docs/roles/research.md`; read it first). You work with Jonah directly and settle designs in the chat one fork at a time. Commit to `main` and push as you go.

Results and evidence: `docs/CURRICULUM_TRAINING.md`, *Runs* and *Decisions & dead ends*. The backlog is `docs/TODO.md`, *Research track*. What a review of the approach set aside is in `docs/scratch_curriculum_review.md`.

## The goal

In Jonah's order (`docs/IDEAS.md`): first a training process and architecture that produce models which experience level difficulty the way humans do; second, levels that are hard for humans without gimmicks. For now the work is improving the existing design, the curriculum. Its test is the model's mean win probability on the 168 solvable held-out real gs=6 levels (`curriculum/val_mean_win_prob`, or `experiments/rate_checkpoint.py` for a checkpoint), counting a level it cannot win as 0.

## Where things stand

- **Steps 1 and 2 of the plan are done and pushed.** Illegal actions are masked before the softmax, random-level seeds are hashed, and the model sees every red (`flip=True`) level as its white transpose through `CanonicalPolicy`. New models are canonical; a checkpoint without the flag loads as a legacy model. Every level trains on four symmetries. The GA and the random generator make `flip=False` levels only.
- **The win-probability solve had a bug, now fixed** (`390c120`): it could read a level as 0 or 1 wrongly. `epoch050` reads 0.814 on gs=6 validation under the fixed solve and read 0.810 before. Every number recorded before that commit is under the old solve.
- **Naming, settled with Jonah**: the engine's frame is the transpose of the game's screen. `flip=False` is the white mummy and `flip=True` the red; the gate, on an east edge in the engine, is horizontal on screen. The human walkthrough supports it (`TODO.md`, `tests/test_solutions.py`).
- **Step 3, the gs=6 learning curve, is done**: 0.451, 0.591 and 0.697 on validation for a quarter, a half and all of the gs=6 training levels, two seeds, equal gradient steps. Still rising by 0.11 at the last doubling, and more steps on the same data do nothing. By the rule of step 4, data is the limit and the curriculum goes on; Jonah confirmed it.
- **The all-sizes canonical run is done, in two pieces** (stopped at epoch 27 for GPU memory, resumed under a cap). Over the three grid sizes it equals the old model, 0.661; at gs=6 it reads 0.782 against 0.811, at gs=8 0.650 against 0.603, at gs=10 0.545 against 0.571, one seed each and inside seed noise. The other sizes' data is worth about 0.085 at gs=6. The starting checkpoint is now `checkpoints/bc-canonical/all-s0-resume/epoch050`, 0.775 at gs=6. Jonah has not yet seen this.
- **Jonah needs the GPU's memory for other things.** He asked for a cap of about 24 GB on 2026-12-09: set `XLA_PYTHON_CLIENT_MEM_FRACTION` (the process holds about 3.5 GB beyond JAX's pool) and say what a run will take before launching it.
- **Step 5 is written and merged, and has not run on the GPU**: a fixed budget of generated states an epoch (`epoch_ga_states`, 100,000), size targets stratified over the real levels' solution lengths (`ga_stratified_targets`), and a minimum distance between the levels one GA run returns (`ga_min_return_distance`, 8). Each has a value that turns it off. The curriculum tests pass on the CPU.

## In flight

Nothing is running.

## Next (in order)

Step 6 is done and came out level: the loop, with the novelty term now on by default, does not beat its control of real levels with the same augmentation and steps (0.801 against 0.810 on gs=6 validation, two seeds, from a baseline of 0.775; `CURRICULUM_TRAINING.md`, *The loop against its control*). Steps 7 and 8 of the old plan were conditional on a win. What comes next is not decided; it is the first thing to settle with Jonah. What the record says to weigh:

- Real data helps a great deal and has not levelled off: 0.451, 0.591, 0.697 for a quarter, a half and all of the gs=6 levels, and 0.782 with the other grid sizes' levels.
- Generated levels, as the GA makes them now, do not act like more real data. They are short of their long targets (26 moves by round 6 where 31 or more were asked) and gated two to three times as often as real levels.
- A direct test of generated levels as data, which the loop comparison is not: BC from scratch on the gs=6 training levels plus as many generated ones, against the same steps on the real ones alone. Doubling the real levels was worth +0.11.
- Training on win probability directly, on generated levels only, as one arm (discussed 2026-12-08; Jonah's question, not yet a decision).
- The control uses up the 1,520 real training levels after about 23 rounds of 64, so a long control needs fewer levels a round.

## Waiting on Jonah

- Nothing new from 2026-12-08: he confirmed step 4 (the curve rises with data, so the curriculum goes on), agreed to check the minimum return distance on the GPU before changing it, and agreed to leave the looping levels in the metric (`CURRICULUM_TRAINING.md`, *Decisions & dead ends*). The budget of 100,000 states was not discussed and stays a default open to revision.
- The evidence rules (`TODO.md`, *Settle the evidence rules*): what counts as held out, and seeds per claimed gain beyond "two, or one for a long run".
- Whether to take up the set-aside objection that nothing here measures human difficulty, and when.

## Machines

- **Desktop** (`jonah-desktop-ml`, RTX 5090): the only machine with the checkpoints and the wandb run directories. `checkpoints/resnet-attn-width4/` is the old starting point and stays as it is. `checkpoints/bc-canonical/` holds the six curve runs and `all-s0`, a checkpoint an epoch; `logs/bc-canonical/` their logs (untracked) and the two driver scripts (tracked). A gs=6 BC run takes about 15 GB of the GPU and two fit; the all-sizes run does not fit beside anything. It also runs other projects' work, so check and ask before taking the GPU or the cores.
- A stale worktree of the step-5 agent is at `.claude/worktrees/agent-a36bd0764dc5b58c3` (branch `loop-fixes`, its commits now on `main`); it can be removed.
- **Closet** (RTX 3060): has a clone at `~/repos/mummymaze-rl` with a venv and the mazes, but no checkpoints and no wandb history. It is far behind `main` and needs a pull, a `uv sync` and a reinstall of the Rust extension.
