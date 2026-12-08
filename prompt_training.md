# Handoff: the training track (2026-12-08, mid-morning)

Your role is research lead of the training track (`docs/roles/research.md`; read it first). You work with Jonah directly and settle designs in the chat one fork at a time. Commit to `main` and push as you go.

Results and evidence: `docs/CURRICULUM_TRAINING.md`, *Runs* and *Decisions & dead ends*. The backlog is `docs/TODO.md`, *Research track*. What a review of the approach set aside is in `docs/scratch_curriculum_review.md`.

## The goal

In Jonah's order (`docs/IDEAS.md`): first a training process and architecture that produce models which experience level difficulty the way humans do; second, levels that are hard for humans without gimmicks. For now the work is improving the existing design, the curriculum. Its test is the model's mean win probability on the 168 solvable held-out real gs=6 levels (`curriculum/val_mean_win_prob`, or `experiments/rate_checkpoint.py` for a checkpoint), counting a level it cannot win as 0.

## Where things stand

- **Steps 1 and 2 of the plan are done and pushed.** Illegal actions are masked before the softmax, random-level seeds are hashed, and the model sees every red (`flip=True`) level as its white transpose through `CanonicalPolicy`. New models are canonical; a checkpoint without the flag loads as a legacy model. Every level trains on four symmetries. The GA and the random generator make `flip=False` levels only.
- **The win-probability solve had a bug, now fixed** (`390c120`): it could read a level as 0 or 1 wrongly. `epoch050` reads 0.814 on gs=6 validation under the fixed solve and read 0.810 before. Every number recorded before that commit is under the old solve.
- **Naming, settled with Jonah**: the engine's frame is the transpose of the game's screen. `flip=False` is the white mummy and `flip=True` the red; the gate, on an east edge in the engine, is horizontal on screen. The human walkthrough supports it (`TODO.md`, `tests/test_solutions.py`).
- **Step 3, the gs=6 learning curve, is done**: 0.451, 0.591 and 0.697 on validation for a quarter, a half and all of the gs=6 training levels, two seeds, equal gradient steps. Still rising by 0.11 at the last doubling, and more steps on the same data do nothing. By the rule of step 4, data is the limit and the curriculum goes on. Jonah has not yet seen the curve.
- **gs=6 alone is far below the all-sizes checkpoint** (0.697 against 0.814). The all-sizes canonical run says whether that is the other grid sizes' data or the canonical input.
- **Step 5 is written and merged, and has not run on the GPU**: a fixed budget of generated states an epoch (`epoch_ga_states`, 100,000), size targets stratified over the real levels' solution lengths (`ga_stratified_targets`), and a minimum distance between the levels one GA run returns (`ga_min_return_distance`, 8). Each has a value that turns it off. The curriculum tests pass on the CPU.

## In flight

- **`all-s0`**, BC from scratch on all three grid sizes, canonical, 50 epochs (wandb `5u9tq9ub`, `checkpoints/bc-canonical/all-s0`, log `logs/bc-canonical/all-s0.log`). Started 2026-12-08 08:56, about 17 minutes an epoch, so it should end near 23:00. It runs alone: beside a gs=6 run it ran out of GPU memory. It was launched detached and outlives the session. Nothing else may use the GPU until it ends.

## Next (in order)

1. When `all-s0` ends, rate it on gs=6, 8 and 10 (`uv run python -m experiments.rate_checkpoint checkpoints/bc-canonical/all-s0/epoch050 --grid-sizes 6 8 10 --split val`, and a few earlier epochs on gs=6) and record it under *BC from scratch on canonical input*, against `epoch050`'s 0.814, 0.605 and 0.569. Near 0.81 on gs=6: canonical input costs nothing, the other sizes' data is worth about 0.12, and `all-s0` is the new starting checkpoint. Clearly below: stop and take it to Jonah before anything is built on it.
2. Check step 5 on the GPU with one short curriculum run from the new checkpoint: how many of the 64 GA runs return a level each round at a distance of 8 (`curriculum/ga_n_runs_returned`), the epoch's time under the budget, and whether restarted runs still meet their size targets in 20 generations. If rounds come back far short of 64 levels, lower the distance or keep a run's population when it returns nothing, and ask Jonah which.
3. Step 6: the fixed loop against real levels only with the same augmentation and steps, from the new checkpoint, two seeds an arm (Jonah's call on seeds, 2026-12-07; add a third if the arms overlap). The real-levels control with rotations and mirrors is the one the last comparison lacked.
4. Step 7, if the loop wins: what should rise over rounds, prioritised sampling, and a cap on the pool, one at a time.
5. Step 8: the long run, with its control, one seed each.
6. Step 9, the goal's own test, which nothing above measures: a check against human difficulty, and the viewer path for generating levels with the trained model.

## Waiting on Jonah

- **The curve and step 4's call.** Rising with data means the curriculum goes on; say so and confirm.
- **Three defaults in step 5** that were chosen from the record, not settled with him: the budget of 100,000 states; a GA run with no level far enough from its earlier ones returns nothing that round and restarts from random levels; and the distance does not see a rotated or mirrored copy as near.
- **Whether a level the policy can only leave a loop on by float32 rounding should count as 0** (`TODO.md`, *A policy that loops for 1e30 moves*). It is worth up to about 0.015 of the validation mean, the size of the effects being measured.
- The evidence rules (`TODO.md`, *Settle the evidence rules*): what counts as held out, and seeds per claimed gain beyond "two, or one for a long run".
- Whether to take up the set-aside objection that nothing here measures human difficulty, and when.

## Machines

- **Desktop** (`jonah-desktop-ml`, RTX 5090): the only machine with the checkpoints and the wandb run directories. `checkpoints/resnet-attn-width4/` is the old starting point and stays as it is. `checkpoints/bc-canonical/` holds the six curve runs and `all-s0`, a checkpoint an epoch; `logs/bc-canonical/` their logs (untracked) and the two driver scripts (tracked). A gs=6 BC run takes about 15 GB of the GPU and two fit; the all-sizes run does not fit beside anything. It also runs other projects' work, so check and ask before taking the GPU or the cores.
- A stale worktree of the step-5 agent is at `.claude/worktrees/agent-a36bd0764dc5b58c3` (branch `loop-fixes`, its commits now on `main`); it can be removed.
- **Closet** (RTX 3060): has a clone at `~/repos/mummymaze-rl` with a venv and the mazes, but no checkpoints and no wandb history. It is far behind `main` and needs a pull, a `uv sync` and a reinstall of the Rust extension.
