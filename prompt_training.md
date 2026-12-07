# Handoff: the training track (2026-12-06)

Your role is research lead of the training track (`docs/roles/research.md`; read it first). You work with Jonah directly and settle designs in the chat one fork at a time. Commit to `main` and push as you go.

Results and evidence: `docs/CURRICULUM_TRAINING.md`, *Runs* and *Decisions & dead ends*. The backlog is `docs/TODO.md`, *Research track*.

## The goal

A policy that plays Mummy Maze with human-like reasoning, so that levels a GA finds hard for it are hard for a person. The test of the policy is its mean win probability on the 176 held-out real gs=6 levels (`curriculum/val_mean_win_prob`) after training only on GA-generated levels: close to 1.0 would mean it learned to solve mazes instead of memorizing them.

## Where things stand

- **Nothing has run since 2026-03-28.** The track was picked up again on 2026-12-06 and that session only recovered and recorded the state; it trained nothing.
- **Two curriculum runs exist, one seed each, neither conclusive.** Run 1 (one GA of 1024, 10% target) fell from 0.78 to 0.55 over eleven rounds. Run 2 (64 GAs of 16, 50% target, threshold on the round's own levels) held 0.78 to 0.81 over four rounds and was stopped 51 minutes in. They differ in five settings, so run 2's better showing can't be credited to any one of them.
- **The GA phase is no longer the cost of a round.** In run 2 it was 510 to 560 s of a 10-minute round, because the policy forward was unjitted and recompiled every generation (`docs/CURRICULUM_TRAINING.md`, *Decisions & dead ends*). On the current code, a two-round smoke run at run 2's settings from the real checkpoint (2026-12-06, desktop, through the WebSocket server, no wandb, scratch directory) took 14 s for a round's 20-generation GA, about 4 s an epoch and under 1 s for both evals once compiled; the first epoch and first eval each pay a one-off compile of 20 to 50 s. Validation read 0.83 after the first epoch, in line with run 2's 0.82.
- **Curriculum training can be started from the viewer** (the Curriculum tab; README, *Curriculum training from the viewer*). The loop is `src/train/curriculum_loop.py`, and the script and the server both run it. The server path is tested end to end, including stop and disconnect; the tab itself has only been compiled and unit-tested, never seen on screen. A viewer-started run stops when the viewer disconnects, so the long run still goes through the script.
- **The approach is under review** (`docs/scratch_curriculum_review.md`, 2026-12-07; read it before planning a run). Two independent reads agree the loop is not yet a curriculum: its GA levels are a third the size of real ones and do not get harder. The reported validation number also leaves out levels the policy cannot win at all: the starting checkpoint is 0.83 as reported and 0.78 counting them. A third run, `dx9p0oze`, started from the viewer at run 2's settings, drifted from 0.83 to 0.75 over 14 rounds; it is not yet recorded under *Runs*.
- **GA levels are small**: 40 to 60 states a level over the first six generations from random seeds, where a real gs=6 level has about 93 winnable states alone. Whether levels that small can teach what the real ones need is an open question.
- **The code is ahead of the last run.** Since run 2, `main` gained the multi-GA commit it ran on, a lint and type cleanup, the beartype import hook, and a single Markov solver. None of that has been through a training run. The desktop's venv is synced to it and the checks and the full suite pass there (58 tests, 2026-12-06).

## Next (in order)

1. Open the Curriculum tab once and start a short run, to confirm the tab works on screen (Jonah, or a session with him watching).
2. Rate `checkpoints/resnet-attn-width4/epoch050` on the real validation levels per grid size, and record it. That is the baseline every curriculum number is read against, and it settles the 65% question.
3. Work through `docs/TODO.md`, *Act on the curriculum review*, starting with the metric fix. Another long run at run 2's settings is not worth launching before the GA produces harder levels.

## Waiting on Jonah

- The evidence rules (`docs/TODO.md`, *Settle the evidence rules*): seeds per claimed gain, what counts as held out, and how a run is launched so it outlives its session.

## Machines

- **Desktop** (`jonah-desktop-ml`, RTX 5090): the only machine with the checkpoints and the wandb run directories (`checkpoints/resnet-attn-width4/`, `checkpoints/curriculum-gs6-run1/` and `-run2/`). It also runs other projects' training, so check and ask before taking the GPU or the cores.
- **Closet** (RTX 3060): has a clone at `~/repos/mummymaze-rl` with a venv and the mazes, but no checkpoints and no wandb history. The docs and cleanup commits of 2026-11-26 were made there.
