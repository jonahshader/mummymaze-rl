# Handoff: the training track (2026-12-06)

Your role is research lead of the training track (`docs/roles/research.md`; read it first). You work with Jonah directly and settle designs in the chat one fork at a time. Commit to `main` and push as you go.

Results and evidence: `docs/CURRICULUM_TRAINING.md`, *Runs* and *Decisions & dead ends*. The backlog is `docs/TODO.md`, *Research track*.

## The goal

A policy that plays Mummy Maze with human-like reasoning, so that levels a GA finds hard for it are hard for a person. The test of the policy is its mean win probability on the 176 held-out real gs=6 levels (`curriculum/val_mean_win_prob`) after training only on GA-generated levels: close to 1.0 would mean it learned to solve mazes instead of memorizing them.

## Where things stand

- **Nothing has run since 2026-03-28.** The track was picked up again on 2026-12-06 and that session only recovered and recorded the state; it trained nothing.
- **Two curriculum runs exist, one seed each, neither conclusive.** Run 1 (one GA of 1024, 10% target) fell from 0.78 to 0.55 over eleven rounds. Run 2 (64 GAs of 16, 50% target, threshold on the round's own levels) held 0.78 to 0.81 over four rounds and was stopped 51 minutes in. They differ in five settings, so run 2's better showing can't be credited to any one of them.
- **The GA phase is no longer the cost of a round.** In run 2 it was 510 to 560 s of a 10-minute round, because the policy forward was unjitted and recompiled every generation. Jitted with fixed shapes, 20 generations at run 2's settings take 16 s on the desktop (`docs/CURRICULUM_TRAINING.md`, *Decisions & dead ends*). No curriculum round has been run on it yet; a round should now be about 2 minutes, mostly training and the two evals.
- **The BC baseline is unverified.** The doc's "about 65%" has no run behind it, and both curriculum runs read 0.78 to 0.82 on gs=6 after one epoch.
- **GA levels are small**: 40 to 60 states a level over the first six generations from random seeds, where a real gs=6 level has about 93 winnable states alone. Whether levels that small can teach what the real ones need is an open question.
- **The code is ahead of the last run.** Since run 2, `main` gained the multi-GA commit it ran on, a lint and type cleanup, the beartype import hook, and a single Markov solver. None of that has been through a training run. The desktop's venv is synced to it and the checks and the full suite pass there (58 tests, 2026-12-06).

## Next (in order)

1. Smoke-test the curriculum script for one round into a scratch `--checkpoint-dir`, to show the cleanup commits didn't break it and that the starting checkpoint still loads under the import hook.
2. Rate `checkpoints/resnet-attn-width4/epoch050` on the real validation levels per grid size, and record it. That is the baseline every curriculum number is read against, and it settles the 65% question.
3. Re-launch run 2 with its recorded command and let it run for hours, not rounds. This is the first run that can say whether the curriculum works.

## Waiting on Jonah

- The evidence rules (`docs/TODO.md`, *Settle the evidence rules*): seeds per claimed gain, what counts as held out, and how a run is launched so it outlives its session.

## Machines

- **Desktop** (`jonah-desktop-ml`, RTX 5090): the only machine with the checkpoints and the wandb run directories (`checkpoints/resnet-attn-width4/`, `checkpoints/curriculum-gs6-run1/` and `-run2/`). It also runs other projects' training, so check and ask before taking the GPU or the cores.
- **Closet** (RTX 3060): has a clone at `~/repos/mummymaze-rl` with a venv and the mazes, but no checkpoints and no wandb history. The docs and cleanup commits of 2026-11-26 were made there.
