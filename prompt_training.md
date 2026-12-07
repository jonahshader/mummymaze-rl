# Handoff: the training track (2026-12-07)

Your role is research lead of the training track (`docs/roles/research.md`; read it first). You work with Jonah directly and settle designs in the chat one fork at a time. Commit to `main` and push as you go.

Results and evidence: `docs/CURRICULUM_TRAINING.md`, *Runs*, *Comparison of the loop's changes* and *Decisions & dead ends*. The backlog is `docs/TODO.md`, *Research track*. What a review of the approach set aside is in `docs/scratch_curriculum_review.md`.

## The goal

In Jonah's order (`docs/IDEAS.md`): first a training process and architecture that produce models which experience level difficulty the way humans do; second, levels that are hard for humans without gimmicks. For now the work is improving the existing design, the curriculum, not changing the goal. Its test is the model's mean win probability on the 168 solvable held-out real gs=6 levels (`curriculum/val_mean_win_prob`), counting a level it cannot win as 0, read against the starting checkpoint's 0.773.

## Where things stand

- **The loop was rebuilt on 2026-12-07** after a review found it was not a curriculum: its levels did not get harder and were a third the size of real ones, its metric left out unwinnable levels, and training on generated levels alone pulled the model off the real ones. What changed is in `CURRICULUM_TRAINING.md`, *Design*; each change has a flag that turns it off.
- **It now ends above where it started, which no earlier run did.** Over three seeds of 16 epochs from `epoch050`: 0.843 with all changes, 0.826 for the same steps on real levels only, 0.796 for the loop as it was, against the 0.810 baseline. Replay of real levels is the largest single piece; the new GA adds about 0.011 on top. These are short runs: the direction is established, the size is not.
- **λ-weighted BC was built and is off**: it lowered validation in every seed.
- **Runs 1 to 3 all ended below their start** once their checkpoints were rated with unwinnable levels counted (0.55, 0.79, 0.75).
- **32 epochs gained nothing over 16**, in one seed an arm of a pacing sweep stopped early (`CURRICULUM_TRAINING.md`, *Pacing sweep*). The next experiment is a fixed epoch budget with prioritised sampling (`docs/TODO.md`), ahead of the long run in *Next* below.
- **Speed**: a 16-epoch run at run 2's sizes takes 4 to 8 minutes on the desktop. A round's GA is about 30 s, and an epoch grows from about 2 s to 8 s as levels accumulate (rotations and replay make an epoch about 180,000 states by round 3).
- **The viewer's Curriculum tab** runs the same loop, with the new settings and a baseline line on its plot. It has been compiled and unit-tested, and Jonah ran run 3 from an earlier version of it; the current version has not been seen on screen.
- **The suite passes on the desktop** (75 Python tests, 35 Rust tests, 2026-12-07).

## Next (in order)

1. A longer run of the new loop at its defaults, from `epoch050`, with wandb, and a real-levels-only control of the same length beside it. The comparison's command is in `CURRICULUM_TRAINING.md`; drop `--win-prob-threshold 1.1` and the round and epoch caps of the short runs, and choose the threshold with item 2 in mind.
2. Decide how a round should end. Held-out round win probability stays at 0.50 to 0.64 against a threshold of 0.75, so at the current settings every round runs to its epoch cap (`docs/TODO.md`).
3. Close the gap in solution length: GA levels are 10 to 16 moves at the median against 20 for real levels, at the same state count.
4. Rate `epoch050` on grid sizes 8 and 10, which settles the doc's "about 65%".

## Waiting on Jonah

- The evidence rules (`docs/TODO.md`, *Settle the evidence rules*): seeds per claimed gain, what counts as held out, and how a run is launched so it outlives its session. The comparison used three seeds and the mean of the last four epochs; that is this session's choice, not a rule.
- Whether to take up the set-aside objection that nothing here measures human difficulty (a bounded-search agent, a small human benchmark), and when.

## Machines

- **Desktop** (`jonah-desktop-ml`, RTX 5090): the only machine with the checkpoints and the wandb run directories (`checkpoints/resnet-attn-width4/`, `checkpoints/curriculum-gs6-run1/`, `-run2/` and `curriculum-gs6-20261207-045433/` for run 3). It also runs other projects' training and test suites, so check and ask before taking the GPU or the cores. Two short curriculum runs fit on the GPU at once; a third process does not (`docs/roles/research.md`, *Short comparisons*).
- **Closet** (RTX 3060): has a clone at `~/repos/mummymaze-rl` with a venv and the mazes, but no checkpoints and no wandb history. It is behind `main` by this session's work and needs a pull, a `uv sync` and a reinstall of the Rust extension.
