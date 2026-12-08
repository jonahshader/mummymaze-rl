# Handoff: the training track (end of 2026-12-07)

Your role is research lead of the training track (`docs/roles/research.md`; read it first). You work with Jonah directly and settle designs in the chat one fork at a time. Commit to `main` and push as you go.

Results and evidence: `docs/CURRICULUM_TRAINING.md`, *Runs*, *Comparison of the loop's changes* and *Decisions & dead ends*. The backlog is `docs/TODO.md`, *Research track*. What a review of the approach set aside is in `docs/scratch_curriculum_review.md`.

## The goal

In Jonah's order (`docs/IDEAS.md`): first a training process and architecture that produce models which experience level difficulty the way humans do; second, levels that are hard for humans without gimmicks. For now the work is improving the existing design, the curriculum, not changing the goal. Its test is the model's mean win probability on the 168 solvable held-out real gs=6 levels (`curriculum/val_mean_win_prob`), counting a level it cannot win as 0, read against the starting checkpoint's 0.773.

## Where things stand

- **The loop was rebuilt on 2026-12-07** after a review found it was not a curriculum: its levels did not get harder and were a third the size of real ones, its metric left out unwinnable levels, and training on generated levels alone pulled the model off the real ones. What changed is in `CURRICULUM_TRAINING.md`, *Design*; each change has a flag that turns it off.
- **It now ends above where it started, which no earlier run did.** Over three seeds of 16 epochs from `epoch050`: 0.843 with all changes, 0.826 for the same steps on real levels only, 0.796 for the loop as it was, against the 0.810 baseline. Replay of real levels is the largest single piece; the new GA adds about 0.011 on top. These are short runs: the direction is established, the size is not.
- **λ-weighted BC was built and is off**: it lowered validation in every seed.
- **Runs 1 to 3 all ended below their start** once their checkpoints were rated with unwinnable levels counted (0.55, 0.79, 0.75).
- **32 epochs gained nothing over 16**, in one seed an arm of a pacing sweep stopped early (`CURRICULUM_TRAINING.md`, *Pacing sweep*): validation is level at about 0.84 from epoch 10. The gain over the baseline is real and not sharper logits (rated at lower softmax temperatures).
- **The model fits and does not generalize**: it wins 0.998 of the solvable real training levels and about 0.845 of the validation ones. Whether the data or the model holds it back is not known; step 3 below is the test.
- **The loop is not a curriculum yet.** The GA meets its targets, but they do not move: 50% win probability, and one size target per GA run for the whole run. Its levels gather gates, scorpions and traps over the rounds, and each run returns a near-copy of its last level (`docs/scratch_curriculum_review.md`, *Second review*).
- **The metric is over the 168 validation levels that have a solution**; every number recorded on 2026-12-07 is restated on that scale. The loop's and the script's defaults are now the recommended settings.
- **Nothing is running.** No code for the plan below has been written.
- **Speed**: a 16-epoch run at run 2's sizes takes 4 to 8 minutes on the desktop. A round's GA is about 30 s, and an epoch grows from about 2 s to 8 s as levels accumulate (rotations and replay make an epoch about 180,000 states by round 3).
- **The viewer's Curriculum tab** runs the same loop, with the new settings and a baseline line on its plot. It has been compiled and unit-tested, and Jonah ran run 3 from an earlier version of it; the current version has not been seen on screen.
- **The full suite last passed on the desktop early on 2026-12-07** (75 Python tests, 35 Rust tests). Since then only `tests/test_curriculum_loop.py`, `tests/test_ws_curriculum.py` and `tests/test_rust_stubs.py` have been run, and pass.

## Next (in order)

Agreed with Jonah late on 2026-12-07, after the pacing sweep and Gemini's second review (`docs/scratch_curriculum_review.md`). The items are in `docs/TODO.md`.

1. Cheap fixes that every later number depends on: mask illegal actions before the softmax in the win-probability evaluation, space the random-level seeds of consecutive rounds, and add a test that a real red level, transposed and recoloured white, has the same solution length and replays.
2. Canonicalize what the model sees: every red level is transposed to a white one before the model, and its moves swapped back after. The engines keep the red rule. The GA then makes white levels only, so red mummies with a gate cannot arise, and every level has the same four symmetries.
3. Retrain the starting model from scratch on canonical input, as a learning curve: a quarter, a half and all of the real training levels, with rotations and mirrors. It gives the new baseline, the real-levels control the comparison lacked, and whether validation is still rising with data. Rate it on grid sizes 8 and 10 too.
4. Decide from the curve. Still rising with data: go on with the curriculum (5 to 8). Flat: architecture first (Gemini singles out global average pooling before the action head and no positional encoding).
5. Fix the loop: a fixed epoch budget, which also keeps real replay at half; size targets stratified over the real levels' lengths; no near-copies of a run's earlier levels.
6. A short comparison of that loop against real levels only with the same augmentation and steps, three seeds, from the new checkpoint.
7. If it wins: what should rise over rounds, prioritised sampling, and a cap on the pool, one at a time.
8. The long run, with its control.
9. The goal's own test, which nothing above measures: a check against human difficulty, and the viewer path for generating levels with the trained model.

## Waiting on Jonah

- The evidence rules (`docs/TODO.md`, *Settle the evidence rules*): seeds per claimed gain, what counts as held out, and how a run is launched so it outlives its session. The comparison used three seeds and the mean of the last four epochs; that is this session's choice, not a rule.
- Whether to take up the set-aside objection that nothing here measures human difficulty (a bounded-search agent, a small human benchmark), and when.

## Machines

- **Desktop** (`jonah-desktop-ml`, RTX 5090): the only machine with the checkpoints and the wandb run directories (`checkpoints/resnet-attn-width4/`, `checkpoints/curriculum-gs6-run1/`, `-run2/`, `curriculum-gs6-20261207-045433/` for run 3, and `checkpoints/pacing-sweep/` with a checkpoint per epoch). `logs/pacing-sweep/` holds the sweep's logs and driver, Gemini's full second review and its prompt, and under `analysis/` the three scripts behind the measurements of 2026-12-07 (run with `PYTHONPATH=.`); none of it is tracked. A run alone reserves 28 GB of the GPU, so the desktop's browser has about 2.5 GB left while one runs. It also runs other projects' training and test suites, so check and ask before taking the GPU or the cores. Two short curriculum runs fit on the GPU at once; a third process does not (`docs/roles/research.md`, *Short comparisons*).
- **Closet** (RTX 3060): has a clone at `~/repos/mummymaze-rl` with a venv and the mazes, but no checkpoints and no wandb history. It is behind `main` by this session's work and needs a pull, a `uv sync` and a reinstall of the Rust extension.
