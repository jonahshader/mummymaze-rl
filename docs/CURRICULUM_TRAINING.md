# Curriculum Training for Human-Like Difficulty Estimation

## Goal

Train a policy network that plays Mummy Maze with human-like reasoning, so that GA-minimized win probability under this policy correlates with human-perceived difficulty.

## Why not just use a uniform random policy?

With a uniformly random policy, GA-minimizing win probability produces levels that exploit a specific trick: the player must cart a scorpion through long traces of the maze while staying adjacent to it. Under a random policy this is nearly impossible (one wrong move = death), so these levels have extremely low win probability. But they aren't genuinely hard for humans — a human can easily see "walk the scorpion to the exit." The GA is exploiting a quirk of the random policy, not discovering true difficulty.

## Why not just use BC?

Behavioral cloning on the real levels (BFS-optimal actions) plateaus at ~65% mean win probability on a held-out validation set. The model memorizes the training levels but doesn't generalize — it hasn't learned the underlying reasoning needed for novel positions.

## The curriculum approach

Train on GA-generated levels of increasing difficulty. The GA targets levels at a chosen win probability under the current model (`--target-log-wp`), so the training data is always at the frontier of the model's ability. As the model improves, the GA generates harder levels, pushing the frontier further.

The test is the model's win probability on the real validation levels, which it never trains on. If training on generated levels at its frontier raises that toward 100%, the model has learned to solve mazes it has not seen, not memorized patterns, and GA-minimizing win probability under it should then produce levels that are hard for a reason other than a quirk of the policy. The starting checkpoint was trained on the real training levels and they are replayed during the curriculum, so the claim is about the validation levels only, not about learning from generated levels alone.

## Setup

### Model
- `resnet-attn` with `width=4`, about 4.5M parameters
- Starts from a BC-pretrained checkpoint, `checkpoints/resnet-attn-width4/epoch050` (50 epochs on the real levels). Treat that directory as read-only; curriculum runs write to their own `--checkpoint-dir`.

### Curriculum loop
```
Before round 0: evaluate the starting model on the real validation levels (the baseline)

Outer loop (rounds):
  1. Multi-GA generates N levels, one per GA run. Each run continues from its
     population of the round before, and aims at 50% policy win probability on
     a level the size of one real level
  2. A quarter of the new levels are held out; the rest, and the levels held
     out the round before, join the training set with their rotations and mirrors

  Inner loop (epochs):
    a. Train one epoch on ALL GA levels so far plus an equal-sized fresh sample
       of the real training levels (BC loss)
    b. Eval win prob on THIS ROUND'S held-out levels
    c. If it reaches the threshold → break to outer
    d. If max_epochs reached → break to outer

  Log real validation win prob for monitoring (not used for stopping)
```

The goal metric is `curriculum/val_mean_win_prob` in wandb: mean win probability on the 176 held-out real gs=6 levels, read against the baseline. A level the policy cannot win at all counts as 0. `curriculum/val_mean_win_prob_nonzero` leaves such levels out, as every number recorded before 2026-12-07 did, and exists only to compare with those; `curriculum/n_val_zero` counts them. `curriculum/round_mean_win_prob` is the stopping metric, on levels from the same GA that the model has not trained on, and `curriculum/round_train_win_prob` is the same on the round's training levels.

### Design
- **Multi-GA for diversity.** N independent GA populations step in lockstep, with inference batched across all of them. One level from each run is kept, so a round gets N different levels instead of N near-clones from one converged population.
- **Each GA run aims at a real level's size.** A run draws one real training level and is scored on policy win probability and on how far, in decades, its level's solution length and state count are from that level's (`ga_structure_weight`). Without it a GA finds a level at 50% among small random levels at once: 4 moves and 30 states at the median, against 20 and 107 for real levels.
- **GA runs carry over.** A run starts each round from its population of the round before plus fresh random levels, re-scored under the model as it now is, and returns its best level that it has not returned before (`ga_carry_over`). Starting from random levels every round, a GA cannot get far from them in 20 generations.
- **Random levels have the real levels' make-up.** The generator draws wall density and the rates of a second mummy, scorpion, traps, gate and red mummies from the real levels of the grid size (`RandomLevelConfig::for_grid_size`), and mutation can add or remove any of them.
- **The threshold is read on held-out levels.** A quarter of a round's levels are kept out of training until the next round, and the round ends when the model wins those (`holdout_frac`). On the levels just trained on, the threshold is met in one or two epochs by memorizing them.
- **Real training levels are replayed.** Each epoch adds a fresh sample of real training states the size of the GA training set (`real_replay_ratio`). The starting checkpoint was trained on those levels, so GA levels alone pull the model off them; the validation levels stay unseen either way.
- **Rotations and mirrors.** Each GA level is trained on with its dihedral variants (`dihedral_augment`).
- **Constant learning rate, AdamW.** The dataset size changes each round, so a cosine schedule doesn't apply.
- **Accumulate levels.** The model trains on all past rounds, to prevent forgetting.
- **Batched GA inference, compiled once.** Every level's states are concatenated and run through one jitted observation-plus-forward in chunks of a fixed size, over levels stacked to a power-of-2 count, so the shapes never change and nothing recompiles between generations.

Each setting named above has a value that turns it off, listed in `curriculum_loop()`'s docstring; all off, with `--weight-decay 0`, is the loop as runs 1 to 3 ran it. A run writes its settings to `<checkpoint-dir>/curriculum_config.json` and to the wandb run's config.

### Code
- `src/train/curriculum_loop.py` holds the loop, as `curriculum_loop()`, whose keyword arguments are the knobs. Its module docstring lists the events it reports through `on_event`, and its `stop_flag` ends a run between epochs or GA generations
- `experiments/curriculum_gs6.py` is the command-line wrapper over it: its flags are the function's arguments, and the commands under *Runs* run through it
- `src/train/ws_server.py` runs the same function for the viewer: a `curriculum` message carries its keyword arguments as `config` and starts it on a thread, its events come back as `curriculum_event` messages and its batch progress as `training_event`, and `stop_curriculum` or the viewer disconnecting sets its stop flag. It refuses a `checkpoint_dir` that exists and is not empty
- The viewer's Curriculum tab (`crates/mummymaze-viewer/src/curriculum_tab.rs`) sends that message and shows the events; how to start a run from it is in the README, *Viewer*. A run started there lives in the server process and stops when the viewer disconnects, so a run meant to last hours is launched with the script
- `src/train/ga.py` has `run_multi_ga` (N independent GAs, batched inference) and `run_ga` (a single GA)
- `src/train/augment.py` adds GA levels to the dataset
- `src/train/timer.py` has `SectionTimer`, whose per-section times are logged to wandb as `timing/*`
- The Rust crate does level mutation and crossover, BFS solving, state graphs and Markov win probability
- Each round's GA levels are saved as JSONL in `<checkpoint-dir>/levels/`; browse them with the viewer's `--levels` flag

## Runs

Both runs are on the wandb project `mummymaze-curriculum`, one seed each, on the RTX 5090 desktop. Checkpoints and logs are on that machine only. Open work that follows from them is in `TODO.md`.

### Run 1 (2026-03-28, commit `1a32e9d`, wandb `904u46d5`): the curriculum outpaced the model

```
uv run python -m experiments.curriculum_gs6 \
  --checkpoint checkpoints/resnet-attn-width4/epoch050 \
  --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
  --checkpoint-dir checkpoints/curriculum-gs6-run1 --wandb-project mummymaze-curriculum \
  --n-rounds 200 --max-epochs-per-round 20 --ga-generations 50 --ga-pop-size 1024 \
  --n-random-levels 256 --lr 1e-3 --batch-size 1024 \
  --target-log-wp -1.0 --win-prob-threshold 0.90
```

A single GA with a population of 1024, targeting 10% win probability, with the threshold on the real validation set. Mean validation win probability fell from 0.78 in round 0 to 0.57 at the start of round 11 and 0.55 when the run was killed, after 229 epochs and 8.8 hours. No round reached the 0.90 threshold.

### Run 2 (2026-03-28, commit `fb87e7c` plus the multi-GA work later committed as `b488a42`, wandb `6vwrl7jf`): flat, stopped too early to judge

```
uv run python -m experiments.curriculum_gs6 \
  --checkpoint checkpoints/resnet-attn-width4/epoch050 \
  --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
  --checkpoint-dir checkpoints/curriculum-gs6-run2 --wandb-project mummymaze-curriculum \
  --n-rounds 200 --max-epochs-per-round 50 --ga-generations 20 --ga-pop-size 16 --n-ga-runs 64 \
  --n-random-levels 1024 --lr 1e-3 --batch-size 2048 \
  --target-log-wp -0.3 --win-prob-threshold 0.75
```

64 GA runs of 16, targeting 50% win probability, with the threshold on the current round's levels. It differs from run 1 in the GA, the target, the threshold and its metric, and the batch size, so the two are not a controlled comparison.

| Round | Epochs to threshold | Val win prob at round end |
|---|---|---|
| 0 | 4 | 0.81 |
| 1 | 2 | 0.80 |
| 2 | 2 | 0.78 |
| 3 | 3 | 0.79 |

The run was stopped during round 3's GA phase, 51 minutes in. Validation held at 0.78 to 0.81 where run 1 had already dropped to 0.65 by its round 3, but it showed no upward trend either. A round took about 10 minutes, of which the GA phase was 510 to 560 s, training about 42 s and the two evals about 40 s together.

## Decisions & dead ends

- 2026-03-27: Train on GA levels only and hold every real level out, so that validation on real levels measures generalization and not memorization.
- 2026-03-28: Constant learning rate. A cosine schedule assumes a fixed number of steps, and the dataset grows every round.
- 2026-03-28: The threshold moved from the real validation set to the current round's GA levels. In run 1 the real-level threshold of 0.90 was never met, so every round ran to its epoch cap while validation fell.
- 2026-03-28: One GA with a large population was replaced by many small independent GAs, keeping the best of each. A converged population yields near-clones that all exploit the same weakness.
- 2026-12-06: The GA's policy forward is jitted with padded, fixed shapes. Unjitted, JAX recompiled the network for each generation's odd-sized last chunk: 24 to 28 s a generation at run 2's settings, against 0.75 s now (20 generations in 16 s, one seed of timing on the desktop). Policy win probabilities moved by up to 0.003 on 11 of 1,024 random levels against the old path, mean 0.00004. That is float32 round-off, not a change in what is computed: the old batched path and the per-level path differ from each other by as much on the same levels, whose logits span -70 to 140. A run's GA therefore selects slightly different levels than it would have before, and a win probability is good to about two decimal places.
