# Curriculum Training for Human-Like Difficulty Estimation

## Goal

Train a policy network that plays Mummy Maze with human-like reasoning, so that GA-minimized win probability under this policy correlates with human-perceived difficulty.

## Why not just use a uniform random policy?

With a uniformly random policy, GA-minimizing win probability produces levels that exploit a specific trick: the player must cart a scorpion through long traces of the maze while staying adjacent to it. Under a random policy this is nearly impossible (one wrong move = death), so these levels have extremely low win probability. But they aren't genuinely hard for humans — a human can easily see "walk the scorpion to the exit." The GA is exploiting a quirk of the random policy, not discovering true difficulty.

## Why not just use BC?

Behavioral cloning on the real levels (BFS-optimal actions) does not carry over to levels it was not trained on. The BC checkpoint `epoch050` wins nearly every solvable gs=6 training level (*Pacing sweep* below), and of the solvable validation levels 0.814 at gs=6, 0.605 at gs=8 and 0.569 at gs=10, which is 0.66 over the three (*Rating of the starting checkpoint* below). The model memorizes the training levels but doesn't generalize — it hasn't learned the underlying reasoning needed for novel positions.

## The curriculum approach

Train on GA-generated levels of increasing difficulty. The GA targets levels at a chosen win probability under the current model (`--target-log-wp`), so the training data is always at the frontier of the model's ability. As the model improves, the GA generates harder levels, pushing the frontier further.

The test is the model's win probability on the real validation levels, which it never trains on. If training on generated levels at its frontier raises that toward 100%, the model has learned to solve mazes it has not seen, not memorized patterns, and GA-minimizing win probability under it should then produce levels that are hard for a reason other than a quirk of the policy. The starting checkpoint was trained on the real training levels and they are replayed during the curriculum, so the claim is about the validation levels only, not about learning from generated levels alone.

## Setup

### Model
- `resnet-attn` with `width=4`, about 4.5M parameters
- Starts from a BC-pretrained checkpoint, `checkpoints/resnet-attn-width4/epoch050` (50 epochs on the real levels). Treat that directory as read-only; curriculum runs write to their own `--checkpoint-dir`.
- A new model is a `CanonicalPolicy` (`src/train/model.py`): a wrapper that gives the network every `flip=True` level as its transpose, which is a `flip=False` level (`src/env/canonical.py`), on 9 channels with no flip channel, and exchanges north with west and south with east in the logits. Callers, the engines and the dataset are unchanged: states and actions stay in the level's own frame. `"canonical": false` in the hparams builds the bare 10-channel network instead.
- A checkpoint says which it holds, as `hparams.canonical` in its `training_state.json`, written from the model itself. Loading builds what the file says; hparams passed with `--checkpoint` may leave the flag out but may not contradict it. A file with no flag is a legacy 10-channel model and loads unwrapped, with a printed line saying so: `epoch050` and every checkpoint of the runs below are such.

### Curriculum loop
```
Before round 0: evaluate the starting model on the real validation levels (the baseline)

Outer loop (rounds):
  1. Multi-GA generates up to N levels, at most one per GA run. Each run
     continues from its population of the round before, and aims at 50%
     policy win probability on a level the size of one real level: one level
     from each of N equal strata of the real levels' solution lengths, kept
     for the whole run. A run returns its best level that differs from each
     level it returned before in at least 8 walls and entity positions; a run
     with none returns nothing and starts the next round from random levels
  2. A quarter of the new levels are held out; the rest, and the levels held
     out the round before, join the training set with their rotations and mirrors

  Inner loop (epochs):
    a. Train one epoch on a fresh sample of 100,000 of the GA levels' states
       so far (all of them while fewer) plus an equal-sized fresh sample of
       the real training levels' states (BC loss)
    b. Eval win prob on THIS ROUND'S held-out levels
    c. If it reaches the threshold → break to outer
    d. If max_epochs reached → break to outer

  Log real validation win prob for monitoring (not used for stopping)
```

`--level-source real` is the control arm: no GA runs, and step 1 draws N of the solvable real training levels instead, none drawn before in the run. Everything after step 1 is the same.

The goal metric is `curriculum/val_mean_win_prob` in wandb: mean win probability on the 168 held-out real gs=6 levels that have a solution, read against the baseline. The validation split has 176 levels; BFS finds no solution for 8 of them (and for 68 of the 1,588 training levels), and those are left out, since they score 0 under any policy. A level the policy cannot win at all counts as 0. `curriculum/val_mean_win_prob_nonzero` leaves such levels out, as every number recorded before 2026-12-07 did, and exists only to compare with those; `curriculum/n_val_zero` counts them. `curriculum/round_mean_win_prob` is the stopping metric, on levels from the same GA that the model has not trained on, and `curriculum/round_train_win_prob` is the same on the round's training levels.

### Design
- **Multi-GA for diversity.** N independent GA populations step in lockstep, with inference batched across all of them. At most one level from each run is kept, so a round gets up to N different levels instead of N near-clones from one converged population.
- **Each GA run aims at a real level's size.** A run is given one real training level and is scored on policy win probability and on how far, in decades, its level's solution length and state count are from that level's (`ga_structure_weight`). Without it a GA finds a level at 50% among small random levels at once: 4 moves and 30 states at the median, against 20 and 107 for real levels.
- **The runs' targets are stratified over the real levels' lengths.** The solvable real training levels are sorted by solution length, ties by state count, and cut into one equal-count stratum per run, and each run draws its level from its own stratum (`ga_stratified_targets`, `ga_size_targets`). A run keeps its target for the whole training run.
- **GA runs carry over.** A run starts each round from its population of the round before plus fresh random levels, re-scored under the model as it now is (`ga_carry_over`). Starting from random levels every round, a GA cannot get far from them in 20 generations.
- **A run returns no near-copy of its earlier levels.** It returns its best level that no run has returned and that is at least 8 from every level it returned before (`ga_min_return_distance`), where the distance counts the wall segments and entity positions that differ (`level_distance` in `curriculum_loop.py`). Inside a run, a level's fitness is lowered by `ga_novelty_weight`, 0.3, times max(0, 1 − d / `ga_min_return_distance`), d its distance from the run's nearest earlier level (`novelty_penalty`), so a population is pushed off its earlier levels while it evolves; the docstring says what a weight is worth against the fitness's other terms. With it 61 to 64 of the 64 runs return a level a round, against 41 to 47 without (*What an empty GA run does*). A run with no level that far returns nothing that round and starts the next from the fresh random levels alone (`ga_restart_empty_runs`): its population is a cluster around its earlier levels; `ga_restart_empty_runs=False` instead keeps its population, which with the term on hardly matters, since a run is empty about once in 64. A round can then have fewer than N levels, and a quarter of however many it has are held out. `round_end` and wandb carry how many runs returned a level and the median distance of a returned level from its run's nearest earlier one.
- **Random levels have the real levels' make-up.** The generator draws wall density and the rates of a second mummy, scorpion, traps and gate from the real levels of the grid size (`RandomLevelConfig::for_grid_size`), and mutation can add or remove any of them.
- **Generated levels are `flip=False`.** The generator's flip probability and the mutation weight `w_flip` are 0, crossover takes `flip` from a parent, and a GA takes a `flip=True` seed as its transpose. A `flip=True` level is one the network sees as a `flip=False` level anyway, and one with a gate cannot be shown to it at all: such a level raises where it would become model input or training data (`require_canonicalizable` in `src/env/canonical.py`). A run's `levels/*.jsonl` from before 2026-12-08 can hold some, and loading those into a dataset now raises.
- **The threshold is read on held-out levels.** A quarter of a round's levels are kept out of training until the next round, and the round ends when the model wins those (`holdout_frac`). On the levels just trained on, the threshold is met in one or two epochs by memorizing them.
- **Real training levels are replayed.** Each epoch adds a fresh sample of real training states the size of the epoch's GA states (`real_replay_ratio`). The starting checkpoint was trained on those levels, so GA levels alone pull the model off them; the validation levels stay unseen either way.
- **An epoch has a fixed budget of GA states.** Each epoch draws 100,000 GA training states without replacement from every one accumulated so far, or takes all of them while there are fewer (`epoch_ga_states`), so epochs stop growing with the round and replay, which cannot exceed the 147,908 real training states, stays at half. The states are drawn one by one: a level's four orientations are separate states of the pool.
- **Every state counts the same in the loss.** `state_weighting="lambda"` instead weights each GA state by its expected visits under the current policy (`src/train/lambda_weights.py`). It is off: it lowered validation in every seed of the comparison below.
- **Rotations and mirrors.** Each GA level is trained on with its 180° rotation and its two mirrors (`dihedral_augment`, `dihedral_variants` in `src/train/augment.py`), four inputs in all, with a gate or without. The other four symmetries of the square exchange rows and columns, which toggles `flip`; the wrapper transposes such a level back, so each would reach the network as one of the first four again.
- **The control is the loop with real levels in place of generated ones** (`level_source="real"`). Wherever a multi-GA's levels would be taken, before round 0 and after each round, the loop draws `n_ga_runs` of the 1,520 solvable real gs=6 training levels, the set the runs' size targets come from, uniformly and without replacement across the run, by a generator seeded by the run's seed and the round (`draw_real_levels`); a run that would draw more than are left raises. From there they are GA levels in every respect: held out, joined to the pool with their rotations and mirrors, drawn into the epoch's budget with replay on top, and saved with their place in the draw as `ga_run`. So the two arms match in epochs, augmentation and schedule, and closely in gradient steps, since GA levels are sized to real ones, and the control adds no level the starting checkpoint has not trained on. A drawn level is then in the pool and also among the real states replay draws from. No GA runs or compiles; `round_end` has no GA stats and counts the levels drawn as `n_runs_returned`.
- **Constant learning rate, AdamW.** A round ends when its threshold is met, so a run's number of steps is not known in advance and a cosine schedule doesn't apply.
- **Accumulate levels.** The pool an epoch draws from holds every past round's levels, to prevent forgetting.
- **Batched GA inference, compiled once.** Every level's states are concatenated and run through one jitted observation-plus-forward in chunks of a fixed size, over levels stacked to a power-of-2 count, so the shapes never change and nothing recompiles between generations.

Each setting named above has a value that turns it off, listed in `curriculum_loop()`'s docstring; all off, with `--weight-decay 0`, is the loop as runs 1 to 3 ran it. A run writes its settings to `<checkpoint-dir>/curriculum_config.json` and to the wandb run's config.

The defaults of `curriculum_loop()`, of the script's flags and of the viewer's Curriculum tab are the same recommended settings: run 2's sizes, a 50% target and a 0.75 threshold, with `lr` 3e-4. The model is not defaulted alike: the function and the script build a `cnn` from scratch unless given `--arch`, `--hparams` and `--checkpoint`, as the commands under *Runs* are, and the tab fills in the `resnet-attn` checkpoint.

### Code
- `src/train/curriculum_loop.py` holds the loop, as `curriculum_loop()`, whose keyword arguments are the knobs. Its module docstring lists the events it reports through `on_event`, and its `stop_flag` ends a run between epochs or GA generations
- `experiments/curriculum_gs6.py` is the command-line wrapper over it: its flags are the function's arguments, and the commands under *Runs* run through it
- `src/train/ws_server.py` runs the same function for the viewer: a `curriculum` message carries its keyword arguments as `config` and starts it on a thread, its events come back as `curriculum_event` messages and its batch progress as `training_event`, and `stop_curriculum` or the viewer disconnecting sets its stop flag. It refuses a `checkpoint_dir` that exists and is not empty
- The viewer's Curriculum tab (`crates/mummymaze-viewer/src/curriculum_tab.rs`) sends that message and shows the events; how to start a run from it is in the README, *Viewer*. A run started there lives in the server process and stops when the viewer disconnects, so a run meant to last hours is launched with the script
- `src/train/ga.py` has `run_multi_ga` (N independent GAs, batched inference) and `run_ga` (a single GA)
- `src/train/augment.py` adds GA levels to the dataset
- `src/train/lambda_weights.py` computes the optional λ state weights, aligned to the dataset's rows by passing each level's own rows to the Rust adjoint solve
- `src/train/timer.py` has `SectionTimer`, whose per-section times are logged to wandb as `timing/*`
- The Rust crate does level mutation and crossover, BFS solving, state graphs and Markov win probability
- Each round's GA levels are saved as JSONL in `<checkpoint-dir>/levels/`; browse them with the viewer's `--levels` flag. A GA level's line is its `Level.to_json()` with three more keys, the run that returned it (`ga_run`) and that run's target (`ga_target_bfs_moves`, `ga_target_n_states`, when the runs have targets), which `Level.from_json` and the viewer ignore; the random levels of a cold start have none. The runs' targets are also in `<checkpoint-dir>/ga_targets.json`. A run of the control saves its real levels the same way, each with its place in the round's draw as `ga_run` and no target, and writes no `ga_targets.json`

## Runs

Runs 1 to 3 are on the wandb project `mummymaze-curriculum`, one seed each, on the RTX 5090 desktop. Checkpoints and logs are on that machine only. Their validation numbers are in the measure of the time, which left out unwinnable levels (see below). Open work that follows from them is in `TODO.md`.

Every win probability recorded before commit `390c120` (2026-12-08), which is every number in this section but the rating of the starting checkpoint just below, is under the win-probability solve of the time, under which `epoch050` read 0.810 on the solvable gs=6 validation levels; under the solve as it is now it reads 0.814, and none of those numbers has been rated again.

### Rating of the starting checkpoint (2026-12-08, commit `1c2d01d` plus `experiments/rate_checkpoint.py`, which this record was committed with; desktop)

```
uv run python -m experiments.rate_checkpoint checkpoints/resnet-attn-width4/epoch050 \
  --grid-sizes 6 8 10 --split val
```

Mean policy win probability over the validation split's levels that BFS can solve, a level the policy cannot win counting as 0:

| Grid size | Mean win probability | Solvable levels | Unsolvable, left out | Reading 0 |
|---|---|---|---|---|
| 6 | 0.814 | 168 | 8 | 1 |
| 8 | 0.605 | 196 | 8 | 1 |
| 10 | 0.569 | 155 | 1 | 0 |

Over the 519 levels of the three sizes it is 0.662, which is the "about 65%" this doc used to give for BC without saying what it was over. The checkpoint was trained on all three sizes, and plays the smallest best. One run on the GPU; a win probability is good to about two decimal places (*Decisions & dead ends*, 2026-12-06).

### BC from scratch on canonical input: learning curve on gs=6 (2026-12-08, commits `be3217a` to `779f965`, desktop)

Whether validation is held back by the data: a canonical `resnet-attn` (width 4) trained by BC from scratch on gs=6 levels only, on a quarter, a half and all of the training levels, two seeds. The driver is `logs/bc-canonical/run.sh` (and `rerun.sh`), which holds the launch lines; one run is

```
uv run python -m src.train config/bc_default.py --arch=resnet-attn \
  --hparams="{'attn_res': True, 'width': 4}" --lr=0.002 --batch_size=1024 \
  --dihedral_augment=true --wandb_project=mummymaze --grid_sizes=[6] \
  --train_fraction=<1.0|0.5|0.25> --epochs=<100|200|400> --seed=<s> --subset_seed=<s> \
  --run_id=<name> --checkpoint_dir=checkpoints/bc-canonical/<name> \
  --metrics_path=logs/bc-canonical/<name>.level_metrics.json
```

The arms differ in the fraction of training levels, and in epochs so that every arm takes the same number of gradient steps (56,000 to 58,400; the warmup-cosine schedule spans them). A seed's quarter is inside its half. Mean win probability over the 168 solvable gs=6 validation levels, mean of the last 4 epochs, by `experiments/rate_checkpoint.py` on the CPU; train is the last epoch over all 1,520 solvable gs=6 training levels, whichever of them the run trained on:

| Run | Training levels | Epochs | Seed | wandb | Val | Train (all 1,520) |
|---|---|---|---|---|---|---|
| `gs6-f025-s0` | 397 | 400 | 0 | `o5ki49bb` | 0.457 | 0.633 |
| `gs6-f025-s1` | 397 | 400 | 1 | `l8mze9lm` | 0.444 | 0.652 |
| `gs6-f050-s0` | 794 | 200 | 0 | `oh7uem39` | 0.607 | 0.818 |
| `gs6-f050-s1` | 794 | 200 | 1 | `ueadzml2` | 0.576 | 0.796 |
| `gs6-f100-s0` | 1,588 | 100 | 0 | `3awvp89r` | 0.707 | 0.999 |
| `gs6-f100-s1` | 1,588 | 100 | 1 | `lmvfx1bj` | 0.688 | 1.000 |

- **Validation rises steeply with data and has not levelled off**: 0.451, 0.591 and 0.697 for a quarter, a half and all, so +0.14 and +0.11 for each doubling. The seeds of an arm are 0.013 to 0.031 apart and the arms do not overlap. Two seeds, one architecture, one grid size.
- **More steps on the same data do nothing.** `gs6-f100-s0` reads 0.661, 0.669, 0.701, 0.694 and 0.708 at epochs 10, 25, 50, 75 and 100; `gs6-f050-s0` 0.608, 0.598 and 0.607 at 50, 100 and 200; `gs6-f025-s0` 0.441, 0.444 and 0.457 at 100, 200 and 400. Each model wins the levels it trained on and no more of the others as it trains on.
- **gs=6 alone is far below the all-sizes checkpoint**: 0.697 against `epoch050`'s 0.814 on the same levels. The two differ in the canonical input and in the levels of grid sizes 8 and 10, about 18 times the states; the all-sizes canonical run below separates them.
- Seeds from scratch differ by more than fine-tuning seeds did (about 0.02 against 0.01), part of it the draw of the subset.
- Two runs shared the GPU, at about 15 GB each. `gs6-f050-s1` ran out of GPU memory two minutes after its first start (wandb `kk652vtj`), in the seconds after the run before it in its lane had exited, and was run again at the end; the cause was not found. `gs6-f100-s0` started from `be3217a`, `gs6-f100-s1` from `ee45a87`, the first halves and `gs6-f025-s1` from `f5df34d`, and `gs6-f025-s0` and the second `gs6-f050-s1` from `779f965`; the four commits differ in the driver scripts and two docs.

**The all-sizes run**, `all-s0`: the same command without the three data flags, `--epochs=50 --seed=0`, as `epoch050` was trained but canonical and on four symmetries a level, so 467,700 steps where that run had 646,900. It ran in two pieces. Epochs 1 to 27 are `checkpoints/bc-canonical/all-s0` (wandb `5u9tq9ub`, commit `779f965`, alone on the GPU, where it grew to 30 GB); it was stopped by hand on 2026-12-08 16:32 because the GPU's memory was needed. Epochs 28 to 50 are `checkpoints/bc-canonical/all-s0-resume` (wandb `9lookbcs`, commit `2fa9eeb`, `logs/bc-canonical/resume_all.sh`), resumed from `epoch027` with `--epochs=23 --schedule_epochs=50` and `XLA_PYTHON_CLIENT_MEM_FRACTION=0.62`, at which the process holds 23.8 GB. Training loss was 0.2167 at epoch 27 and 0.2157 at epoch 28. Three starts are not part of it: beside a gs=6 run it ran out of GPU memory in its first epoch (wandb `eirv77nv`), and a first resume at a fraction of 0.73 held 27.4 GB and was stopped after one epoch (wandb `csvcbfjx`).

Mean win probability over the solvable validation levels, mean of epochs 47 to 50, against the old all-sizes run `checkpoints/resnet-attn-width4` rated the same way (GPU, 2026-12-09):

| | gs=6 (168 levels) | gs=8 (196) | gs=10 (155) | All 519 |
|---|---|---|---|---|
| `all-s0`, canonical, four symmetries | 0.782 | 0.650 | 0.545 | 0.661 |
| Old run, colour channel, eight symmetries for gate-free levels | 0.811 | 0.603 | 0.571 | 0.661 |

gs=6 validation by epoch, `all-s0` then the old run: 0.801 and 0.719 at epoch 10, 0.765 and 0.769 at 20, 0.768 and 0.778 at 30, 0.801 and 0.794 at 40, 0.775 and 0.814 at 50. `all-s0` at epoch 50 wins 0.997 of the solvable gs=6 training levels.

- **Over the three grid sizes the two models are the same, 0.661**, and they differ by size: the canonical one is 0.029 lower at gs=6, 0.047 higher at gs=8 and 0.026 lower at gs=10. One seed each, and from-scratch seeds of the gs=6 runs above differ by 0.013 to 0.031 at one size, so none of the three differences is outside what a seed gives. The runs also differ in two things, the canonical input and the number of symmetries (and so steps).
- **The other grid sizes' data is worth about 0.085 at gs=6**: 0.782 against the 0.697 of the two gs=6-only runs, with about 18 times the states. It is the fourth point of the curve, and the curve is still rising.
- **gs=6 validation moves by 0.03 between checkpoints ten epochs apart** in `all-s0` (0.801, 0.765, 0.768, 0.801, 0.782), and by 0.005 between the last four. The old run rose steadily instead. A single checkpoint's number is good to about 0.03 as a statement about the run.
- **The starting checkpoint for canonical curriculum runs is `checkpoints/bc-canonical/all-s0-resume/epoch050`**, which reads 0.775 at gs=6. A curriculum run is read against that, not against 0.814.

### Check of the loop's three fixes on the GPU (2026-12-09, commit `1aabcca`, wandb `07hzy1f6`, desktop): the distance filter empties a third of the GA runs

One seed, to see the fixed epoch budget, the stratified targets and the minimum return distance run, not to measure a gain. From the canonical starting checkpoint, 8 rounds of 2 epochs, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.4` (the process held 14 GB), nothing else on the GPU. Checkpoints and levels in `checkpoints/step5-check/s0`, log in `logs/step5-check/s0.log`.

```
uv run python -m experiments.curriculum_gs6 \
  --checkpoint checkpoints/bc-canonical/all-s0-resume/epoch050 \
  --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
  --n-ga-runs 64 --ga-pop-size 16 --ga-generations 20 --n-random-levels 1024 \
  --batch-size 2048 --target-log-wp -0.3 --lr 3e-4 \
  --win-prob-threshold 1.1 --n-rounds 8 --max-epochs-per-round 2 --seed 0 \
  --checkpoint-dir checkpoints/step5-check/s0 --wandb-project mummymaze-curriculum
```

- **41 to 47 of the 64 GA runs return a level each round** (47, 47, 43, 47, 45, 47, 41 after the first GA's 64), at a median distance of 9 to 11 from the run's nearest earlier level. The rest hold no level 8 or more from their earlier ones, return nothing and start the next round from random levels.
- **The levels match their targets in states and fall short in moves.** Targets (seed 0, stratified): 9, 20 and 31 moves and 72, 130 and 202 states at the quartiles. Returned levels over the rounds: 7 to 9.5, 12 to 16 and 19 to 21 moves, and 58 to 78, 116 to 130 and 172 to 204 states. In the first GA, the one round where levels pair with runs, the runs aiming at 31 moves or more returned a median of 18, 30% of all runs returned a level shorter than its target by a factor of 1.5, and the correlation of length with target was 0.78. In the pacing sweep that correlation reached 0.98 by round 30, with carry-over and no restarts (*Pacing sweep*); a run that restarts gives up what its lineage had reached, so the two fixes work against each other. Whether they do was not measured apart: the saved levels do not record their run.
- **64% to 81% of a round's levels have a gate**, about twice the real gs=6 levels' share (1,200 of 3,400).
- **The budget holds an epoch at 200,000 states from round 5**, when the pool passes 100,000 (112,304, then 133,212 and 147,372). An epoch there takes 9 to 10 s; a round's GA takes about 40 s, 54% of the run's 519 s.
- Validation went from the baseline 0.775 to 0.786 after one epoch, 0.791 to 0.800 in rounds 1 to 4, and 0.786 to 0.792 in rounds 5 to 7, ending at 0.790. One seed, no control: not a result.

### What an empty GA run does: restart, keep its population, or a novelty term (2026-12-09, commit `28b00dd`, desktop)

Four runs of the check above with the levels' runs now saved, one seed, one at a time (`logs/step5-check/run.sh`, checkpoints in `checkpoints/step5-check/<name>`, wandb project `mummymaze-curriculum`). They differ in the flags named. The novelty term has been on by default since, at 0.3, so `restart-s0` is now `--ga-novelty-weight 0`. Per round after the first GA, over the 7 rounds: how many of the 64 runs return a level; the correlation of a level's solution length with its run's target (of the logs); the share of levels shorter than their target by a factor of 1.5; and, for the runs aiming at 31 moves or more, how many return a level and its median length.

| Run | Flags | Runs returning | Correlation | Share short | Long-target runs returning | Their median moves | Val, last 4 epochs | Time |
|---|---|---|---|---|---|---|---|---|
| `restart-s0` | none (the defaults at `28b00dd`) | 41 to 47 | 0.62 to 0.94 | 0.23 to 0.38 | 12 to 17 | 20 to 24 | 0.790 | 490 s |
| `norestart-s0` | `--no-ga-restart-empty-runs` | 30 to 47 | 0.55 to 0.82 | 0.19 to 0.32 | 9 to 16 | 19 to 30 | 0.801 | 512 s |
| `novelty03-s0` | `--ga-novelty-weight 0.3` | 61 to 64 | 0.91 to 0.97 | 0.28 falling to 0.10 | 19 to 20 | 18 rising to 26 | 0.788 | 578 s |
| `novelty03-norestart-s0` | both | 63 to 64 | 0.91 to 0.96 | 0.28 falling to 0.14 | 19 to 20 | 18 rising to 25 | 0.779 | 583 s |

- **With the novelty term nearly every run returns a level every round, and lengths follow their targets** (0.91 or more from the first round, where the restart gives 0.62). The runs with long targets get longer round by round, 18 to 26 moves over 7 rounds, and are still short of 31.
- **Keeping an empty run's population without the term makes it worse in count**: as few as 30 runs return, since nothing moves a cluster away from its earlier levels.
- **With the term on, restarting or not hardly matters**: a run is empty about once in 64.
- **Validation does not tell the arms apart.** The four end between 0.779 and 0.801, one seed each, from a baseline of 0.775; seeds of one arm differed by about 0.01 in the comparison of 2026-12-07, and the arms with the term train on about 40% more levels a round. The measure here is whether the GA does what it is asked, not a gain.
- The term costs about 18% in time, most of it the larger rounds. 67% to 83% of levels have a gate in every arm.

### The loop against its control (2026-12-09, commit `392f032`, desktop): generated levels add nothing over replaying real ones

Step 6 of the plan of 2026-12-07. Two arms from the canonical starting checkpoint, differing in one flag: the loop at its defaults, and `--level-source real`, the same loop with 64 real training levels drawn each round where the GA would return its levels. Two seeds an arm, one run at a time, `XLA_PYTHON_CLIENT_MEM_FRACTION=0.4` (14 GB), nothing else on the GPU. Driver `logs/step6/run.sh`, checkpoints in `checkpoints/step6/<name>`, wandb project `mummymaze-curriculum`.

```
uv run python -m experiments.curriculum_gs6 \
  --checkpoint checkpoints/bc-canonical/all-s0-resume/epoch050 \
  --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
  --n-ga-runs 64 --ga-pop-size 16 --ga-generations 20 --n-random-levels 1024 \
  --batch-size 2048 --target-log-wp -0.3 --lr 3e-4 \
  --win-prob-threshold 1.1 --n-rounds 8 --max-epochs-per-round 2 --seed <0|1> \
  --checkpoint-dir checkpoints/step6/<name> --wandb-project mummymaze-curriculum [--level-source real]
```

Validation win probability over the 168 solvable gs=6 levels, against the baseline of 0.775 before any training:

| Run | Arm | Seed | wandb | Mean of last 4 epochs | Best epoch | Training states (steps) | Time |
|---|---|---|---|---|---|---|---|
| `loop-s0` | loop | 0 | `y4mbp40p` | 0.788 | 0.797 | 2,482,384 (1,220) | 576 s |
| `real-s0` | real levels | 0 | `7p2vywp8` | 0.800 | 0.818 | 2,486,992 (1,222) | 222 s |
| `loop-s1` | loop | 1 | `dt3s6wq1` | 0.814 | 0.817 | 2,316,624 (1,138) | 527 s |
| `real-s1` | real levels | 1 | `5l4jwel3` | 0.819 | 0.822 | 2,472,320 (1,214) | 220 s |

- **The control is level with the loop or just above it in both seeds**: 0.810 against 0.801 on average, by 0.012 and 0.005. The seeds of an arm are 0.02 to 0.03 apart, so the arms cannot be told apart, and nothing here says the generated levels help.
- **The margin of 2026-12-07 was most likely the augmentation.** There the loop led a real-levels control by 0.018, but that control had no rotations and mirrors and this one has them (*Comparison of the loop's changes*).
- **Both arms end above the baseline**, by 0.013 to 0.044: 16 more epochs on real levels at a constant rate of 3e-4 do that without any generated level. Part of it is the checkpoint: the starting run read 0.801 at epoch 40 and 0.775 at epoch 50.
- The arms are matched in epochs, augmentation and, within 7%, in steps. The control takes 40% of the time, having no GA.
- Limits: two seeds, 16 epochs, one checkpoint. The GA's levels in these runs are still short of their long targets and two to three times as often gated as real levels (*What an empty GA run does*), so this is the loop as it is, not the idea at its best.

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

### Run 3 (2026-12-06, commit `ab8b10c`, wandb `dx9p0oze`): drifted down, stopped by hand

Started from the viewer's Curriculum tab at its defaults of the time, which were run 2's settings; a viewer-started run of that commit did not record its settings, so this rests on Jonah not having changed them. Checkpoints in `checkpoints/curriculum-gs6-20261207-045433` on the desktop. It is the first run on the jitted GA: rounds took about 30 s.

Validation went from 0.83 after the first epoch to 0.75 when it was stopped in round 14, after 24 epochs and 7 minutes, in the measure of the time (see below). Every round met its threshold in one or two epochs.

### The numbers above leave out levels the policy cannot win

Until 2026-12-07 the loop averaged win probability over the levels with a win probability above 0, so every validation number quoted for runs 1 to 3 is too high, by an amount that changes from checkpoint to checkpoint. Their saved checkpoints, rated again counting an unwinnable level as 0 (desktop, 2026-12-07; restated over the 168 solvable validation levels, see *Decisions & dead ends*):

| | Start | First epoch | Last checkpoint | As quoted above |
|---|---|---|---|---|
| Starting checkpoint `epoch050` | 0.810 (4 unwinnable) | | | 0.829 |
| Run 1 | | 0.777 | 0.547 after 229 epochs | 0.78 → 0.55 |
| Run 2 | | 0.820 | 0.794 after 11 epochs (round ends 0.813, 0.796, 0.778, 0.794) | 0.81 → 0.79 |
| Run 3 | | 0.818 | 0.750 after 24 epochs | 0.83 → 0.75 |

The conclusions stand: run 1 fell, run 2 was flat to slightly down, run 3 drifted down. All three ended below the 0.810 they started from. The number of unwinnable levels is 0 to 2 in every later checkpoint, and moves by one with float round-off (a CPU rating of `epoch050` gives 3 and 0.814).

### Comparison of the loop's changes (2026-12-07, commits `e4beec2` to `38c9adf`, desktop)

What each change of 2026-12-07 is worth, from the same checkpoint with everything else equal. Each run is 4 rounds of 4 epochs with the threshold set out of reach, so every run trains exactly 16 epochs:

```
uv run python -m experiments.curriculum_gs6 \
  --checkpoint checkpoints/resnet-attn-width4/epoch050 \
  --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
  --n-ga-runs 64 --ga-pop-size 16 --ga-generations 20 --n-random-levels 1024 \
  --batch-size 2048 --target-log-wp -0.3 --lr 3e-4 \
  --win-prob-threshold 1.1 --n-rounds 4 --max-epochs-per-round 4 --seed <0|1|2> <arm's flags>
```

Validation win probability counting unwinnable levels, mean of the last 4 epochs, against a baseline of 0.810 before any training. No wandb; logs were in a scratch directory and are not kept.

| Arm | Flags added | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| All changes | none | 0.850 | 0.844 | 0.835 | 0.843 |
| Old GA, new training | `--ga-structure-weight 0 --no-ga-carry-over` | 0.829 | 0.829 | 0.837 | 0.832 |
| Real levels only, same steps | (a script, since deleted, not the loop: 16 epochs of the first arm's sizes, drawn from the real training split, without rotations and mirrors) | 0.821 | 0.828 | 0.828 | 0.826 |
| All changes, λ-weighted | `--state-weighting lambda` | 0.831 | 0.817 | 0.824 | 0.823 |
| All changes but replay | `--real-replay-ratio 0` | 0.813 | 0.813 | 0.822 | 0.816 |
| None of the changes | the two GA flags and `--holdout-frac 0 --real-replay-ratio 0 --no-dihedral-augment --weight-decay 0` | 0.810 | 0.794 | 0.786 | 0.796 |

- **With all the changes the loop ends above where it started, in every seed**: +0.034 on average. No earlier run did.
- **The generated levels add something real levels alone do not.** The same number of steps on real training levels only gives +0.016, and every seed of the full loop is above every seed of that control. The margin is 0.018 on three seeds and 16 epochs: enough to say the direction, not the size.
- **Replay is the largest single piece** (0.843 with it, 0.816 without), and the new GA is worth about 0.012 on top of the new training (0.843 against 0.832), with the seeds' ranges just apart.
- **The loop as it was loses ground even at this learning rate** (0.796), and its seeds spread the most.
- **λ weighting hurt** in every seed, by 0.019 on average. About three quarters of GA states sit at the weight floor under it.
- **GA levels are now the size of real ones in states but not in length**: a median of 10 to 16 moves and 100 to 116 states with the new GA, against 6 to 9 moves and 44 to 70 states with the old one on the new generator, 4 and 30 for random levels of the old generator, and 20 and 107 for real levels.
- **The held-out round win probability stays well under the 0.75 threshold** for the whole 16 epochs (0.50 to 0.64 at the end) while the trained levels pass 0.85, so at these settings a round would run to its epoch cap.

Limits: three seeds, 16 epochs, one checkpoint, one machine. Training is not repeatable to the last digit at a fixed seed on this GPU, so a seed's number moves a little run to run. The arms differ in how many states an epoch has (rotations and replay multiply it), so "16 epochs" is not the same number of gradient steps in every arm; the real-levels-only control matches the first arm's steps exactly. The "old GA" arms still use the new random-level generator, which is not switchable.

### Pacing sweep (2026-12-07, commit `433a61e`, desktop): stopped after one seed, flat after about 10 epochs

How many epochs a round gets, at a fixed 32 epochs: 1, 2 or 4 epochs a round, so 32, 16 or 8 rounds. Planned at three seeds an arm, one run at a time; stopped by hand after seed 0, in the first run of seed 1, to change the loop first (`TODO.md`, *Fix the epoch's size*). Driver script and logs in `logs/pacing-sweep/`, checkpoints in `checkpoints/pacing-sweep/<name>/`, wandb project `mummymaze-curriculum`.

```
uv run python -m experiments.curriculum_gs6 \
  --checkpoint checkpoints/resnet-attn-width4/epoch050 \
  --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
  --n-ga-runs 64 --ga-pop-size 16 --ga-generations 20 --n-random-levels 1024 \
  --batch-size 2048 --target-log-wp -0.3 --lr 3e-4 \
  --win-prob-threshold 1.1 --n-rounds <32|16|8> --max-epochs-per-round <1|2|4> --seed <seed> \
  --checkpoint-dir checkpoints/pacing-sweep/<name> --wandb-project mummymaze-curriculum
```

Validation win probability counting unwinnable levels, against the 0.810 baseline:

| Run | Epochs a round | Seed | wandb | Mean of last 4 epochs | Best epoch | Wall time |
|---|---|---|---|---|---|---|
| `pace-e1-s0` | 1 | 0 | `bshx72s7` | 0.845 | 0.857 | 32 min |
| `pace-e2-s0` | 2 | 0 | `wagwepj0` | 0.834 | 0.853 | 19 min |
| `pace-e4-s0` | 4 | 0 | `rmnmsi67` | 0.846 | 0.852 | 12 min |
| `pace-e1-s1` | 1 | 1 | `aekx4i18` | interrupted at epoch 23 of 32: 0.814, after 0.82 to 0.83 from epoch 2 on | 0.833 | |

- **One seed an arm, so only a large effect of pacing could show, and none does**: the three arms end within 0.013 of each other, and seeds differ by about 0.01.
- **Nothing is gained after about 10 epochs.** Every run reaches its level by epoch 6 to 12 and stays there to epoch 32; the 16-epoch comparison's 0.843 is where the 32-epoch runs end. The one seed-1 run sat lower, 0.82 to 0.83, and was drifting down when stopped. One seed and a part of another: the first evidence on length, not a settled plateau.
- **The GA's levels do not get longer over 32 rounds, because nothing asks them to**: a median of 10 to 12 moves and about 100 states in every round of every run. The GA meets what it is given. In `pace-e1-s0`, pairing each round's levels with their runs' targets (rebuilt from the seed) and rating them under that round's checkpoint: median win probability 0.50 to 0.51 in rounds 0, 5, 15 and 30; solution length correlated with the target's at 0.88 in round 0 and 0.98 in round 30, when no level is shorter than its target by a factor of 1.5 (27% were in round 0); states within a few percent. The targets are drawn once for the run, and seed 0's 64 have a median length of 11 where the real training levels' is 20 (their lengths are two-humped: quartiles 8 and 31). Seeds 1 and 2 draw medians of 18 and 21.5.
- **The arms are not equal in steps.** One epoch a round ends with 622,000 generated training states and a 38 s epoch; four epochs a round ends with far fewer levels and a 17 s epoch.
- **The model fits the real training levels and not the validation ones.** Rated on the solvable levels of both splits (2026-12-07): `epoch050` wins 0.991 of training and 0.810 of validation; `pace-e1-s0` and `pace-e4-s0` at epoch 82 win 0.998 of training and 0.845 and 0.842 of validation. The gap is in generalizing, not in fitting.
- **The gain is not the policy getting sharper.** Validation loss rises through every run (0.35 to 0.62 in `pace-e4-s0`) while validation accuracy stays at 0.955, which could mean win probability rises only because the logits grow. Rated with the logits divided by a temperature of 1, 0.5 and 0.25: `epoch050` 0.810, 0.790, 0.744; `pace-e4-s0` at epoch 82 0.842, 0.836, 0.833; `pace-e1-s0` 0.846, 0.846, 0.823. The curriculum's checkpoints lead by more as play gets greedier.
- A run alone on the 5090 held 28 GB. Nothing else used the GPU but the desktop (about 2.4 GB).

## Decisions & dead ends

- 2026-03-27: Train on GA levels only and hold every real level out, so that validation on real levels measures generalization and not memorization.
- 2026-03-28: Constant learning rate. A cosine schedule assumes a fixed number of steps, and the dataset grows every round.
- 2026-03-28: The threshold moved from the real validation set to the current round's GA levels. In run 1 the real-level threshold of 0.90 was never met, so every round ran to its epoch cap while validation fell.
- 2026-03-28: One GA with a large population was replaced by many small independent GAs, keeping the best of each. A converged population yields near-clones that all exploit the same weakness.
- 2026-12-06: The GA's policy forward is jitted with padded, fixed shapes. Unjitted, JAX recompiled the network for each generation's odd-sized last chunk: 24 to 28 s a generation at run 2's settings, against 0.75 s now (20 generations in 16 s, one seed of timing on the desktop). Policy win probabilities moved by up to 0.003 on 11 of 1,024 random levels against the old path, mean 0.00004. That is float32 round-off, not a change in what is computed: the old batched path and the per-level path differ from each other by as much on the same levels, whose logits span -70 to 140. A run's GA therefore selects slightly different levels than it would have before, and a win probability is good to about two decimal places.
- 2026-12-07: The validation and round means count a level the policy cannot win as 0. Leaving such levels out inflated every number and, since their count changes, bent the trends (found by Gemini's review, `scratch_curriculum_review.md`).
- 2026-12-07: Each GA run aims at one real level's solution length and state count and carries its population between rounds; random levels take the real levels' make-up. On policy win probability alone, from fresh random levels each round, a GA returned levels of 4 moves and 30 states: the loop was not a curriculum.
- 2026-12-07: The random generator draws a level's entities once and retries only its layout. Redrawing everything until solvable made a second mummy 0.11 rarer than asked, because levels with fewer enemies are solvable more often.
- 2026-12-07: The threshold is read on held-out levels of the round. On the levels just trained on it was met in one or two epochs by memorizing them.
- 2026-12-07: Real training levels are replayed. The claim "learned from generated levels alone" was already lost to the BC-pretrained start, and without replay the loop gave up most of its gain (the comparison above).
- 2026-12-07: λ-weighted BC was tried and left off: it lowered validation by 0.019 over three seeds. The adjoint solve also breaks down where the policy loops (sums near -1e27 on 2 of 272 levels under the starting checkpoint); such levels fall back to uniform weights.
- 2026-12-07: The defaults of `curriculum_loop()` and the script became the recommended settings the viewer's tab already had. Until then a script run with no flags aimed at a 10% win probability, the target run 1 fell behind on, with 32 GA runs of 64 for 50 generations; every recorded run had passed its sizes by flag. Whether 50% is the right target is still open (`TODO.md`).
- 2026-12-07: The validation set is the 168 levels of the validation split that have a solution. Counting an unwinnable level as 0 had also counted the 8 that no policy can win, so the metric topped out at 0.955 and the baseline read 0.773. Every validation number recorded on 2026-12-07 before this was over all 176 and is restated here by 176/168 from its three decimals, so a last digit may be off by one; the wandb runs of the pacing sweep and the logs hold the numbers as they were. The level bank still holds the unsolvable levels, with no states: taking them out would redraw the split the starting checkpoint was trained on.
- 2026-12-07: A fixed floor on solution length and state count, and the MAP-Elites archive, were considered for the GA and not built: aiming each run at one real level's size gives the real spread of sizes directly.
- 2026-12-08: The log-space win-probability solve no longer misreports two kinds of level. A policy that gives a legal action exactly 0 leaves states that cannot win under it, which were read as underflow; and the rescaling for real underflow multiplied by 1e200 until it overflowed. Either way a level came back as 0, or as 1 when the policy loses it. On the 168 validation levels `epoch050` moves from 0.810 to 0.814, all of it one level (0 to 0.71); it gives 2,527 legal actions a float32 probability of exactly 0. Every win probability recorded before this, the GA's fitness included, is under the old solve and is not re-rated.
- 2026-12-08: The policy handed to the Rust solves is the softmax over each state's legal actions, taken in Python from `build_graph`'s edges (`legal_actions.py`), in the GA's evaluation, the BC validation pass and the λ weights alike. Rust still renormalizes and still plays a state uniformly if it is given no mass there, which no caller now does. Under `epoch050` it changes nothing: of 22,217 states on the 168 validation levels one had its legal actions below Rust's 1e-30 cutoff, and that state cannot reach a win.
- 2026-12-08: A round's random levels and its GA are seeded by a hash of the run's seed and the round (`seeds.py`), and a GA's runs by a hash of the GA's seed and the run. They were `seed + round + 1000` and `seed + round + 1`, and `generate_random_solvable` seeds level i with `seed + i`, so consecutive rounds, and the same round of adjacent seeds, shared 1,023 of 1,024 random levels and the GA's runs shared their mutation streams one run over. The Rust generator still adds i: hashed seeds are far enough apart for that. A run at a given seed is not the run that seed gave before, and the three seeds of the recorded comparisons were less independent than three.
- 2026-12-08: New models are canonical by default, and the flag is saved in the checkpoint's hparams, not in a field of its own. The hparams are already what `make_model` is called with on load, what a run's config and wandb record, and what the hparams override on the command line is compared against, so one more key needs no second path. `save_checkpoint` writes it from the model's type, so a caller cannot drop it. The flag is the only guard: equinox reads leaves by position, and a wrapped network and a bare 9-channel one load into each other without error.
- 2026-12-08: Every level is trained on in four symmetries (itself, the 180° rotation and the two mirrors: `apply_dihedral` 0, 2, 4, 5), where gate-free levels had eight. The rule for a legacy 10-channel model, eight for a gate-free level, was dropped and not kept behind the flag: no recorded plan trains a legacy model again, rating one does not augment, and training one on four symmetries is still correct, only less than it could use. The comparisons recorded above trained `epoch050` on eight and cannot be rerun as they were.
- 2026-12-08: The GA and the random generator make `flip=False` levels only, by the defaults (`flip_prob` and `w_flip` 0; both can still be passed) and by transposing a GA's `flip=True` seeds. The seeds needed it because the adversarial loop and the viewer's Level Gen seed from real levels, and crossover between a `flip=True` parent and one with a gate made the level that cannot be canonicalized. The real levels' wall densities, measured with the `flip=True` ones transposed, are 0.229 horizontal / 0.255 vertical at gs=6, 0.239 / 0.247 at gs=8 and 0.210 / 0.211 at gs=10 (0.235 / 0.249, 0.242 / 0.244, 0.211 / 0.210 in their own frames). The generator has one `wall_density`, their mean, which a transpose does not change, so it draws walls as before; splitting it in two was not done.
- 2026-12-08: BC's `train_fraction` is a share of a grid size's training levels, not of its states, drawn as the head of one permutation per (`subset_seed`, grid size), so fractions are nested and one grid size's draw does not depend on which others are trained. The levels counted include the few with no solution, which have no states. A dropped level leaves `bank.train_indices`, so its dihedral variants are not trained on; it stays in the bank, since removing it would renumber the levels.
- 2026-12-08: An epoch draws a fixed budget of 100,000 GA training states from the pool, with replay sized to the draw (`epoch_ga_states`). Every epoch had trained on the whole pool, so epochs grew every round (to 622,000 GA states and a 38 s epoch by round 32 of `pace-e1-s0`) and replay fell below half once the pool passed the 147,908 real training states. 100,000 is a choice open to revision: it is the smallest round number above the pool of the 16-epoch comparison's last round (87,808 GA states in `pace-e4-s0`, which has its settings, for an epoch of 175,616 states with replay), so that comparison's sizes are unchanged, and it is under the real states, so replay stays at half. Prioritising within the budget is a separate step (`TODO.md`).
- 2026-12-08: The GA runs' size targets are drawn one from each of N equal-count strata of the real training levels' solution lengths (`ga_stratified_targets`). Independent draws let the seed decide the run's make-up: the real lengths are two-humped (quartiles 8 and 31, median 20) and the 64 targets of seeds 0, 1 and 2 had medians of 11, 18 and 21.5. Stratified, seeds 0 to 4 have medians of 19.5 to 21 and quartiles within a move of the real ones. Ties in length are cut by state count, so a stratum is a stretch of sizes and not a set of equal lengths split at random. Whether a run's target should be redrawn or rise over rounds is a separate question (`TODO.md`).
- 2026-12-08: A GA run returns only a level at least 8 from every level it returned before, counting wall segments and entity positions that differ (`ga_min_return_distance`), and a run with none returns nothing and restarts from random levels the next round. Carrying populations over, each round returned a small edit of the run's last level: in `pace-e1-s0`, by this distance, a returned level was a median of 4 from its run's nearest earlier one (90th percentile 7, 2% at 10 or more), against a median of 38 between two runs' levels of one round (10th percentile 33). 8 is a choice open to revision: the smallest value that rules out 90% of those edits, and a fifth of the distance between runs. Restarting was chosen over returning nothing and carrying on, because the GA's fitness does not see the distance, so a carried cluster would most likely fail again the next round. Not measured on the GPU: how many runs return a level each round under it, and whether restarted runs still meet their size targets.
- 2026-12-08: The learning curve's arms are matched on gradient steps, not epochs (100, 200 and 400 epochs for all, a half and a quarter of the levels). At equal epochs the small arms would take fewer steps, and an arm short of training reads as "more data helps" whatever the truth.
- 2026-12-08: Step 4 of the plan, decided with Jonah from the gs=6 learning curve: validation still rises with data (+0.11 for the last doubling), so the curriculum goes on and architecture waits.
- 2026-12-08: The minimum return distance stays a filter on what a GA run returns, outside its fitness, until a GPU run shows how many of the 64 runs return a level a round. If many come back empty, the alternative is a novelty term in the fitness. The distance compares two levels in one orientation, so a mirrored copy of an earlier level counts as far; no such copy has been observed.
- 2026-12-08: Levels the policy leaves a loop on only by float32 rounding stay in the validation mean as the solver reads them (`TODO.md`). They are the same levels in every arm of a comparison, so they mostly cancel in a difference; worth settling if a result is smaller than about 0.015.
- 2026-12-09: The novelty term is a penalty in the GA's fitness that falls linearly from its weight, for a copy of a run's earlier level, to 0 at `ga_min_return_distance`, and the distance filter on what a run returns stays beside it. Tying the penalty's reach to the filter's minimum makes a level the filter would accept cost nothing, so the term only moves a population off levels it could not return. It is passed to `run_multi_ga` as a per-run callable (`per_run_fitness_penalty`), so the GA knows nothing of returned levels. Off by default, with `ga_restart_empty_runs`, until a GPU comparison of the two against the restart.
- 2026-12-09: The novelty term is on by default at a weight of 0.3, and an empty run still restarts; decided with Jonah from the four-arm check (*What an empty GA run does*). With it 61 to 64 of 64 runs return a level a round, against 41 to 47 with the restart alone, and a level's length follows its run's target at a correlation of 0.91 or more from the first round, against 0.62. 0.3 is the only weight tried. Validation did not tell the arms apart, one seed each, and the term costs about 18% in time.
- 2026-12-09: The control for generated levels is an arm of the loop, `level_source="real"`, that draws real training levels where the GA's would be taken and treats them as GA levels from there, not a separate script. The control of the comparison of 2026-12-07 was a script that trained on the real training split at the loop's sizes without rotations and mirrors, while the loop trained GA levels with them, so the loop's 0.018 margin over it could have been the augmentation. Inside the loop the two arms share the augmentation, the held-out split, the epoch budget, replay and the schedule, and differ only in where the levels come from. The real levels are drawn without replacement so that the arm, like the GA, adds levels not trained on in the run; they are training levels, so a drawn one is also in the replay sample.
- 2026-12-09: Step 6 came out level: the loop does not beat its control of real levels with the same augmentation and steps (0.801 against 0.810, two seeds). Step 7 was conditional on a win and is not taken up as planned; what follows is open with Jonah.
