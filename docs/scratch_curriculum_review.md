# Curriculum approach review (2026-12-07) — scratch notes

A review of the curriculum loop as built, from two independent reads on 2026-12-07: Claude (the session's own, with measurements on the desktop) and Gemini 4 Neon (High) through `agy`, given the docs, the loop and GA code, and the log and levels of the viewer-started run `dx9p0oze` without Claude's conclusions. Each point says who raised it and whether it was checked. Durable findings move to `CURRICULUM_TRAINING.md` and `IDEAS.md` as they are acted on, open work is cited from `TODO.md`, and this file is deleted once resolved.

## Where both reads agree

- **The loop is not a curriculum: its levels do not get harder.** Every round's GA starts from fresh random levels with nothing carried over, the fitness asks only for a 50% policy win probability, and 20 generations of 16 cannot go far. The best level in generation 0, before any evolution, is already within 0.01 to 0.1 of the target every round (checked, run log).
- **GA levels are far smaller than real ones.** Real gs=6 levels: median solution 20 moves, median 107 states. Random seeds: median 4 moves, 30 states (both measured, Claude). GA levels add 30 to 40 trainable states each against about 93 for a real level (run log; Gemini measured 31.4 over 960 levels).
- **Validation does not improve.** Run `dx9p0oze` went from 0.83 to about 0.75 over 14 rounds, as run 2 stayed flat.
- **"Learned from GA levels only" is not a claim this setup can make**, because the starting checkpoint was trained by BC on the real training split. Replaying the real training levels would cost that claim nothing and would stop the drift.
- **A complexity floor is the first change to the GA**: a minimum `bfs_moves` and `n_states` in the fitness, or the existing `MapElitesArchive` over those two.

## Found by Gemini, confirmed here

- **The goal metric drops levels the policy cannot win at all.** `curriculum_loop.py` averages win probability over levels whose `log10` is finite, so a level with a win probability of exactly 0 is left out of `round_mean` and `val_mean` instead of counting as 0. Measured on the 176 validation levels (CPU, 2026-12-07): the starting checkpoint has 11 such levels and reads 0.829 as reported, 0.777 counting them; the run's `epoch074` has 8 and reads 0.750 against 0.716. The number dropped changes from checkpoint to checkpoint, so it distorts trends as well as levels. Every validation number recorded so far is the inflated one.
- **`train_epochs` rebuilds its jitted functions on every call**, and the curriculum loop calls it once per epoch (`train_bc.py`, `make_train_step` and the `jax.jit` lambdas at the top of the function). Gemini puts the cost at about 6 s an epoch; the cost is not measured here.
- **The random-level generator's priors are not the real levels'** (`random_level.rs`: wall density 0.3, second mummy 0.3, first trap 0.15, gate 0.15, red 0.5). Gemini's count of the real gs=6 rates (walls 0.255, second mummy 0.47, traps 0.71, gate 0.35, red 0.32) and of the GA levels' entity mix is not rechecked here.
- **No dihedral augmentation**: `setup_training` defaults `dihedral_augment` to false and the loop does not set it.
- **The first epoch of a round can drop a fifth of its data**: with 2,601 states and a batch of 2,048 there is one step, and 553 states are not used.

## Found by Gemini, not checked

- 6 of 960 GA levels start the player on the exit, because `occupied_cells` in `mutation.rs` omits the exit cell.
- Mutation cannot add or remove a gate or toggle red and white.
- Logits reaching -70 to 140 come from a constant Adam learning rate of 1e-3 with no weight decay on a few thousand states; AdamW at 1e-4 to 3e-4 is the suggestion.

## The larger objection (Gemini; reasoning, no data)

Nothing in the loop measures human difficulty. Validation win probability is accuracy at solving levels, and a policy near 100% says nothing about which levels people find hard: minimizing the win probability of any fixed reactive network with a GA is adversarial-example search, and what it finds are that network's blind spots. Two alternatives it proposes:

- **A resource-bounded search agent as the difficulty proxy.** Depth-limited or node-budgeted search with a simple heuristic (toward the exit, avoid immediate death), in Rust. Difficulty is the depth or node budget a level needs, or the gap between a shallow and a deep search's success. It answers the scorpion-carting problem directly: staying locally safe along a corridor is trivial at depth 2, while moving away from the exit to trap a mummy is not.
- **A small human benchmark.** Solve times, undo counts or pairwise judgments on 40 to 150 gs=6 levels, to rank-correlate any candidate difficulty measure against, and optionally to fit a predictor from the state-graph features in `metrics.rs`.

## Also seen here, not explained

- The first validation value a run logs, after its first epoch, equals the untouched starting checkpoint's value to four decimals (0.8286 in both). Either the first epoch's single step barely moves the model or it is not applied.
- Validation win probability is close to a count of levels solved: of 176 levels the starting checkpoint has 119 above 0.99 and 33 below 0.01.
