# TODO

Outstanding work. When an item ships, delete it; `git log` records what shipped.

## Research track

- **Re-launch curriculum run 2 and let it run well past four rounds.** It was stopped in round 3 with validation win probability on the real levels flat at 0.78 to 0.81, which is too short to tell whether the curriculum works. The command and the numbers so far are in `CURRICULUM_TRAINING.md`, *Runs*.
- **Verify the BC baseline.** `CURRICULUM_TRAINING.md` says BC plateaus at about 65% mean validation win probability, with no recipe, seed or run behind it. The checkpoint the curriculum starts from, `checkpoints/resnet-attn-width4/epoch050` on the desktop, records only lr 0.002 and batch size 1024. Both curriculum runs measured 0.78 to 0.82 on the gs=6 validation levels after their first epoch, so the 65% is either across all grid sizes or wrong. Rate the checkpoint itself per grid size and record the result.
- **Settle the evidence rules** (Jonah's calls): how many training seeds a claimed gain needs, both runs so far being one seed, and whether the real validation levels count as held out for every purpose. The curriculum's GA seeds are random solvable levels (`generate_random_solvable`), not mutations of real ones, but the starting checkpoint was trained by BC on the real training split. So does how a run is launched so that it outlives its session and where its stdout goes. The answers go in `docs/roles/research.md`.
- **Decide the GA target win probability.** Run 1 targeted 10% and the model fell behind; run 2 targets 50%. The runs differ in too much else to compare.
- **Cap or prune the accumulated GA levels.** They accumulate forever, so each round's epoch gets longer. Dropping levels the model has mastered is the obvious candidate.

## Code

- **Redundant graph rebuilds in policy evaluation.** `compute_policy_win_probs()` and `compute_policy_win_probs_batched()` in `src/train/ga.py` call `build_graph()` per level to get state tuples, then `policy_win_prob_batch()` rebuilds each graph inside Rust. A `policy_win_prob_from_graph()` variant, or returning graphs from `ga_evaluate_batch()`, would avoid the double build. It is a small cost: at GA level sizes (40 to 60 states a level) all graph work is under 0.1 s of a 0.75 s generation.
- **Three more model forwards run unjitted**: the validation pass in `compute_markov_win_probs` (`src/train/eval.py`), `markov_jax.py`'s forward over all skeleton states, and two in `experiments/bc_vs_direct.py`. Their shapes repeat every epoch, so they compile once and don't have the GA's per-call recompile, but an eager chunk of the `resnet-attn` forward measured about 0.28 s against well under 0.1 s jitted. `_policy_logits_fn` in `src/train/ga.py` is the pattern.
- **`reporter` and `log_fn` are two sinks for the same metrics.** `MetricsReporter` has `report_batch`, `report_epoch_end` and so on, and the `log_fn` callback runs beside it with similar data. Wandb could be a reporter implementation, leaving one sink. Open fork, not settled.
- **`mazes/B-100.dat` is empty.** It was committed as a zero-byte file, so 100 pyramids (10,000 sublevels) load, not 101. Restore it from the game's data if it exists there, or delete the file.
- **Agents can loop on Wait forever.** `build_graph()` skips self-loops, but both engines allow a Wait that changes nothing. Any agent playback needs a consecutive-wait limit or a mask on self-loop actions.
- **Agent expected steps.** The Markov solver with `(I-Q)t = 1` under the agent's action probabilities gives how many moves the agent typically needs, a more intuitive number than win probability.
- **The viewer cannot switch architecture or pick a run.** The WebSocket server fixes the architecture at startup and offers `list_checkpoints` and `reload_checkpoint` only. Wanted: `list_models` and `select_model` messages, per-run checkpoint directories with metadata, and a `list_runs` message, with the selected model shared by training, GA evaluation and the play tab's policy overlay.
