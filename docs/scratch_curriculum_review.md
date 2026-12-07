# Curriculum approach review (2026-12-07) — scratch notes

What is left of a review of the curriculum loop by two independent reads on 2026-12-07 (this repo's Claude session, with measurements on the desktop, and Gemini 4 Neon through `agy`). The fixes it led to are in the loop, and what they were and what each is worth are in `CURRICULUM_TRAINING.md` (*Design*, *Comparison of the loop's changes*, *Decisions & dead ends*). This file keeps only what was set aside or not acted on; open work is cited from `TODO.md`, and the file is deleted once resolved.

## The larger objection (Gemini; reasoning, no data), set aside by Jonah on 2026-12-07

Nothing in the loop measures human difficulty. Validation win probability is accuracy at solving levels, and a policy near 100% says nothing about which levels people find hard: minimizing the win probability of any fixed reactive network with a GA is adversarial-example search, and what it finds are that network's blind spots. Jonah's call was to improve the existing design before changing any goal (`IDEAS.md`, *Project goal*). Two alternatives it proposed, for when that is reopened:

- **A resource-bounded search agent as the difficulty proxy.** Depth-limited or node-budgeted search with a simple heuristic (toward the exit, avoid immediate death), in Rust. Difficulty is the depth or node budget a level needs, or the gap between a shallow and a deep search's success. It answers the scorpion-carting problem directly: staying locally safe along a corridor is trivial at depth 2, while moving away from the exit to trap a mummy is not.
- **A small human benchmark.** Solve times, undo counts or pairwise judgments on 40 to 150 gs=6 levels, to rank-correlate any candidate difficulty measure against, and optionally to fit a predictor from the state-graph features in `metrics.rs`.

## Suggested and not built

- **An ensemble for the final level-generating GA** (Gemini): search for hard levels against several models of different seeds or architectures, holding one out to measure how much a level's difficulty is one model's quirk. It concerns the step after the curriculum, which does not exist yet.
- **Training on win probability directly** (Gemini), with the surrogate gradient in `markov_jax.py`, in place of BC. The nearest thing tried, λ-weighted BC, lowered validation (`CURRICULUM_TRAINING.md`, *Comparison*).
- **A lower learning rate to stop logits reaching -70 to 140** (Gemini). The comparison ran at 3e-4 with AdamW; whether the logits still spread that far was not measured.

## Seen and not explained

- Validation win probability is close to a count of levels solved: of 176 levels the starting checkpoint has 119 above 0.99 and 33 below 0.01. A mean over 176 near-binary levels moves in steps of about 0.006, which is the size of the differences between seeds.
