# Mummy Maze RL — Goal & Research Directions

Concrete outstanding work is in `TODO.md`. This file holds the goal and the directions that are not yet work.

## Project goal

In order of importance (Jonah, 2026-12-07):

1. **A training process and model architecture that produce models which experience level difficulty the way humans do.** A level such a model finds hard should be one a person finds hard, for the same kind of reason.
2. **Levels that are hard for humans without gimmicks**, such as an absurdly long loop through the map. The route is the model above: a GA searches for levels it has a low probability of winning.

The current attempt at the model is in `CURRICULUM_TRAINING.md`. Nothing in it yet measures human difficulty; that objection and two ways to answer it (a search agent with a limited budget, a small human benchmark) are in `scratch_curriculum_review.md`, set aside while the existing design is improved.

The game also serves as a testbed for RL architectures aimed at long-horizon planning and partial observability, since every level has exact ground truth to evaluate against.

## Why Mummy Maze?

- Fully deterministic (enemies follow fixed movement rules), which isolates the planning problem
- Difficulty scales smoothly, from trivial levels to optimal solutions of 66+ moves
- Partial observability in "dark pyramid" levels (only the player cell and its 8 neighbors are visible)
- The state space is small enough to train quickly, but the planning problem is hard
- Optimal solutions and exact Markov analysis are available for every level
- Rich per-level analytics: win probability under random play, dead-end ratio, path safety and more

## Directions

### Empirical difficulty metric
- Use trained-agent pass rates as the measure of level difficulty, with random-policy win probability (already computed by the Markov solver) as the zero-intelligence baseline
- Regress agent pass rates against the existing graph features to find which matter
- Several training snapshots give a learning curve per level; the point where the agent starts solving a level reliably may be the best single difficulty signal
- Compare architectures: if a CNN finds a level hard and a transformer doesn't, that isolates planning depth as the factor

### RL beyond imitation
- PPO on the fully observable levels, logging per-level success rate at regular checkpoints. All training so far is behavioral cloning of BFS-optimal actions.
- Open: sparse reward (win or lose) against dense (distance to exit, progress)

### Architectures
- **Pure transformer**: ViT-style over per-cell tokens, `position_embed(row, col) + entity_embed(type) + wall_embed(bitmask)`, with a mask for unobserved cells and a memory component for partial observability
- **Deep residual networks**: "1000 Layer Networks for Self-Supervised RL" (depth as implicit planning)
- **Continuous Thought Machines**: Sakana AI's CTM (adaptive computation, thinking longer on harder states)

### Partial observability
- Dark pyramid levels need a stateful architecture: an RNN, a memory, or a window of past observations
- Fully observable levels should work with a stateless policy

### State graph analysis
- Deception: states where apparent progress is high but win probability is low
- Critical decisions: the win-probability gap between the best and second-best action at a state
- Winning corridor width: how narrow the set of winnable states is at each BFS depth
- Trap depth: how far into a losing basin a player can go before getting stuck

## Open questions

- How to give the agent the enemy movement rules: implicitly through experience, or explicitly?
- Which evaluation metric: share of levels solved, gap to the optimal move count, or generalization to unseen levels?
