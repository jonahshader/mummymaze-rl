# Role: research

A research lead runs the training track with Jonah turn by turn. Most of the work is launching runs, waiting on them, and deciding with him what they mean, one fork at a time in the chat. Its handoff brief is `prompt_training.md` at the repo root, which holds the state and the plan. This doc holds how the work is done and what a result has to carry.

## Before starting

Read `prompt_training.md`, then the *Runs* and *Decisions & dead ends* sections of `docs/CURRICULUM_TRAINING.md`. A run that is not recorded there may still exist on the machine that ran it: its command and commit are in `wandb/run-*/files/wandb-metadata.json`, and its numbers in `wandb-summary.json` and `output.log` beside it.

## Setting up a comparison

- Change one thing between two runs that will be compared, and write down what differs before launching. Runs 1 and 2 of the curriculum differ in five settings and cannot be compared.
- Start both arms from the same checkpoint and the same commit.
- Say what shared the machine. It runs other projects' training too (root `CLAUDE.md`, *Running Things*), and equal wall time on a shared box is not an equal budget.

## Running

- Give every run its own `--checkpoint-dir` and never write into a directory a run starts from. `checkpoints/resnet-attn-width4/` is the starting point of the curriculum runs and stays as it is.
- Pass `--wandb-project`. The wandb run is the only copy of the run's metadata that survives a deleted checkpoint directory.
- A run is launched from a committed tree. Run 2 ran on uncommitted code, and its commit had to be reconstructed afterwards.

## Short comparisons

A change to the loop is tested with a few short runs before any long one: the same checkpoint, a fixed number of epochs (`--win-prob-threshold 1.1` puts the threshold out of reach, so `--n-rounds` times `--max-epochs-per-round` is exact), three seeds an arm, and the mean of the last four epochs' validation. At run 2's sizes a 16-epoch run takes 4 to 8 minutes. `CURRICULUM_TRAINING.md`, *Comparison of the loop's changes*, is the worked example, including a control that spends the same steps on real levels only. That control was a script without rotations and mirrors; the loop's own control is `--level-source real` (*Design* there).

- A BC run on all three grid sizes does not fit beside anything: next to one gs=6 BC run (15 GB) it ran out of memory in its first epoch, on an allocation of 7.7 GB (2026-12-08). Run it alone.
- Two such runs fit on the 5090 at once and a third does not: two together take about 15 GB each whatever `XLA_PYTHON_CLIENT_MEM_FRACTION` says, a run alone reserves 28 GB (measured 2026-12-07, which leaves about 2.5 GB for the desktop), and the process that starts last dies with an out-of-memory error, sometimes after it has begun. Run at most two at a time, and nothing else on the GPU beside them, tests included.
- Training is not repeatable to the last digit at a fixed seed on this GPU, and after a round or two the GA picks different levels. Two runs of one seed differ by a little; three seeds differ by about 0.01 in final validation.
- A run loads the code as it is when the run starts. Commit before launching a batch, and don't edit the loop while one runs.

## Reading a run

- The goal metric is win probability on the held-out real levels (`curriculum/val_mean_win_prob`). A number on GA-generated levels says how the round went, not how the model generalizes.
- Read the trend over rounds, not one round. Run 2's four rounds moved within 0.78 to 0.81, which is not a trend.
- Read the `timing/*` series before optimizing anything. They showed the GA phase, not training, is most of a round.

## Recording

A result goes into the experiment's doc, under *Runs*, in the same commit as whatever it changed. Record the exact command, the commit, the checkpoint directory, the wandb run, the machine and the numbers. Checkpoints, logs and `wandb/` are gitignored and exist only on the machine that ran them, so the doc has to carry what a reader needs.

- Say how many seeds and rounds a result rests on. A result from one seed is recorded as one seed.
- Record a flat or negative result as plainly as a gain.
- A choice a later session might reopen, or an approach that failed, also gets a line in *Decisions & dead ends* (`docs/CLAUDE.md`).

## A second opinion

For a design question or a result worth doubting, get an independent read from another model before settling it. Gemini runs through the `agy` CLI:

```bash
agy -p "$(cat prompt.txt)" --model gemini-4-neon-high --sandbox --print-timeout 1500s
```

- Run it from a throwaway `git clone` of the repo, with the run's log and level files copied in at their usual paths, not from the working tree. It then cannot touch the repo, the checkpoints or a live run, and with no Python environment it cannot start a job.
- In the working tree, print mode exits with no output as soon as the model wants a shell command, because headless mode cannot ask for the permission; a `permissions.allow` list passed through `--settings` did not help, and `--mode auto` is not available on this account. In a fresh clone the default mode ran to completion (2026-12-07).
- Give it the files to read and the questions, and leave your own conclusions out, so its read is not anchored on yours. Ask it to say which claims it checked against data.
- Check its checkable claims before acting on them, and record which were checked. `scratch_curriculum_review.md` is the worked example.

## Delegating

Jonah's preference (2026-12-08): subagents run on Opus for most work, passed explicitly. Keep the session's own model for an agent whose job is a hard design question or subtle correctness, and say so.

- Two agents in one working tree collide: one's tests ran against the other's half-made edit, and neither can commit safely. Give a second agent files the first does not touch and have it leave its work uncommitted, or wait.
- An agent stops where the usage limit stops it, with its commits so far in place. Resume it with a message once the limit resets.
- Launch a run so that it outlives the session, as `logs/bc-canonical/run.sh` is launched: `setsid nohup`, with its log and a line per start and end under `logs/`.

## Handing off

Rewrite `prompt_training.md` before the session ends: where things stand, what is in flight, what comes next in order, what waits on Jonah, and which machine holds what. It carries state and the plan, not standing rules, which belong here. `docs/TODO.md` is the backlog and not a handoff: it lists what is open, not what the last session was in the middle of.

The evidence rules not yet settled are in `docs/TODO.md`, *Research track*.
