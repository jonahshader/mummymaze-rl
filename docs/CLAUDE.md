# docs/

Every file here has a job. Keep each one current as you change the code it describes, in the same commit. Docs state what is true and load-bearing now; `git log` is the chronology. A planning doc for finished work is deleted, with anything still open moved to `TODO.md`.

## Scratch notes, and decisions & dead ends

A design still being worked out across sessions goes in a `docs/scratch_<topic>.md` file: tracked so it survives a machine move, but not indexed here and not authoritative. As the design lands, its durable parts move into the indexed doc or the code, and the scratch file is deleted.

A doc that accumulates decisions ends with an append-only *Decisions & dead ends* section of dated one-liners. The body states each rule in the present tense and the section holds only why. An entry belongs there if it is a choice a future session might reopen, with the reason, or an approach that was tried and rejected, with how it failed.

## Recording a result

A training result goes into the doc that owns the experiment (`CURRICULUM_TRAINING.md`, *Runs*) in the same commit as whatever it changed. Record the exact command, the commit, the checkpoint directory, the wandb run, the machine and the numbers. Checkpoints, logs and `wandb/` are gitignored and exist only on the machine that ran them, so the doc has to carry what a reader needs. The command and commit of a past run can be recovered from `wandb/run-*/files/wandb-metadata.json`.

- Change one thing between two runs that will be compared, and write down what differs before launching.
- Say how many seeds and rounds a result rests on. A result from one seed is recorded as one seed.
- Record a flat or negative result as plainly as a gain.
- The goal metric is win probability on the held-out real levels. A number on GA-generated levels says how the round went, not how the model generalizes.

The rules still to be settled are in `TODO.md`, *Research track*.

## Index

- `TODO.md` holds outstanding work, and is the only backlog. Delete an item when it ships.
- `GAME_RULES.md` is the verified game rules spec, checked against the original binary. Update it only with a rule change that passes `tests/test_jax_solutions.py`.
- `BINARY_ANALYSIS.md` holds the Ghidra notes on `WinMM.exe`: function addresses and what each does. Update it when more of the binary is reverse-engineered.
- `solutions.txt` is a human walkthrough from GameFAQs. It is test data for `tests/test_solutions.py`, not a doc to edit.
- `IDEAS.md` holds the project goal, why this game, and research directions that are not yet work. A direction that becomes concrete work moves to `TODO.md`. Update it when the goal changes or a direction is tried and settled.
- `CURRICULUM_TRAINING.md` covers the curriculum track: why GA levels under a learned policy, the loop in `experiments/curriculum_gs6.py`, the record of runs, and why the loop's rules are what they are. Update it when the loop or its design changes, and after every run worth comparing against.
- `papers/` holds PDFs behind the architecture ideas in `IDEAS.md`. Its own `.gitignore` keeps them out of git, so they exist only on the machine that downloaded them and no doc may depend on one being present.
