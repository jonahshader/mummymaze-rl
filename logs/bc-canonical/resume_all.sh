#!/usr/bin/env bash
# all-s0, stopped by hand after epoch 27 of 50 (2026-12-08 16:32, the GPU's
# memory was needed), resumed from that checkpoint for the 23 epochs left.
# The schedule is built for the whole 50 epochs, and the optimizer state in
# the checkpoint puts it at step 252,558 of it. JAX's pool is held to 62% of
# the GPU, about 20.2 GB, reserved at the start, and the process holds about
# 3.5 GB more outside the pool, so about 24 GB in all. At 73% the process
# held 27.4 GB (a first resume, stopped after one epoch); uncapped it grew to
# 30 GB.
# Checkpoints epoch028 to epoch050 go to all-s0-resume, not into the directory
# the run starts from.
set -u
cd "$(dirname "$0")/../.."
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.62
name=all-s0-resume
echo "$(date -Is) start $name (commit $(git rev-parse --short HEAD))" >> logs/bc-canonical/batch.log
uv run python -m src.train config/bc_default.py --arch=resnet-attn "--hparams={'attn_res': True, 'width': 4}" \
  --lr=0.002 --batch_size=1024 --dihedral_augment=true --wandb_project=mummymaze --seed=0 \
  --checkpoint=checkpoints/bc-canonical/all-s0/epoch027 --epochs=23 --schedule_epochs=50 \
  --run_id="$name" --checkpoint_dir="checkpoints/bc-canonical/$name" \
  --metrics_path="logs/bc-canonical/$name.level_metrics.json" \
  > "logs/bc-canonical/$name.log" 2>&1
rc=$?
echo "$(date -Is) end $name (exit $rc)" >> logs/bc-canonical/batch.log
