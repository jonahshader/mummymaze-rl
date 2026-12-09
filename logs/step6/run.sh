#!/usr/bin/env bash
# Step 6: the loop against its control, real levels in place of the GA's
# (--level-source real). From the canonical starting checkpoint, 8 rounds of
# 2 epochs with the threshold out of reach, so every run trains 16 epochs.
# Two seeds an arm, one run at a time, JAX's pool at 40% of the GPU (the
# process holds about 14 GB). The arms differ in the one flag.
set -u
cd "$(dirname "$0")/../.."
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4
run() { # name, seed, then the arm's flags
  local name=$1 seed=$2; shift 2
  echo "$(date -Is) start $name (commit $(git rev-parse --short HEAD))" >> logs/step6/batch.log
  uv run python -m experiments.curriculum_gs6 \
    --checkpoint checkpoints/bc-canonical/all-s0-resume/epoch050 \
    --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
    --n-ga-runs 64 --ga-pop-size 16 --ga-generations 20 --n-random-levels 1024 \
    --batch-size 2048 --target-log-wp -0.3 --lr 3e-4 \
    --win-prob-threshold 1.1 --n-rounds 8 --max-epochs-per-round 2 --seed "$seed" \
    --checkpoint-dir "checkpoints/step6/$name" --wandb-project mummymaze-curriculum "$@" \
    > "logs/step6/$name.log" 2>&1
  local rc=$?
  echo "$(date -Is) end $name (exit $rc)" >> logs/step6/batch.log
}
for s in ${SEEDS:-0 1}; do
  run loop-s$s $s
  run real-s$s $s --level-source real
done
