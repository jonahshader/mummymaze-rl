#!/usr/bin/env bash
# What a GA run does when it has no level far enough from its earlier ones:
# three short curriculum runs from the canonical starting checkpoint, one
# seed, 8 rounds of 2 epochs, one at a time, JAX's pool at 40% of the GPU
# (the process holds about 14 GB). They differ in the one flag named.
set -u
cd "$(dirname "$0")/../.."
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4
run() { # name, then the arm's flags
  local name=$1; shift
  echo "$(date -Is) start $name (commit $(git rev-parse --short HEAD))" >> logs/step5-check/batch.log
  uv run python -m experiments.curriculum_gs6 \
    --checkpoint checkpoints/bc-canonical/all-s0-resume/epoch050 \
    --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
    --n-ga-runs 64 --ga-pop-size 16 --ga-generations 20 --n-random-levels 1024 \
    --batch-size 2048 --target-log-wp -0.3 --lr 3e-4 \
    --win-prob-threshold 1.1 --n-rounds 8 --max-epochs-per-round 2 --seed 0 \
    --checkpoint-dir "checkpoints/step5-check/$name" --wandb-project mummymaze-curriculum "$@" \
    > "logs/step5-check/$name.log" 2>&1
  local rc=$?
  echo "$(date -Is) end $name (exit $rc)" >> logs/step5-check/batch.log
}
run restart-s0
run norestart-s0 --no-ga-restart-empty-runs
run novelty03-s0 --ga-novelty-weight 0.3
run novelty03-norestart-s0 --ga-novelty-weight 0.3 --no-ga-restart-empty-runs
