#!/usr/bin/env bash
# Step 3 of the plan of 2026-12-07: BC from scratch on canonical input.
# usage: run.sh all | curve SEED | rest SEED PID
# "all": one run on every grid size, 50 epochs, as epoch050 was trained. It
# waits for every curve lane to end: beside a gs=6 run it ran out of GPU memory
# in its first epoch (2026-12-08).
# "curve SEED": gs=6 only on all, a half and a quarter of the training levels,
# one run at a time. Epochs are scaled so every arm takes the same number of
# gradient steps (100 epochs of the full gs=6 set). Two lanes fit on the GPU.
# "rest SEED PID": the half and the quarter, once process PID has ended.
set -u
cd "$(dirname "$0")/../.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
COMMON=(config/bc_default.py --arch=resnet-attn "--hparams={'attn_res': True, 'width': 4}"
  --lr=0.002 --batch_size=1024 --dihedral_augment=true --wandb_project=mummymaze)
run() { # name, then the run's own flags
  local name=$1; shift
  echo "$(date -Is) start $name (commit $(git rev-parse --short HEAD))" >> logs/bc-canonical/batch.log
  uv run python -m src.train "${COMMON[@]}" "$@" --run_id="$name" \
    --checkpoint_dir="checkpoints/bc-canonical/$name" \
    --metrics_path="logs/bc-canonical/$name.level_metrics.json" \
    > "logs/bc-canonical/$name.log" 2>&1
  local rc=$?
  echo "$(date -Is) end $name (exit $rc)" >> logs/bc-canonical/batch.log
}
rest() {
  run gs6-f050-s$1 --grid_sizes=[6] --train_fraction=0.5 --epochs=200 --seed=$1 --subset_seed=$1
  run gs6-f025-s$1 --grid_sizes=[6] --train_fraction=0.25 --epochs=400 --seed=$1 --subset_seed=$1
}
case "$1" in
  all)
    sleep 30
    while pgrep -f "run.sh (curve|rest)" > /dev/null; do sleep 60; done
    run all-s0 --epochs=50 --seed=0 ;;
  curve)
    run gs6-f100-s$2 --grid_sizes=[6] --train_fraction=1.0 --epochs=100 --seed=$2 --subset_seed=$2
    rest $2 ;;
  rest)
    tail --pid=$3 -f /dev/null
    echo "$(date -Is) end gs6-f100-s$2 (its driver was replaced; see its log)" >> logs/bc-canonical/batch.log
    rest $2 ;;
esac
