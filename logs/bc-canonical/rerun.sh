#!/usr/bin/env bash
# usage: rerun.sh rest PID
# gs6-f050-s1 again, once process PID (seed 1's lane) has ended. Its first
# start ran out of GPU memory two minutes in (2026-12-08 05:24), in the
# seconds after the run before it in the lane had exited; the log of that
# start is kept as gs6-f050-s1.oom.log. Called with "rest" so that run.sh's
# all-sizes run, which waits on "run.sh (curve|rest)", waits on this too.
set -u
cd "$(dirname "$0")/../.."
export XLA_PYTHON_CLIENT_PREALLOCATE=false
tail --pid=$2 -f /dev/null
sleep 30
name=gs6-f050-s1
echo "$(date -Is) start $name again (commit $(git rev-parse --short HEAD))" >> logs/bc-canonical/batch.log
uv run python -m src.train config/bc_default.py --arch=resnet-attn "--hparams={'attn_res': True, 'width': 4}" \
  --lr=0.002 --batch_size=1024 --dihedral_augment=true --wandb_project=mummymaze \
  --grid_sizes=[6] --train_fraction=0.5 --epochs=200 --seed=1 --subset_seed=1 --run_id="$name" \
  --checkpoint_dir="checkpoints/bc-canonical/$name" \
  --metrics_path="logs/bc-canonical/$name.level_metrics.json" \
  > "logs/bc-canonical/$name.log" 2>&1
rc=$?
echo "$(date -Is) end $name (exit $rc)" >> logs/bc-canonical/batch.log
