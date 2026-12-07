#!/usr/bin/env bash
# Pacing sweep (2026-12-07, commit 433a61e): 1, 2 and 4 epochs per round at a
# fixed 32 epochs, three seeds each, one run at a time. Seeds are the outer
# loop so that a partial batch still has every arm.
cd /home/jonah/repos/mummymaze-rl || exit 1
for seed in 0 1 2; do
  for arm in "32 1" "16 2" "8 4"; do
    set -- $arm
    name="pace-e$2-s$seed"
    dir="checkpoints/pacing-sweep/$name"
    if [ -e "$dir" ]; then echo "skip $name: $dir exists"; continue; fi
    echo "=== $name start $(date -Is)"
    uv run python -m experiments.curriculum_gs6 \
      --checkpoint checkpoints/resnet-attn-width4/epoch050 \
      --arch resnet-attn --hparams '{"attn_res": true, "width": 4}' \
      --n-ga-runs 64 --ga-pop-size 16 --ga-generations 20 --n-random-levels 1024 \
      --batch-size 2048 --target-log-wp -0.3 --lr 3e-4 \
      --win-prob-threshold 1.1 --n-rounds "$1" --max-epochs-per-round "$2" --seed "$seed" \
      --checkpoint-dir "$dir" --wandb-project mummymaze-curriculum \
      > "logs/pacing-sweep/$name.log" 2>&1
    echo "=== $name exit $? $(date -Is)"
  done
done
