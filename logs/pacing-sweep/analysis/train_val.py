"""Win probability on the real training and validation levels, per checkpoint."""
import sys
from pathlib import Path
import numpy as np
from src.train.checkpoint import load_model_weights
from src.train.dataset import load_bc_dataset
from src.train.ga import compute_policy_win_probs_batched
from src.train.dataset import real_levels as _real_levels

datasets, sources = load_bc_dataset(Path("mazes"))
bank = datasets[6].bank
splits = {"train": _real_levels(sources[6], bank.train_indices, Path("mazes")),
          "val": _real_levels(sources[6], bank.val_indices, Path("mazes"))}
for ck in sys.argv[1:]:
  model = load_model_weights(Path(ck), arch="resnet-attn")
  out = []
  for name, levels in splits.items():
    wp = 10 ** np.array(compute_policy_win_probs_batched(levels, model, 6))
    out.append(f"{name} n={len(levels)} mean={wp.mean():.3f} zero={int((wp == 0).sum())} below0.5={np.mean(wp < 0.5):.2f} above0.99={np.mean(wp > 0.99):.2f}")
  print(ck, "|", " | ".join(out))
