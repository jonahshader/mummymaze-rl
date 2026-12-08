"""Validation win probability with the policy's logits divided by a temperature."""
import sys
from pathlib import Path
import numpy as np, mummymaze_rust as m
import src.train.ga as ga
from src.train.legal_actions import masked_policy_probs
from src.train.checkpoint import load_model_weights
from src.train.dataset import load_bc_dataset
from src.train.dataset import real_levels as _real_levels

datasets, sources = load_bc_dataset(Path("mazes"))
val = [l for l in _real_levels(sources[6], datasets[6].bank.val_indices, Path("mazes")) if m.solve(l) is not None]
T = [1.0]
setattr(ga, "masked_policy_probs", lambda logits, legal: masked_policy_probs(logits / T[0], legal))
print("n val", len(val), "| columns: T=1, 0.5, 0.25, 0.1  as mean (levels>0.99 / levels<0.01)")
for ck in sys.argv[1:]:
  model = load_model_weights(Path(ck), arch="resnet-attn"); row = []
  for t in (1.0, 0.5, 0.25, 0.1):
    T[0] = t
    wp = 10 ** np.array(ga.compute_policy_win_probs_batched(val, model, 6))
    row.append(f"{wp.mean():.3f} ({int((wp > 0.99).sum())}/{int((wp < 0.01).sum())})")
  print(ck.split("checkpoints/")[-1], " | ".join(row))
