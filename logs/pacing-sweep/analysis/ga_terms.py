"""Per GA level of a pacing-sweep run: win-prob term and size term of its fitness."""
import json, math, sys
from pathlib import Path
import numpy as np
import mummymaze_rust as m
from src.train.checkpoint import load_model_weights
from src.train.dataset import load_bc_dataset
from src.train.ga import compute_policy_win_probs_batched
from src.train.dataset import real_levels as _real_levels

run = Path(sys.argv[1]); seed = int(sys.argv[2])
datasets, sources = load_bc_dataset(Path("mazes"))
bank = datasets[6].bank
real_train = _real_levels(sources[6], bank.train_indices, Path("mazes"))
shapes = [(e["bfs_moves"], e["n_states"]) for e in m.ga_evaluate_batch(real_train)]
rng = np.random.default_rng(seed)
targets = [shapes[i] for i in rng.integers(len(shapes), size=64)]
tm = np.array([t[0] for t in targets]); ts = np.array([t[1] for t in targets])
print(f"real train: n={len(shapes)} moves median {np.median([s[0] for s in shapes])} states median {np.median([s[1] for s in shapes])}")
mvs = np.array([s[0] for s in shapes])
print("real moves percentiles 10/25/50/75/90:", np.percentile(mvs, [10, 25, 50, 75, 90]), "P(moves<=11)=%.2f" % np.mean(mvs <= 11))
for sd in (0, 1, 2):
  t = [shapes[i][0] for i in np.random.default_rng(sd).integers(len(shapes), size=64)]
  print(f"  seed {sd}: target moves median {np.median(t)}")
print(f"64 targets: moves median {np.median(tm)} (quartiles {np.percentile(tm,[25,75])}), states median {np.median(ts)}")
print("round n | wp median | wp-term | moves got/target (median) | moves-term | states-term | frac moves<target/1.5 | corr(target moves, got moves)")
for r in [int(x) for x in sys.argv[3:]]:
  f = run / "levels" / f"round_{r:03d}.jsonl"
  levels = [m.Level.from_json(line) for line in f.read_text().splitlines()]
  model = load_model_weights(run / f"epoch{51 + r:03d}", arch="resnet-attn")
  lwp = np.array(compute_policy_win_probs_batched(levels, model, 6))
  ev = m.ga_evaluate_batch(levels)
  mv = np.array([e["bfs_moves"] for e in ev]); st = np.array([e["n_states"] for e in ev])
  if len(levels) != 64:
    print(r, len(levels), "levels: cannot pair with runs"); continue
  wt = np.abs(lwp + 0.3); mt = np.abs(np.log10(mv / tm)); stt = np.abs(np.log10(st / ts))
  fin = np.isfinite(wt)
  print(f"{r:3d} {len(levels)} | {np.median(10**lwp):.2f} | {np.median(wt[fin]):.3f} | {np.median(mv):.0f}/{np.median(tm):.0f} | {np.median(mt):.3f} | {np.median(stt):.3f} | {np.mean(mv < tm/1.5):.2f} | {np.corrcoef(tm, mv)[0,1]:.2f}")
  if r == int(sys.argv[-1]):
    o = np.argsort(tm)
    print("target moves:", tm[o].tolist()); print("got moves:   ", mv[o].tolist())
    print("target states:", ts[o].tolist()); print("got states:   ", st[o].tolist())
