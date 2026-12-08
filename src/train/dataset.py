"""Behavioral cloning dataset: per-state optimal actions from Rust BFS."""

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int

import mummymaze_rust
from src.env.level_bank import LevelBank, get_level, load_all_levels
from src.env.obs import observe
from src.train.wire import state_tuples_to_env_states


def decode_action_masks(action_masks_raw: bytes) -> np.ndarray:
  """Decode action bitmasks (u8 per state) to soft label vectors (n, 5) float32."""
  masks_np = np.frombuffer(action_masks_raw, dtype=np.uint8).astype(np.int32)
  bits = ((masks_np[:, None] >> np.arange(5)[None, :]) & 1).astype(np.float32)
  counts = np.maximum(bits.sum(axis=1, keepdims=True), 1)
  return bits / counts


@dataclass(frozen=True)
class BCDataset:
  """Behavioral cloning dataset for one grid_size."""

  grid_size: int
  n_levels: int
  n_states: int

  # Level data bank (shared with RL env)
  bank: LevelBank

  # Per-state arrays
  state_tuples: Int[Array, "n_states 12"]  # raw state fields
  action_targets: Float[Array, "n_states 5"]  # soft labels
  level_idx: Int[Array, "n_states"]  # maps states -> bank index

  # Train/val masks over states (derived from bank's level-based split)
  train_mask: Bool[Array, "n_states"]
  val_mask: Bool[Array, "n_states"]


def epoch_batches(n_train: int, batch_size: int) -> int:
  """Batches in a training epoch over `n_train` states: every state is used.

  The last batch is filled by wrapping around to the start of the epoch's
  permutation, so batches keep one shape and no state is dropped.
  """
  return -(-n_train // batch_size)


def make_batch_obs(
  grid_size: int,
  bank: LevelBank,
  state_tuples: Int[Array, "B 12"],
  level_idx: Int[Array, "B"],
) -> Float[Array, "B 10 Np1 Np1"]:
  """Build observations for a batch of states on-the-fly.

  JIT'd per grid_size. Uses vmap over observe().
  """
  # Get per-state LevelData by indexing into the bank
  level_data = jax.vmap(lambda i: get_level(bank, i))(level_idx)

  # Convert state tuples to EnvState
  env_states = state_tuples_to_env_states(state_tuples)

  # vmap observe over the batch
  return jax.vmap(lambda ld, es: observe(grid_size, ld, es))(level_data, env_states)


def load_bc_dataset(
  maze_dir: Path,
  val_fraction: float = 0.1,
  seed: int = 42,
) -> tuple[dict[int, BCDataset], dict[int, list[tuple[str, int]]]]:
  """Load the full behavioral cloning dataset.

  1. Calls Rust best_actions_all for per-state best action data
  2. Calls load_all_levels for dedup set + LevelBank data
  3. Filters to canonical (deduplicated) levels
  4. Builds BCDataset per grid_size

  Returns (datasets, sources) where:
    datasets: dict mapping grid_size -> BCDataset
    sources: dict mapping grid_size -> list of (file_stem, sublevel_idx)
  """
  # Load Rust optimal actions
  rust_data = mummymaze_rust.best_actions_all(str(maze_dir))

  # Load level banks (with dedup) for LevelData and train/val split
  banks, sources = load_all_levels(maze_dir, val_fraction=val_fraction, seed=seed)

  # Build dedup lookup: (file_stem, sublevel) -> bank_index per grid_size
  source_to_bank_idx: dict[int, dict[tuple[str, int], int]] = {}
  for gs, src_list in sources.items():
    source_to_bank_idx[gs] = {(stem, sub): i for i, (stem, sub) in enumerate(src_list)}

  # Build train index sets per grid_size for level-based split
  train_idx_sets: dict[int, set[int]] = {}
  for gs, bank in banks.items():
    train_idx_sets[gs] = set(np.array(bank.train_indices).tolist())

  # Accumulate per-grid_size data
  gs_tuples: dict[int, list[np.ndarray]] = {}
  gs_masks: dict[int, list[np.ndarray]] = {}
  gs_level_idx: dict[int, list[int]] = {}
  gs_is_train: dict[int, list[bool]] = {}

  for entry in rust_data:
    file_stem: str = entry["file"]
    sublevel: int = entry["sublevel"]
    grid_size: int = entry["grid_size"]

    if grid_size not in source_to_bank_idx:
      continue
    lookup = source_to_bank_idx[grid_size]
    key = (file_stem, sublevel)
    if key not in lookup:
      continue  # not in canonical deduped set

    bank_idx = lookup[key]
    states = entry["states"]
    action_masks_raw = entry["action_masks"]
    n = len(states)

    # Convert state tuples to numpy array (vectorized)
    tuples_np = np.array(states, dtype=np.int32).reshape(n, 12)

    targets_np = decode_action_masks(action_masks_raw)

    if grid_size not in gs_tuples:
      gs_tuples[grid_size] = []
      gs_masks[grid_size] = []
      gs_level_idx[grid_size] = []
      gs_is_train[grid_size] = []

    gs_tuples[grid_size].append(tuples_np)
    gs_masks[grid_size].append(targets_np)
    gs_level_idx[grid_size].extend([bank_idx] * n)
    is_train = bank_idx in train_idx_sets[grid_size]
    gs_is_train[grid_size].extend([is_train] * n)

  # Build BCDataset per grid_size
  datasets: dict[int, BCDataset] = {}
  for gs in sorted(gs_tuples):
    all_tuples = np.concatenate(gs_tuples[gs], axis=0)
    all_targets = np.concatenate(gs_masks[gs], axis=0)
    all_level_idx = np.array(gs_level_idx[gs], dtype=np.int32)
    all_is_train = np.array(gs_is_train[gs], dtype=np.bool_)

    n_states = all_tuples.shape[0]
    n_levels = banks[gs].n_levels

    datasets[gs] = BCDataset(
      grid_size=gs,
      n_levels=n_levels,
      n_states=n_states,
      bank=banks[gs],
      state_tuples=jnp.array(all_tuples),
      action_targets=jnp.array(all_targets),
      level_idx=jnp.array(all_level_idx),
      train_mask=jnp.array(all_is_train),
      val_mask=jnp.array(~all_is_train),
    )

  return datasets, sources


def restrict_grid_sizes[T](
  by_grid_size: dict[int, T], grid_sizes: list[int]
) -> dict[int, T]:
  """The entries of a per-grid-size dict for `grid_sizes` only.

  Applied to what `load_bc_dataset` returns, not inside it: the train/val
  split of each grid size is drawn from one key in turn, so the split of
  the sizes kept is the one every checkpoint was trained and rated on.
  """
  missing = sorted(set(grid_sizes) - set(by_grid_size))
  if missing:
    raise ValueError(f"no levels of grid size {missing}; have {sorted(by_grid_size)}")
  return {gs: by_grid_size[gs] for gs in sorted(set(grid_sizes))}


def subset_train_levels(
  datasets: dict[int, BCDataset], train_fraction: float, subset_seed: int
) -> dict[int, BCDataset]:
  """Keep a seeded `train_fraction` of each grid size's training levels.

  Each grid size's training levels, taken in index order, are permuted by a
  generator seeded with (`subset_seed`, grid size), and the first
  ceil(train_fraction * n) are kept. For one `subset_seed` the kept sets are
  therefore nested: a quarter is inside a half is inside the whole. n counts
  every training level of the bank, the few with no solution (and so no
  states) included.

  A dropped level stays in the bank and its states stay in the arrays, in
  neither mask, so bank indices and `sources` are unchanged. It leaves
  `bank.train_indices` too, which is what dihedral expansion, GA seeding
  and real replay draw from. Whole levels only, and validation is untouched.
  """
  if not 0.0 < train_fraction <= 1.0:
    raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")
  if train_fraction == 1.0:
    return datasets
  out: dict[int, BCDataset] = {}
  for gs, ds in datasets.items():
    train_levels = np.sort(np.asarray(ds.bank.train_indices))
    rng = np.random.default_rng([subset_seed, gs])
    n_keep = math.ceil(train_fraction * len(train_levels))
    kept = np.sort(rng.permutation(train_levels)[:n_keep])
    keep_state = np.isin(np.asarray(ds.level_idx), kept)
    out[gs] = dataclasses.replace(
      ds,
      bank=dataclasses.replace(
        ds.bank, train_indices=jnp.asarray(kept, dtype=ds.bank.train_indices.dtype)
      ),
      train_mask=ds.train_mask & jnp.asarray(keep_state),
    )
  return out


def real_levels(
  sources: list[tuple[str, int]],
  indices: object,
  maze_dir: Path,
) -> list[mummymaze_rust.Level]:
  """The real levels at `indices` of a level bank, as Rust Level objects."""
  wanted = set(int(x) for x in np.asarray(indices))

  # Group by file to avoid re-parsing
  by_file: dict[str, list[int]] = {}
  for idx in sorted(wanted):
    if idx < len(sources):
      stem, sub = sources[idx]
      by_file.setdefault(stem, []).append(sub)

  levels = []
  for stem, subs in by_file.items():
    try:
      all_in_file = mummymaze_rust.parse_file(str(maze_dir / f"{stem}.dat"))
      for sub in subs:
        if sub < len(all_in_file):
          levels.append(all_in_file[sub])
    except Exception:
      continue

  return levels


def solvable(levels: list[mummymaze_rust.Level]) -> list[mummymaze_rust.Level]:
  """The levels BFS finds a solution for.

  A level with none scores 0 under any policy, so a mean policy win
  probability is taken over these: the validation set of the curriculum loop
  and of `experiments/rate_checkpoint.py`. The bank keeps the others, with
  no states.
  """
  return [lev for lev in levels if mummymaze_rust.solve(lev) is not None]
