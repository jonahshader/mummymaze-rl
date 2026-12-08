"""Seeds derived by hashing, so that nearby ones share nothing.

A run's rounds, a GA's runs and the levels of a random batch each need a
seed of their own. Adding indices to the run's seed makes them collide:
round 1 of seed 0 is round 0 of seed 1, and since `generate_random_solvable`
seeds its level i with `seed + i`, two batches whose seeds are one apart
share all but one level. Every derived seed goes through `derive_seed`.
"""

import hashlib


def derive_seed(seed: int, purpose: str, *index: int) -> int:
  """A 63-bit seed for one `purpose` and `index` under a run's `seed`.

  Deterministic, and any change to an argument gives an unrelated seed.
  `generate_random_solvable` still adds i to the seed it is given, so two
  batches share levels if their seeds are closer than the batch is long:
  for two derived seeds and 1,024 levels that has a probability of about
  2^-52.
  """
  text = repr((seed, purpose, *index)).encode()
  return int.from_bytes(hashlib.blake2b(text, digest_size=8).digest(), "little") >> 1
