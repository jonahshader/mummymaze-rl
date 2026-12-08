//! Random solvable level generator.
//!
//! Generates levels with random wall layouts and entity placements,
//! retrying until BFS-solvable. Entity composition is configurable
//! via spawn probabilities.

use crate::parse::{Level, MAX_GRID, EXIT_E, EXIT_N, EXIT_S, EXIT_W, WALL_E, WALL_N, WALL_S, WALL_W};
use crate::solver;
use rand::Rng;
use std::collections::HashSet;

use super::mutation::{find_unoccupied_cell, repair_gate};

/// Configuration for random level generation.
#[derive(Debug, Clone)]
pub struct RandomLevelConfig {
    pub grid_size: i32,
    /// Probability that each interior wall exists.
    pub wall_density: f64,
    /// Probability of a second mummy.
    pub mummy2_prob: f64,
    /// Probability of a scorpion.
    pub scorpion_prob: f64,
    /// Probability of 1 trap.
    pub trap1_prob: f64,
    /// Probability of 2 traps (only if trap1 also spawned).
    pub trap2_prob: f64,
    /// Probability of a gate+key pair.
    pub gate_prob: f64,
    /// Probability of flip (red mummies = horizontal-first). 0 in
    /// `for_grid_size`: see there.
    pub flip_prob: f64,
    /// Maximum BFS solve attempts before giving up on one candidate.
    pub max_attempts: usize,
}

impl RandomLevelConfig {
    /// Priors matching the real levels (`mazes/*.dat`) of one grid size, as a
    /// model sees them: `flip=false` only.
    ///
    /// Rates are those of the real levels deduplicated under dihedral symmetry
    /// (`canonical_fingerprint`), measured 2026-12-07. `flip_prob` is 0: a
    /// `flip=true` level is its transpose with `flip=false`, which is how the
    /// policy network is shown it (`CanonicalPolicy`), and a `flip=true` level
    /// with a gate has no transpose, so the generator makes neither. The wall
    /// columns are measured with the real `flip=true` levels transposed
    /// (2026-12-08), which exchanges their horizontal and vertical walls; in
    /// the levels' own frames they were 0.235 / 0.249, 0.242 / 0.244 and
    /// 0.211 / 0.210. `wall_density` is the mean of the two columns, which a
    /// transpose leaves as it was; `trap1_prob` is the rate of levels with at
    /// least one trap, and `trap2_prob` the rate of two traps among those.
    ///
    /// | grid | walls h / v   | mummy2 | scorpion | >=1 trap | 2 traps | gate  |
    /// |------|---------------|--------|----------|----------|---------|-------|
    /// | 6    | 0.229 / 0.255 | 0.299  | 0.281    | 0.537    | 0.100   | 0.424 |
    /// | 8    | 0.239 / 0.247 | 0.386  | 0.330    | 0.625    | 0.121   | 0.430 |
    /// | 10   | 0.210 / 0.211 | 0.330  | 0.373    | 0.631    | 0.164   | 0.460 |
    ///
    /// The real levels have red mummies (`flip=true`) in 0.264, 0.345 and 0.341
    /// of levels, none of them with a gate.
    ///
    /// `generate_random_solvable` draws the composition once and retries only the
    /// layout, so the solvability filter does not skew these rates: the levels it
    /// returns are within 0.012 of every column but the walls (measured
    /// 2026-12-07 on 5,000 gs=6 and 2,000 each gs=8 and gs=10 levels,
    /// `tests::report_returned_rates`). It draws horizontal and vertical walls at
    /// the one `wall_density`, so at gs=6 it returns about 0.013 more horizontal
    /// and 0.013 fewer vertical walls than the real levels have.
    ///
    /// Grid sizes other than 6, 8 and 10 get the gs=10 priors.
    pub fn for_grid_size(grid_size: i32) -> Self {
        let (wall_density, mummy2_prob, scorpion_prob, trap1_prob, two_traps, gate_prob) =
            match grid_size {
                6 => (0.242, 0.299, 0.281, 0.537, 0.100, 0.424),
                8 => (0.243, 0.386, 0.330, 0.625, 0.121, 0.430),
                _ => (0.2105, 0.330, 0.373, 0.631, 0.164, 0.460),
            };
        Self {
            grid_size,
            wall_density,
            mummy2_prob,
            scorpion_prob,
            trap1_prob,
            trap2_prob: two_traps / trap1_prob,
            gate_prob,
            flip_prob: 0.0,
            max_attempts: 1000,
        }
    }
}

impl Default for RandomLevelConfig {
    fn default() -> Self {
        Self::for_grid_size(6)
    }
}

/// Which entities a level has, drawn once per returned level.
#[derive(Debug, Clone, Copy)]
struct Composition {
    flip: bool,
    mummy2: bool,
    scorpion: bool,
    trap_count: i32,
    gate: bool,
}

impl Composition {
    fn sample(rng: &mut impl Rng, config: &RandomLevelConfig) -> Self {
        let flip = rng.random_bool(config.flip_prob);
        let mummy2 = rng.random_bool(config.mummy2_prob);
        let scorpion = rng.random_bool(config.scorpion_prob);
        let trap_count = if rng.random_bool(config.trap1_prob) {
            if rng.random_bool(config.trap2_prob) { 2 } else { 1 }
        } else {
            0
        };
        let gate = rng.random_bool(config.gate_prob);
        Self { flip, mummy2, scorpion, trap_count, gate }
    }
}

/// Generate a single random solvable level.
///
/// The entity composition (second mummy, scorpion, traps, gate, red) is drawn
/// once from the config's probabilities, and only the walls, exit and positions
/// are redrawn until BFS finds a solution. Redrawing the composition too would
/// let the solvability filter skew it: solvable candidates have a second mummy
/// about 0.11 less often than the prior at every grid size, and a scorpion
/// 0.02 to 0.04 less often (measured 2026-12-07, `tests::report_returned_rates`).
///
/// Retries up to `config.max_attempts` times. Returns `None` if no solvable
/// level is found within the attempt limit.
pub fn generate_random_solvable(
    rng: &mut impl Rng,
    config: &RandomLevelConfig,
) -> Option<Level> {
    let comp = Composition::sample(rng, config);
    for _ in 0..config.max_attempts {
        let level = generate_random_level(rng, config, comp);
        let result = solver::solve(&level);
        if result.moves.is_some() {
            return Some(level);
        }
    }
    None
}

/// Generate a single random level of a given composition (may or may not be solvable).
fn generate_random_level(rng: &mut impl Rng, config: &RandomLevelConfig, comp: Composition) -> Level {
    let n = config.grid_size;
    let flip = comp.flip;

    // --- Walls ---
    let mut walls = [0u32; MAX_GRID * MAX_GRID];

    // Boundary walls (always present)
    for i in 0..n {
        // Top row: WALL_N
        walls[i as usize] |= WALL_N;
        // Bottom row: WALL_S
        walls[(i + (n - 1) * 10) as usize] |= WALL_S;
        // Left column: WALL_W
        walls[(i * 10) as usize] |= WALL_W;
        // Right column: WALL_E
        walls[((n - 1) + i * 10) as usize] |= WALL_E;
    }

    // Random interior horizontal walls
    for r in 1..n {
        for c in 0..n {
            if rng.random_bool(config.wall_density) {
                let upper = (c + (r - 1) * 10) as usize;
                let lower = (c + r * 10) as usize;
                walls[upper] |= WALL_S;
                walls[lower] |= WALL_N;
            }
        }
    }

    // Random interior vertical walls
    for r in 0..n {
        for c in 1..n {
            if rng.random_bool(config.wall_density) {
                let left = ((c - 1) + r * 10) as usize;
                let right = (c + r * 10) as usize;
                walls[left] |= WALL_E;
                walls[right] |= WALL_W;
            }
        }
    }

    // --- Exit ---
    let side = rng.random_range(0..4);
    let exit_pos = rng.random_range(0..n);
    let (exit_row, exit_col, exit_mask) = match side {
        0 => {
            // North
            let idx = exit_pos as usize;
            walls[idx] &= !WALL_N;
            walls[idx] |= EXIT_N;
            (0, exit_pos, EXIT_N)
        }
        1 => {
            // South
            let idx = (exit_pos + (n - 1) * 10) as usize;
            walls[idx] &= !WALL_S;
            walls[idx] |= EXIT_S;
            (n - 1, exit_pos, EXIT_S)
        }
        2 => {
            // West
            let idx = (exit_pos * 10) as usize;
            walls[idx] &= !WALL_W;
            walls[idx] |= EXIT_W;
            (exit_pos, 0, EXIT_W)
        }
        _ => {
            // East
            let idx = ((n - 1) + exit_pos * 10) as usize;
            walls[idx] &= !WALL_E;
            walls[idx] |= EXIT_E;
            (exit_pos, n - 1, EXIT_E)
        }
    };

    // --- Entity placement ---
    let mut occupied = HashSet::new();
    // Don't place entities on the exit cell
    occupied.insert((exit_row, exit_col));

    let player = find_unoccupied_cell(n, &occupied, rng).unwrap_or((0, 0));
    occupied.insert(player);

    let mummy1 = find_unoccupied_cell(n, &occupied, rng).unwrap_or((n - 1, n - 1));
    occupied.insert(mummy1);

    let (m2r, m2c, has_mummy2) = if comp.mummy2 {
        if let Some(pos) = find_unoccupied_cell(n, &occupied, rng) {
            occupied.insert(pos);
            (pos.0, pos.1, true)
        } else {
            (99, 99, false)
        }
    } else {
        (99, 99, false)
    };

    let (sr, sc, has_scorpion) = if comp.scorpion {
        if let Some(pos) = find_unoccupied_cell(n, &occupied, rng) {
            occupied.insert(pos);
            (pos.0, pos.1, true)
        } else {
            (99, 99, false)
        }
    } else {
        (99, 99, false)
    };

    let mut trap_count = 0;
    let (t1r, t1c) = if comp.trap_count >= 1 {
        if let Some(pos) = find_unoccupied_cell(n, &occupied, rng) {
            occupied.insert(pos);
            trap_count = 1;
            (pos.0, pos.1)
        } else {
            (99, 99)
        }
    } else {
        (99, 99)
    };

    let (t2r, t2c) = if trap_count == 1 && comp.trap_count >= 2 {
        if let Some(pos) = find_unoccupied_cell(n, &occupied, rng) {
            occupied.insert(pos);
            trap_count = 2;
            (pos.0, pos.1)
        } else {
            (99, 99)
        }
    } else {
        (99, 99)
    };

    let (gr, gc, kr, kc, has_gate) = if comp.gate {
        // Gate must not be on rightmost column (east edge would point off-grid)
        let gate_pos = find_unoccupied_cell(n - 1, &occupied, rng);
        if let Some(gp) = gate_pos {
            if let Some(kp) = find_unoccupied_cell(n, &occupied, rng) {
                occupied.insert(gp);
                occupied.insert(kp);
                (gp.0, gp.1, kp.0, kp.1, true)
            } else {
                (99, 99, 99, 99, false)
            }
        } else {
            (99, 99, 99, 99, false)
        }
    } else {
        (99, 99, 99, 99, false)
    };

    let mut level = Level {
        grid_size: n,
        flip,
        walls,
        player_row: player.0,
        player_col: player.1,
        mummy1_row: mummy1.0,
        mummy1_col: mummy1.1,
        mummy2_row: m2r,
        mummy2_col: m2c,
        has_mummy2,
        scorpion_row: sr,
        scorpion_col: sc,
        has_scorpion,
        trap1_row: t1r,
        trap1_col: t1c,
        trap2_row: t2r,
        trap2_col: t2c,
        trap_count,
        gate_row: gr,
        gate_col: gc,
        has_gate,
        key_row: kr,
        key_col: kc,
        exit_row,
        exit_col,
        exit_mask,
    };

    if has_gate {
        repair_gate(&mut level);
    }

    level
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rayon::prelude::*;

    /// Rates of a set of levels, in the columns of `for_grid_size`'s table:
    /// h walls, v walls, mummy2, scorpion, >=1 trap, 2 traps, gate, red.
    fn rates(levels: &[Level]) -> [f64; 8] {
        let mut sums = [0.0; 8];
        for l in levels {
            let n = l.grid_size as usize;
            let (h, v) = l.to_edges();
            let h_int: Vec<bool> = (1..n).flat_map(|r| (0..n).map(move |c| (r, c)))
                .map(|(r, c)| h[r * n + c]).collect();
            let v_int: Vec<bool> = (0..n).flat_map(|r| (1..n).map(move |c| (r, c)))
                .map(|(r, c)| v[r * (n + 1) + c]).collect();
            sums[0] += h_int.iter().filter(|&&w| w).count() as f64 / h_int.len() as f64;
            sums[1] += v_int.iter().filter(|&&w| w).count() as f64 / v_int.len() as f64;
            sums[2] += l.has_mummy2 as u8 as f64;
            sums[3] += l.has_scorpion as u8 as f64;
            sums[4] += (l.trap_count >= 1) as u8 as f64;
            sums[5] += (l.trap_count >= 2) as u8 as f64;
            sums[6] += l.has_gate as u8 as f64;
            sums[7] += l.flip as u8 as f64;
        }
        sums.map(|s| s / levels.len() as f64)
    }

    fn generate(config: &RandomLevelConfig, count: u64, seed: u64) -> Vec<Level> {
        (0..count)
            .into_par_iter()
            .filter_map(|i| {
                let mut rng = StdRng::seed_from_u64(seed + i);
                generate_random_solvable(&mut rng, config)
            })
            .collect()
    }

    /// The real levels with the `flip=true` ones transposed, so none is red.
    const REAL: [(i32, [f64; 8]); 3] = [
        (6, [0.229, 0.255, 0.299, 0.281, 0.537, 0.100, 0.424, 0.0]),
        (8, [0.239, 0.247, 0.386, 0.330, 0.625, 0.121, 0.430, 0.0]),
        (10, [0.210, 0.211, 0.330, 0.373, 0.631, 0.164, 0.460, 0.0]),
    ];

    #[test]
    fn default_is_gs6_and_trap2_is_conditional() {
        let d = RandomLevelConfig::default();
        assert_eq!(d.grid_size, 6);
        assert_eq!(d.mummy2_prob, 0.299);
        for (gs, real) in REAL {
            let c = RandomLevelConfig::for_grid_size(gs);
            assert_eq!(c.grid_size, gs);
            assert!((c.trap1_prob * c.trap2_prob - real[5]).abs() < 1e-12);
        }
    }

    /// The solvability filter must not skew the composition away from the priors.
    #[test]
    fn returned_rates_match_real_levels_gs6() {
        let (gs, real) = REAL[0];
        let levels = generate(&RandomLevelConfig::for_grid_size(gs), 2000, 0);
        assert_eq!(levels.len(), 2000);
        let got = rates(&levels);
        for i in 0..8 {
            assert!((got[i] - real[i]).abs() < 0.04, "column {i}: {} vs {}", got[i], real[i]);
        }
        assert!(levels.iter().all(|l| !l.flip));
    }

    /// The priors make no `flip=true` level at any grid size; asking for them does.
    #[test]
    fn priors_make_no_flip_level() {
        for gs in [6, 8, 10] {
            let config = RandomLevelConfig::for_grid_size(gs);
            assert_eq!(config.flip_prob, 0.0);
            assert!(generate(&config, 200, 7).iter().all(|l| !l.flip));
        }
        let red = RandomLevelConfig { flip_prob: 1.0, ..RandomLevelConfig::for_grid_size(6) };
        assert!(generate(&red, 50, 7).iter().all(|l| l.flip));
    }

    /// Prints the rates of the levels the generator returns against the real
    /// levels'. Run with
    /// `cargo test --release -- --ignored --nocapture returned_rates`.
    #[test]
    #[ignore]
    fn report_returned_rates() {
        let names = ["h walls", "v walls", "mummy2", "scorpion", ">=1 trap", "2 traps", "gate", "red"];
        for (gs, real) in REAL {
            let count = if gs == 6 { 5000 } else { 2000 };
            let config = RandomLevelConfig::for_grid_size(gs);
            let levels = generate(&config, count, 1_000_000);
            let got = rates(&levels);
            println!("gs={gs}: {} levels", levels.len());
            for i in 0..8 {
                println!("  {:<9} real {:.3}  returned {:.3}  diff {:+.3}",
                    names[i], real[i], got[i], got[i] - real[i]);
            }
        }
    }
}
