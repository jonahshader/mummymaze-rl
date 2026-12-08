//! Mutation operators for adversarial level generation.

use crate::parse::{Level, EXIT_E, EXIT_N, EXIT_S, EXIT_W, WALL_E, WALL_N, WALL_S, WALL_W};
use rand::Rng;
use std::collections::HashSet;

use super::GaConfig;

/// Collect all occupied entity positions from a level.
pub(crate) fn occupied_cells(level: &Level, include_player: bool) -> HashSet<(i32, i32)> {
    let mut occupied = HashSet::new();
    if include_player {
        occupied.insert((level.player_row, level.player_col));
    }
    occupied.insert((level.mummy1_row, level.mummy1_col));
    if level.has_mummy2 {
        occupied.insert((level.mummy2_row, level.mummy2_col));
    }
    if level.has_scorpion {
        occupied.insert((level.scorpion_row, level.scorpion_col));
    }
    if level.trap_count >= 1 {
        occupied.insert((level.trap1_row, level.trap1_col));
    }
    if level.trap_count >= 2 {
        occupied.insert((level.trap2_row, level.trap2_col));
    }
    occupied
}

/// Which entity field to mutate.
#[derive(Clone, Copy)]
enum EntityKind {
    Mummy1,
    Mummy2,
    Scorpion,
    Trap1,
    Trap2,
}

/// Try up to 20 random cells to find one not in `occupied`, then fall back to
/// the first free cell in row-major order. `None` only if every cell is taken.
pub(crate) fn find_unoccupied_cell(
    n: i32,
    occupied: &HashSet<(i32, i32)>,
    rng: &mut impl Rng,
) -> Option<(i32, i32)> {
    for _ in 0..20 {
        let r = rng.random_range(0..n);
        let c = rng.random_range(0..n);
        if !occupied.contains(&(r, c)) {
            return Some((r, c));
        }
    }
    (0..n)
        .flat_map(|r| (0..n).map(move |c| (r, c)))
        .find(|cell| !occupied.contains(cell))
}

/// A random cell for the player: free of other entities and not the exit cell.
///
/// The player wins by standing on the exit cell at the end of a turn
/// (`docs/GAME_RULES.md`), so a level that starts the player there is won by
/// waiting unless a mummy is close enough to catch them first.
fn find_player_cell(level: &Level, rng: &mut impl Rng) -> Option<(i32, i32)> {
    let mut occupied = occupied_cells(level, false);
    occupied.insert((level.exit_row, level.exit_col));
    find_unoccupied_cell(level.grid_size, &occupied, rng)
}

/// Move the player off the exit cell, if a mutation or crossover put it there.
pub fn repair_player_on_exit(level: &mut Level, rng: &mut impl Rng) {
    if (level.player_row, level.player_col) != (level.exit_row, level.exit_col) {
        return;
    }
    if let Some((r, c)) = find_player_cell(level, rng) {
        level.player_row = r;
        level.player_col = c;
    }
}

/// Toggle a random interior wall bit on both adjacent cells.
pub fn mutate_wall(level: &Level, rng: &mut impl Rng) -> Level {
    let mut out = level.clone();
    let n = level.grid_size;

    if rng.random_bool(0.5) {
        // Horizontal wall between row r-1 and row r (N/S pair)
        let r = rng.random_range(1..n);
        let c = rng.random_range(0..n);
        let upper = (c + (r - 1) * 10) as usize;
        let lower = (c + r * 10) as usize;
        out.walls[upper] ^= WALL_S;
        out.walls[lower] ^= WALL_N;
    } else {
        // Vertical wall between col c-1 and col c (E/W pair)
        let r = rng.random_range(0..n);
        let c = rng.random_range(1..n);
        let left = ((c - 1) + r * 10) as usize;
        let right = (c + r * 10) as usize;
        out.walls[left] ^= WALL_E;
        out.walls[right] ^= WALL_W;
    }

    out
}

/// Move a random mummy/scorpion/trap to an unoccupied cell.
pub fn mutate_entity(level: &Level, rng: &mut impl Rng) -> Level {
    let mut out = level.clone();
    let n = level.grid_size;

    // Collect movable entities
    let mut kinds: Vec<EntityKind> = vec![EntityKind::Mummy1];
    if out.has_mummy2 {
        kinds.push(EntityKind::Mummy2);
    }
    if out.has_scorpion {
        kinds.push(EntityKind::Scorpion);
    }
    if out.trap_count >= 1 {
        kinds.push(EntityKind::Trap1);
    }
    if out.trap_count >= 2 {
        kinds.push(EntityKind::Trap2);
    }

    let kind = kinds[rng.random_range(0..kinds.len())];

    let mut occupied = occupied_cells(&out, true);
    // Remove the entity we're moving so it can land anywhere else
    let old_pos = match kind {
        EntityKind::Mummy1 => (out.mummy1_row, out.mummy1_col),
        EntityKind::Mummy2 => (out.mummy2_row, out.mummy2_col),
        EntityKind::Scorpion => (out.scorpion_row, out.scorpion_col),
        EntityKind::Trap1 => (out.trap1_row, out.trap1_col),
        EntityKind::Trap2 => (out.trap2_row, out.trap2_col),
    };
    occupied.remove(&old_pos);

    if let Some((nr, nc)) = find_unoccupied_cell(n, &occupied, rng) {
        match kind {
            EntityKind::Mummy1 => {
                out.mummy1_row = nr;
                out.mummy1_col = nc;
            }
            EntityKind::Mummy2 => {
                out.mummy2_row = nr;
                out.mummy2_col = nc;
            }
            EntityKind::Scorpion => {
                out.scorpion_row = nr;
                out.scorpion_col = nc;
            }
            EntityKind::Trap1 => {
                out.trap1_row = nr;
                out.trap1_col = nc;
            }
            EntityKind::Trap2 => {
                out.trap2_row = nr;
                out.trap2_col = nc;
            }
        }
    }

    out
}

/// Move the player to an unoccupied cell other than the exit.
pub fn mutate_player(level: &Level, rng: &mut impl Rng) -> Level {
    let mut out = level.clone();

    if let Some((nr, nc)) = find_player_cell(level, rng) {
        out.player_row = nr;
        out.player_col = nc;
    }

    out
}

/// Add an entity (mummy2, scorpion, or trap) that doesn't exist yet.
/// Returns None if all entity slots are already occupied.
pub fn mutate_add_entity(level: &Level, rng: &mut impl Rng) -> Option<Level> {
    // Collect addable entity kinds (check before cloning)
    let mut addable: Vec<EntityKind> = Vec::new();
    if !level.has_mummy2 {
        addable.push(EntityKind::Mummy2);
    }
    if !level.has_scorpion {
        addable.push(EntityKind::Scorpion);
    }
    if level.trap_count == 0 {
        addable.push(EntityKind::Trap1);
    } else if level.trap_count == 1 {
        addable.push(EntityKind::Trap2);
    }

    if addable.is_empty() {
        return None;
    }

    let kind = addable[rng.random_range(0..addable.len())];
    let occupied = occupied_cells(level, true);
    let (nr, nc) = find_unoccupied_cell(level.grid_size, &occupied, rng)?;

    let mut out = level.clone();
    match kind {
        EntityKind::Mummy2 => {
            out.has_mummy2 = true;
            out.mummy2_row = nr;
            out.mummy2_col = nc;
        }
        EntityKind::Scorpion => {
            out.has_scorpion = true;
            out.scorpion_row = nr;
            out.scorpion_col = nc;
        }
        EntityKind::Trap1 => {
            out.trap_count = 1;
            out.trap1_row = nr;
            out.trap1_col = nc;
        }
        EntityKind::Trap2 => {
            out.trap_count = 2;
            out.trap2_row = nr;
            out.trap2_col = nc;
        }
        EntityKind::Mummy1 => unreachable!(),
    }
    Some(out)
}

/// Remove a random optional entity (mummy2, scorpion, or a trap).
/// Returns None if there are no removable entities (only mummy1 + player).
pub fn mutate_remove_entity(level: &Level, rng: &mut impl Rng) -> Option<Level> {
    let mut removable: Vec<EntityKind> = Vec::new();
    if level.has_mummy2 {
        removable.push(EntityKind::Mummy2);
    }
    if level.has_scorpion {
        removable.push(EntityKind::Scorpion);
    }
    if level.trap_count >= 2 {
        removable.push(EntityKind::Trap2);
    }
    if level.trap_count >= 1 {
        removable.push(EntityKind::Trap1);
    }

    if removable.is_empty() {
        return None;
    }

    let mut out = level.clone();
    let kind = removable[rng.random_range(0..removable.len())];
    match kind {
        EntityKind::Mummy2 => {
            out.has_mummy2 = false;
            out.mummy2_row = 99;
            out.mummy2_col = 99;
        }
        EntityKind::Scorpion => {
            out.has_scorpion = false;
            out.scorpion_row = 99;
            out.scorpion_col = 99;
        }
        EntityKind::Trap1 => {
            // If trap2 exists, move it to trap1 slot
            if out.trap_count == 2 {
                out.trap1_row = out.trap2_row;
                out.trap1_col = out.trap2_col;
                out.trap2_row = 99;
                out.trap2_col = 99;
                out.trap_count = 1;
            } else {
                out.trap_count = 0;
                out.trap1_row = 99;
                out.trap1_col = 99;
            }
        }
        EntityKind::Trap2 => {
            out.trap_count = 1;
            out.trap2_row = 99;
            out.trap2_col = 99;
        }
        EntityKind::Mummy1 => unreachable!(),
    }

    Some(out)
}

/// Move the exit to a random border cell/side other than the player's cell.
pub fn mutate_exit(level: &Level, rng: &mut impl Rng) -> Level {
    let mut out = level.clone();
    let n = level.grid_size;

    // Clear old exit: remove exit flag and restore border wall
    let old_idx = (out.exit_col + out.exit_row * 10) as usize;
    out.walls[old_idx] &= !(EXIT_N | EXIT_S | EXIT_E | EXIT_W);
    match out.exit_mask {
        m if m == EXIT_N => out.walls[old_idx] |= WALL_N,
        m if m == EXIT_S => out.walls[old_idx] |= WALL_S,
        m if m == EXIT_E => out.walls[old_idx] |= WALL_E,
        m if m == EXIT_W => out.walls[old_idx] |= WALL_W,
        _ => {}
    }

    // Pick a new random border position: side (0-3) + position along that side.
    // At most two of the 4n positions (a corner's two sides) are the player's
    // cell, so the loop ends.
    let (er, ec, mask, wall_bit) = loop {
        let side = rng.random_range(0..4u8);
        let p = rng.random_range(0..n);
        let pick = match side {
            0 => (0, p, EXIT_N, WALL_N),         // North border
            1 => (n - 1, p, EXIT_S, WALL_S),     // South border
            2 => (p, 0, EXIT_W, WALL_W),         // West border
            _ => (p, n - 1, EXIT_E, WALL_E),     // East border
        };
        if (pick.0, pick.1) != (out.player_row, out.player_col) {
            break pick;
        }
    };

    let new_idx = (ec + er * 10) as usize;
    out.walls[new_idx] &= !wall_bit;  // Remove border wall
    out.walls[new_idx] |= mask;       // Set exit flag
    out.exit_row = er;
    out.exit_col = ec;
    out.exit_mask = mask;

    out
}

/// Move the gate to a random valid position and/or move the key.
/// Gate must not be on the rightmost column (east edge would point off-grid).
/// Returns None if the level has no gate.
pub fn mutate_gate(level: &Level, rng: &mut impl Rng) -> Option<Level> {
    if !level.has_gate {
        return None;
    }
    let mut out = level.clone();
    let n = level.grid_size;
    let occupied = occupied_cells(&out, true);

    // 50% chance to move gate, 50% chance to move key, or both
    let move_gate = rng.random_bool(0.5);
    let move_key = !move_gate || rng.random_bool(0.3);

    if move_gate {
        // Pick a random cell with col < n-1 (so east edge is interior)
        for _ in 0..20 {
            let r = rng.random_range(0..n);
            let c = rng.random_range(0..n - 1); // col < n-1
            out.gate_row = r;
            out.gate_col = c;
            break;
        }
    }

    if move_key {
        if let Some((nr, nc)) = find_unoccupied_cell(n, &occupied, rng) {
            out.key_row = nr;
            out.key_col = nc;
        }
    }

    Some(out)
}

/// Add a gate+key pair to a level without one, both on cells free of other
/// entities. Returns None if the level already has a gate.
pub fn mutate_add_gate(level: &Level, rng: &mut impl Rng) -> Option<Level> {
    if level.has_gate {
        return None;
    }
    let n = level.grid_size;
    let mut occupied = occupied_cells(level, true);
    // Gate must not be on the rightmost column (east edge would point off-grid)
    let (gr, gc) = find_unoccupied_cell(n - 1, &occupied, rng)?;
    occupied.insert((gr, gc));
    let (kr, kc) = find_unoccupied_cell(n, &occupied, rng)?;

    let mut out = level.clone();
    out.has_gate = true;
    out.gate_row = gr;
    out.gate_col = gc;
    out.key_row = kr;
    out.key_col = kc;
    repair_gate(&mut out);
    Some(out)
}

/// Remove the gate+key pair. Returns None if the level has no gate.
pub fn mutate_remove_gate(level: &Level) -> Option<Level> {
    if !level.has_gate {
        return None;
    }
    let mut out = level.clone();
    out.has_gate = false;
    out.gate_row = 99;
    out.gate_col = 99;
    out.key_row = 99;
    out.key_col = 99;
    Some(out)
}

/// Toggle red and white mummies (`flip`: red mummies move horizontally first).
pub fn mutate_flip(level: &Level) -> Level {
    let mut out = level.clone();
    out.flip = !out.flip;
    out
}

/// Repair invalid gate state after mutation/crossover.
///
/// Fixes:
/// 1. Gate on rightmost column (east edge points off-grid) — move inward
/// 2. East wall at gate cell (permanently blocks, hiding the gate) — remove wall
pub fn repair_gate(level: &mut Level) {
    if !level.has_gate {
        return;
    }
    let n = level.grid_size;

    // Fix gate on rightmost column
    if level.gate_col >= n - 1 {
        level.gate_col = n - 2;
    }

    // Remove east wall at gate cell (and matching west wall on neighbor)
    let gate_idx = (level.gate_col + level.gate_row * 10) as usize;
    if level.walls[gate_idx] & WALL_E != 0 {
        level.walls[gate_idx] &= !WALL_E;
        let neighbor_idx = (level.gate_col + 1 + level.gate_row * 10) as usize;
        level.walls[neighbor_idx] &= !WALL_W;
    }
}

/// Apply a random mutation operator using weighted probabilities from config.
///
/// An operator that cannot apply (adding an entity or a gate the level already
/// has, removing one it lacks) leaves the level unchanged.
pub fn mutate_with_config(level: &Level, rng: &mut impl Rng, config: &GaConfig) -> Level {
    let weights = [
        config.w_wall,
        config.w_move_entity,
        config.w_move_player,
        config.w_add_entity,
        config.w_remove_entity,
        config.w_move_exit,
        config.w_move_gate,
        config.w_add_gate,
        config.w_remove_gate,
        config.w_flip,
    ];
    let total: f64 = weights.iter().sum();
    let mut r: f64 = rng.random::<f64>() * total;
    // Fall back to the last positive weight in case rounding leaves r >= total.
    let mut op = weights.iter().rposition(|&w| w > 0.0);
    for (i, &w) in weights.iter().enumerate() {
        if r < w {
            op = Some(i);
            break;
        }
        r -= w;
    }

    let mut result = match op {
        Some(0) => mutate_wall(level, rng),
        Some(1) => mutate_entity(level, rng),
        Some(2) => mutate_player(level, rng),
        Some(3) => mutate_add_entity(level, rng).unwrap_or_else(|| level.clone()),
        Some(4) => mutate_remove_entity(level, rng).unwrap_or_else(|| level.clone()),
        Some(5) => mutate_exit(level, rng),
        Some(6) => mutate_gate(level, rng).unwrap_or_else(|| level.clone()),
        Some(7) => mutate_add_gate(level, rng).unwrap_or_else(|| level.clone()),
        Some(8) => mutate_remove_gate(level).unwrap_or_else(|| level.clone()),
        Some(9) => mutate_flip(level),
        _ => level.clone(),
    };

    if rng.random_bool(config.extra_wall_prob) {
        result = mutate_wall(&result, rng);
    }

    repair_gate(&mut result);
    repair_player_on_exit(&mut result, rng);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::random_level::{generate_random_solvable, RandomLevelConfig};
    use crate::ga::{crossover, CrossoverMode};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn player_on_exit(l: &Level) -> bool {
        l.player_row == l.exit_row && l.player_col == l.exit_col
    }

    fn seed_levels(gs: i32, count: u64) -> Vec<Level> {
        let config = RandomLevelConfig::for_grid_size(gs);
        (0..count)
            .filter_map(|i| generate_random_solvable(&mut StdRng::seed_from_u64(i), &config))
            .collect()
    }

    /// No operator may start the player on the exit cell.
    #[test]
    fn no_operator_puts_player_on_exit() {
        let levels = seed_levels(6, 200);
        assert!(levels.iter().all(|l| !player_on_exit(l)), "generator");
        let config = GaConfig::default();
        let mut rng = StdRng::seed_from_u64(7);
        let mut counts: Vec<(&str, usize, usize)> = Vec::new();
        let mut count = |name: &'static str, l: Level| {
            match counts.iter_mut().find(|c| c.0 == name) {
                Some(c) => { c.1 += player_on_exit(&l) as usize; c.2 += 1; }
                None => counts.push((name, player_on_exit(&l) as usize, 1)),
            }
        };
        for (i, l) in levels.iter().enumerate() {
            let other = &levels[(i * 7 + 3) % levels.len()];
            for _ in 0..20 {
                count("mutate_player", mutate_player(l, &mut rng));
                count("mutate_exit", mutate_exit(l, &mut rng));
                count("mutate_with_config", mutate_with_config(l, &mut rng, &config));
                for mode in CrossoverMode::ALL {
                    count(mode.as_str(), crossover(l, other, &mut rng, mode));
                }
            }
        }
        // A GA-like chain: 50 generations of mutation and crossover.
        let mut pop = levels.clone();
        for _ in 0..50 {
            pop = (0..pop.len())
                .map(|i| {
                    if rng.random_bool(0.2) {
                        let j = rng.random_range(0..pop.len());
                        crossover(&pop[i], &pop[j], &mut rng, CrossoverMode::ALL[i % 4])
                    } else {
                        mutate_with_config(&pop[i], &mut rng, &config)
                    }
                })
                .collect();
            for l in &pop {
                count("ga_chain", l.clone());
            }
        }
        let bad: Vec<_> = counts.iter().filter(|c| c.1 > 0).collect();
        assert!(bad.is_empty(), "player on exit (operator, count, of): {bad:?}");
    }

    #[test]
    fn add_and_remove_gate() {
        let mut rng = StdRng::seed_from_u64(1);
        let levels = seed_levels(6, 100);
        let mut n_added = 0;
        for l in &levels {
            if l.has_gate {
                assert!(mutate_add_gate(l, &mut rng).is_none());
                let out = mutate_remove_gate(l).unwrap();
                assert!(!out.has_gate);
                assert_eq!((out.gate_row, out.gate_col, out.key_row, out.key_col), (99, 99, 99, 99));
                assert!(mutate_remove_gate(&out).is_none());
            } else {
                assert!(mutate_remove_gate(l).is_none());
                let out = mutate_add_gate(l, &mut rng).unwrap();
                n_added += 1;
                assert!(out.has_gate);
                let n = out.grid_size;
                assert!(out.gate_col < n - 1, "gate on the rightmost column");
                assert_eq!(out.walls[(out.gate_col + out.gate_row * 10) as usize] & WALL_E, 0);
                let gate = (out.gate_row, out.gate_col);
                let key = (out.key_row, out.key_col);
                assert_ne!(gate, key);
                let occupied = occupied_cells(l, true);
                assert!(!occupied.contains(&gate) && !occupied.contains(&key));
            }
        }
        assert!(n_added > 20);
    }

    #[test]
    fn flip_toggles() {
        let l = &seed_levels(6, 1)[0];
        assert_eq!(mutate_flip(l).flip, !l.flip);
        assert_eq!(mutate_flip(&mutate_flip(l)).flip, l.flip);
    }

    /// From a bare level (one mummy, no extras, white), mutation alone reaches
    /// every composition the real levels have: second mummy, scorpion, 0 to 2
    /// traps, gate, red.
    #[test]
    fn mutation_reaches_every_composition() {
        let config = RandomLevelConfig {
            mummy2_prob: 0.0,
            scorpion_prob: 0.0,
            trap1_prob: 0.0,
            gate_prob: 0.0,
            flip_prob: 0.0,
            ..RandomLevelConfig::for_grid_size(6)
        };
        let mut level = generate_random_solvable(&mut StdRng::seed_from_u64(0), &config).unwrap();
        let ga = GaConfig { w_flip: 0.5, ..GaConfig::default() };
        let mut rng = StdRng::seed_from_u64(2);
        let mut seen = HashSet::new();
        for _ in 0..20_000 {
            level = mutate_with_config(&level, &mut rng, &ga);
            seen.insert((level.has_mummy2, level.has_scorpion, level.trap_count, level.has_gate, level.flip));
        }
        assert_eq!(seen.len(), 2 * 2 * 3 * 2 * 2, "seen: {seen:?}");
    }

    /// At the default weights mutation and crossover keep `flip=false` levels
    /// `flip=false`, in every crossover mode, and still reach every other
    /// composition.
    #[test]
    fn defaults_never_make_a_flip_level() {
        use crate::ga::crossover::crossover;
        use crate::ga::CrossoverMode;
        let ga = GaConfig::default();
        assert_eq!(ga.w_flip, 0.0);
        let mut rng = StdRng::seed_from_u64(4);
        let mut pop = seed_levels(6, 20);
        assert!(pop.iter().all(|l| !l.flip));
        let modes = [
            CrossoverMode::SwapEntities, CrossoverMode::Region,
            CrossoverMode::WallPatch, CrossoverMode::FeatureLevel,
        ];
        let mut seen = HashSet::new();
        for step in 0..5_000 {
            let i = step % pop.len();
            let j = (step * 7 + 3) % pop.len();
            let child = if step % 4 == 0 {
                crossover(&pop[i], &pop[j], &mut rng, modes[(step / 4) % modes.len()])
            } else {
                mutate_with_config(&pop[i], &mut rng, &ga)
            };
            assert!(!child.flip, "step {step}");
            seen.insert((child.has_mummy2, child.has_scorpion, child.trap_count, child.has_gate));
            pop[i] = child;
        }
        assert_eq!(seen.len(), 2 * 2 * 3 * 2, "seen: {seen:?}");
    }

    /// Each new weight alone selects its operator.
    #[test]
    fn dispatcher_selects_gate_and_flip_operators() {
        let zero = GaConfig {
            w_wall: 0.0, w_move_entity: 0.0, w_move_player: 0.0, w_add_entity: 0.0,
            w_remove_entity: 0.0, w_move_exit: 0.0, w_move_gate: 0.0, w_add_gate: 0.0,
            w_remove_gate: 0.0, w_flip: 0.0, extra_wall_prob: 0.0,
            ..GaConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(3);
        for l in &seed_levels(6, 50) {
            let flipped = mutate_with_config(l, &mut rng, &GaConfig { w_flip: 1.0, ..zero.clone() });
            assert_eq!(flipped.flip, !l.flip);
            let added = mutate_with_config(l, &mut rng, &GaConfig { w_add_gate: 1.0, ..zero.clone() });
            assert!(added.has_gate);
            let removed = mutate_with_config(l, &mut rng, &GaConfig { w_remove_gate: 1.0, ..zero.clone() });
            assert!(!removed.has_gate);
        }
    }
}
