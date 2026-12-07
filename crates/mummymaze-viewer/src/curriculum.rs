//! Curriculum training state — a display layer over the server-side loop.
//!
//! The Python WS server runs `curriculum_loop` (`src/train/curriculum_loop.py`),
//! the same function `experiments/curriculum_gs6.py` runs. This module sends
//! start/stop commands and keeps what its events report.

use crate::data::TrainingPhase;
use crate::ws_client::{CurriculumEvent, CurriculumPhase, GaStats, WsClient};
use mummymaze::event_types::TrainingEvent;
use mummymaze::parse::Level;
use mummymaze::solver;
use std::time::{SystemTime, UNIX_EPOCH};

/// `curriculum_loop`'s keyword arguments, as edited in the Configure window.
#[derive(Clone)]
pub struct CurriculumConfig {
    pub n_rounds: u32,
    pub max_epochs_per_round: u32,
    pub epochs_per_eval: u32,
    pub win_prob_threshold: f64,
    pub target_log_wp: f64,
    pub n_ga_runs: u32,
    pub ga_pop_size: u32,
    pub ga_generations: u32,
    pub n_random_levels: u32,
    pub ga_structure_weight: f64,
    pub ga_carry_over: bool,
    pub holdout_frac: f64,
    pub real_replay_ratio: f64,
    pub dihedral_augment: bool,
    pub batch_size: u32,
    pub lr: f64,
    pub weight_decay: f64,
    pub seed: u32,
    pub arch: String,
    /// JSON object text; empty for none.
    pub hparams: String,
    /// Checkpoint to start from; empty to start from scratch.
    pub checkpoint: String,
    pub checkpoint_dir: String,
    /// Empty for no wandb logging.
    pub wandb_project: String,
}

impl Default for CurriculumConfig {
    /// The loop's recommended configuration: the sizes, model and starting
    /// checkpoint of run 2's command in `docs/CURRICULUM_TRAINING.md`, with
    /// the learning rate and the level and training settings of
    /// `curriculum_loop()`'s defaults. The checkpoint directory is new for
    /// every run.
    fn default() -> Self {
        CurriculumConfig {
            n_rounds: 200,
            max_epochs_per_round: 50,
            epochs_per_eval: 1,
            win_prob_threshold: 0.75,
            target_log_wp: -0.3,
            n_ga_runs: 64,
            ga_pop_size: 16,
            ga_generations: 20,
            n_random_levels: 1024,
            ga_structure_weight: 1.0,
            ga_carry_over: true,
            holdout_frac: 0.25,
            real_replay_ratio: 1.0,
            dihedral_augment: true,
            batch_size: 2048,
            lr: 3e-4,
            weight_decay: 0.01,
            seed: 0,
            arch: "resnet-attn".into(),
            hparams: r#"{"attn_res": true, "width": 4}"#.into(),
            checkpoint: "checkpoints/resnet-attn-width4/epoch050".into(),
            checkpoint_dir: fresh_checkpoint_dir(),
            wandb_project: "mummymaze-curriculum".into(),
        }
    }
}

impl CurriculumConfig {
    /// Serialize to the `config` of a `curriculum` message. Fails if the
    /// hparams text is not a JSON object.
    pub fn to_json(&self) -> Result<serde_json::Value, String> {
        let hparams = if self.hparams.trim().is_empty() {
            serde_json::Value::Null
        } else {
            match serde_json::from_str::<serde_json::Value>(&self.hparams) {
                Ok(v @ serde_json::Value::Object(_)) => v,
                Ok(_) => return Err("hparams must be a JSON object".into()),
                Err(e) => return Err(format!("hparams is not valid JSON: {e}")),
            }
        };
        // Empty text fields mean "none": the server drops them.
        Ok(serde_json::json!({
            "n_rounds": self.n_rounds,
            "max_epochs_per_round": self.max_epochs_per_round,
            "epochs_per_eval": self.epochs_per_eval,
            "win_prob_threshold": self.win_prob_threshold,
            "target_log_wp": self.target_log_wp,
            "n_ga_runs": self.n_ga_runs,
            "ga_pop_size": self.ga_pop_size,
            "ga_generations": self.ga_generations,
            "n_random_levels": self.n_random_levels,
            "ga_structure_weight": self.ga_structure_weight,
            "ga_carry_over": self.ga_carry_over,
            "holdout_frac": self.holdout_frac,
            "real_replay_ratio": self.real_replay_ratio,
            "dihedral_augment": self.dihedral_augment,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            "arch": self.arch.trim(),
            "hparams": hparams,
            "checkpoint": self.checkpoint.trim(),
            "checkpoint_dir": self.checkpoint_dir.trim(),
            "wandb_project": self.wandb_project.trim(),
        }))
    }
}

/// A checkpoint directory named for the current UTC time, so that a run
/// started from the viewer never writes into an earlier run's directory.
pub fn fresh_checkpoint_dir() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("checkpoints/curriculum-gs6-{}", utc_timestamp(secs))
}

/// `YYYYMMDD-HHMMSS` for seconds since the Unix epoch, in UTC.
fn utc_timestamp(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil-from-days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    )
}

/// Progress of a running curriculum.
#[derive(Clone)]
pub struct RunningState {
    /// `None` until round 0 starts.
    pub round: Option<u32>,
    pub n_rounds: u32,
    /// `None` while the server loads the dataset and model.
    pub phase: Option<CurriculumPhase>,
    pub n_round_levels: u32,
    /// Of the round's levels, how many are held out of its training.
    pub n_holdout: u32,
    pub n_total_states: u64,
    // Evaluations
    /// Evaluations done in the current round, and the cap on them.
    pub evals_in_round: u32,
    pub max_evals: u32,
    // Training, from training events
    pub step: u32,
    pub steps_in_epoch: u32,
    pub loss: f64,
    pub acc: f64,
    pub training_phase: TrainingPhase,
    // GA
    pub ga_generation: u32,
    pub ga_generations: u32,
    pub ga_best_fitness: f64,
    pub ga_avg_fitness: f64,
    pub ga_solvable_rate: f64,
    pub ga_total_pop: u32,
}

impl RunningState {
    /// A run just started with `config`, before any event.
    fn new(config: &CurriculumConfig) -> Self {
        RunningState {
            round: None,
            n_rounds: config.n_rounds,
            phase: None,
            n_round_levels: 0,
            n_holdout: 0,
            n_total_states: 0,
            evals_in_round: 0,
            max_evals: config.max_epochs_per_round,
            step: 0,
            steps_in_epoch: 0,
            loss: 0.0,
            acc: 0.0,
            training_phase: TrainingPhase::Status("Loading dataset...".into()),
            ga_generation: 0,
            ga_generations: config.ga_generations,
            ga_best_fitness: 0.0,
            ga_avg_fitness: 0.0,
            ga_solvable_rate: 0.0,
            ga_total_pop: 0,
        }
    }
}

#[derive(Default)]
pub enum CurriculumStatus {
    #[default]
    Idle,
    Running(RunningState),
    Done {
        stopped: bool,
        rounds_completed: u32,
    },
    Error(String),
}

/// Mean policy win prob on the real validation levels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValWinProb {
    /// Counting a level the policy cannot win as 0: the goal metric.
    pub mean: f64,
    /// Leaving such levels out, to compare with numbers recorded before
    /// 2026-12-07.
    pub mean_nonzero: f64,
    /// Levels the policy cannot win.
    pub n_zero: u32,
}

/// One evaluation: the points of the win-probability plot.
#[derive(Clone, Debug)]
pub struct EvalPoint {
    /// Cumulative epochs trained this run.
    pub epoch: u32,
    /// The threshold metric: on the round's held-out levels, or on its
    /// training levels when none are held out.
    pub round_wp: f64,
    /// On the round's training levels; `None` when none are held out, as it
    /// is then `round_wp`.
    pub round_train_wp: Option<f64>,
    pub val: ValWinProb,
}

/// The levels a GA made: the initial levels, or those made at a round's end.
pub struct GeneratedRound {
    /// `None` for the initial levels.
    pub round: Option<u32>,
    pub levels: Vec<Level>,
    /// BFS solution length of each level.
    pub bfs_moves: Vec<Option<u32>>,
    pub levels_path: Option<String>,
    /// Median solution length and state count; `None` for random levels.
    pub ga_stats: Option<GaStats>,
}

impl GeneratedRound {
    pub fn label(&self) -> String {
        match self.round {
            None => "Initial".into(),
            Some(r) => format!("Round {r}"),
        }
    }

    /// The label, level count and GA medians, for the round picker.
    pub fn summary(&self) -> String {
        let mut text = format!("{} ({} levels", self.label(), self.levels.len());
        if let Some(stats) = &self.ga_stats {
            text.push_str(&format!(", {}", ga_stats_text(stats)));
        }
        text.push(')');
        text
    }
}

/// "median 12 moves, 80 states"
pub fn ga_stats_text(stats: &GaStats) -> String {
    format!(
        "median {} moves, {} states",
        stats.bfs_moves_median, stats.n_states_median
    )
}

/// "0.810 (8 of 176 unwinnable)"; the total is left out while unknown (0).
pub fn val_text(val: &ValWinProb, n_val_levels: u32) -> String {
    if n_val_levels > 0 {
        format!("{:.3} ({} of {n_val_levels} unwinnable)", val.mean, val.n_zero)
    } else {
        format!("{:.3} ({} unwinnable)", val.mean, val.n_zero)
    }
}

pub struct CurriculumState {
    pub config: CurriculumConfig,
    pub show_config: bool,
    pub status: CurriculumStatus,
    /// The threshold of the running (or last) run, for the plot.
    pub threshold: f64,
    /// The starting model on the validation levels, before any training:
    /// what every later validation number is read against.
    pub baseline: Option<ValWinProb>,
    /// Number of real validation levels; 0 until the run reports it.
    pub n_val_levels: u32,
    pub eval_history: Vec<EvalPoint>,
    /// Cumulative epoch at which each round started, for the plot.
    pub round_boundaries: Vec<usize>,
    /// (generation, best, avg) of the current GA.
    pub ga_history: Vec<(u32, f64, f64)>,
    pub rounds: Vec<GeneratedRound>,
    pub selected_round: Option<usize>,
    /// Lines for the Logs tab, drained by `take_logs`.
    logs: Vec<String>,
    epochs_done: u32,
}

impl CurriculumState {
    pub fn new() -> Self {
        CurriculumState {
            config: CurriculumConfig::default(),
            show_config: false,
            status: CurriculumStatus::Idle,
            threshold: 0.0,
            baseline: None,
            n_val_levels: 0,
            eval_history: Vec::new(),
            round_boundaries: Vec::new(),
            ga_history: Vec::new(),
            rounds: Vec::new(),
            selected_round: None,
            logs: Vec::new(),
            epochs_done: 0,
        }
    }

    /// Send the start command, clearing the previous run's data.
    pub fn start(&mut self, ws: &WsClient) {
        let config = match self.config.to_json() {
            Ok(c) => c,
            Err(e) => {
                self.status = CurriculumStatus::Error(e);
                return;
            }
        };
        self.baseline = None;
        self.n_val_levels = 0;
        self.eval_history.clear();
        self.round_boundaries.clear();
        self.ga_history.clear();
        self.rounds.clear();
        self.selected_round = None;
        self.epochs_done = 0;
        self.threshold = self.config.win_prob_threshold;

        match ws.send_curriculum(&config) {
            Ok(()) => {
                self.logs.push(format!(
                    "Curriculum run started, writing to {}",
                    self.config.checkpoint_dir
                ));
                self.status = CurriculumStatus::Running(RunningState::new(&self.config));
                // The next run gets a directory of its own.
                self.config.checkpoint_dir = fresh_checkpoint_dir();
            }
            Err(e) => {
                self.status = CurriculumStatus::Error(format!("Failed to start: {e}"));
            }
        }
    }

    pub fn stop(&mut self, ws: &WsClient) {
        let _ = ws.send_stop_curriculum();
    }

    /// The server connection closed: the server stops a run whose client
    /// disconnects, so a running run is over.
    pub fn connection_lost(&mut self) {
        if self.is_running() {
            let msg = "Lost the connection to the model server, which stops the run";
            self.logs.push(format!("Curriculum: {msg}"));
            self.status = CurriculumStatus::Error(msg.into());
        }
    }

    pub fn is_running(&self) -> bool {
        matches!(self.status, CurriculumStatus::Running(_))
    }

    /// Log lines since the last call, for the Logs tab.
    pub fn take_logs(&mut self) -> Vec<String> {
        std::mem::take(&mut self.logs)
    }

    /// Handle curriculum events. Returns true if any were processed.
    pub fn handle_events(&mut self, events: Vec<CurriculumEvent>) -> bool {
        if !self.is_running() || events.is_empty() {
            return false;
        }
        for event in events {
            self.handle_event(event);
        }
        true
    }

    fn handle_event(&mut self, event: CurriculumEvent) {
        match event {
            CurriculumEvent::Phase { phase, .. } => {
                if let CurriculumStatus::Running(run) = &mut self.status {
                    run.phase = Some(phase);
                    if phase == CurriculumPhase::Training {
                        run.training_phase = TrainingPhase::Status("Starting epoch...".into());
                    }
                }
            }
            CurriculumEvent::GaGeneration {
                generation,
                generations,
                best_fitness,
                avg_fitness,
                solvable_rate,
                total_pop,
                ..
            } => {
                if generation == 0 {
                    self.ga_history.clear();
                }
                self.ga_history.push((generation, best_fitness, avg_fitness));
                if let CurriculumStatus::Running(run) = &mut self.status {
                    run.ga_generation = generation;
                    run.ga_generations = generations;
                    run.ga_best_fitness = best_fitness;
                    run.ga_avg_fitness = avg_fitness;
                    run.ga_solvable_rate = solvable_rate;
                    run.ga_total_pop = total_pop;
                }
            }
            CurriculumEvent::InitialLevels {
                source,
                levels,
                levels_path,
                n_val_levels,
                n_holdout,
                ga_stats,
            } => {
                self.n_val_levels = n_val_levels;
                self.logs.push(format!(
                    "Curriculum: {} initial levels ({source}{}), {n_holdout} held out; \
                     validating on {n_val_levels} real levels",
                    levels.len(),
                    ga_stats.map_or(String::new(), |s| format!(", {}", ga_stats_text(&s)))
                ));
                self.push_round(None, &levels, levels_path, ga_stats);
            }
            CurriculumEvent::Baseline {
                val_mean_win_prob,
                val_mean_win_prob_nonzero,
                n_val_zero,
            } => {
                let val = ValWinProb {
                    mean: val_mean_win_prob,
                    mean_nonzero: val_mean_win_prob_nonzero,
                    n_zero: n_val_zero,
                };
                self.logs.push(format!(
                    "Curriculum baseline, before training: val {}",
                    val_text(&val, self.n_val_levels)
                ));
                self.baseline = Some(val);
            }
            CurriculumEvent::RoundStart {
                round,
                n_rounds,
                n_round_levels,
                n_holdout,
                n_total_states,
            } => {
                self.round_boundaries.push(self.epochs_done as usize);
                if let CurriculumStatus::Running(run) = &mut self.status {
                    run.round = Some(round);
                    run.n_rounds = n_rounds;
                    run.n_round_levels = n_round_levels;
                    run.n_holdout = n_holdout;
                    run.n_total_states = n_total_states;
                    run.evals_in_round = 0;
                }
                self.logs.push(format!(
                    "Curriculum round {round}/{}: {n_round_levels} new levels ({n_holdout} held out), \
                     {n_total_states} training states",
                    n_rounds.saturating_sub(1)
                ));
            }
            CurriculumEvent::Eval {
                epoch_in_round,
                epoch,
                round_mean_win_prob,
                round_train_win_prob,
                val_mean_win_prob,
                val_mean_win_prob_nonzero,
                n_val_zero,
                win_prob_threshold,
                ..
            } => {
                self.epochs_done = epoch;
                self.threshold = win_prob_threshold;
                let held_out = match &self.status {
                    CurriculumStatus::Running(run) => run.n_holdout > 0,
                    _ => true,
                };
                self.eval_history.push(EvalPoint {
                    epoch,
                    round_wp: round_mean_win_prob,
                    round_train_wp: held_out.then_some(round_train_win_prob),
                    val: ValWinProb {
                        mean: val_mean_win_prob,
                        mean_nonzero: val_mean_win_prob_nonzero,
                        n_zero: n_val_zero,
                    },
                });
                if let CurriculumStatus::Running(run) = &mut self.status {
                    run.evals_in_round = epoch_in_round + 1;
                }
            }
            CurriculumEvent::RoundEnd {
                round,
                levels,
                levels_path,
                timings,
                threshold_reached,
                epochs_in_round,
                ga_stats,
            } => {
                let timing: Vec<String> = timings
                    .iter()
                    .filter(|(_, v)| **v > 0.0)
                    .map(|(k, v)| format!("{k}={v:.1}s"))
                    .collect();
                self.logs.push(format!(
                    "Curriculum round {round} done after {epochs_in_round} evals ({}), {} GA levels{}. {}",
                    if threshold_reached { "threshold reached" } else { "epoch cap" },
                    levels.len(),
                    ga_stats.map_or(String::new(), |s| format!(" ({})", ga_stats_text(&s))),
                    timing.join(" | ")
                ));
                if !levels.is_empty() {
                    self.push_round(Some(round), &levels, levels_path, ga_stats);
                }
            }
            CurriculumEvent::Done {
                stopped,
                rounds_completed,
            } => {
                self.logs.push(format!(
                    "Curriculum run {} after {rounds_completed} rounds",
                    if stopped { "stopped" } else { "complete" }
                ));
                self.status = CurriculumStatus::Done {
                    stopped,
                    rounds_completed,
                };
            }
            CurriculumEvent::Error { message } => {
                self.logs.push(format!("Curriculum error: {message}"));
                self.status = CurriculumStatus::Error(message);
            }
        }
    }

    /// Keep a GA's levels, and select them if the user is following the latest.
    fn push_round(
        &mut self,
        round: Option<u32>,
        levels: &[String],
        levels_path: Option<String>,
        ga_stats: Option<GaStats>,
    ) {
        let parsed: Vec<Level> = levels
            .iter()
            .filter_map(|s| serde_json::from_str(s).ok())
            .collect();
        if parsed.len() != levels.len() {
            self.logs.push(format!(
                "Curriculum: {} of {} levels failed to parse",
                levels.len() - parsed.len(),
                levels.len()
            ));
        }
        let follow = match self.selected_round {
            None => true,
            Some(i) => i + 1 == self.rounds.len(),
        };
        let bfs_moves = parsed.iter().map(|l| solver::solve(l).moves).collect();
        self.rounds.push(GeneratedRound {
            round,
            levels: parsed,
            bfs_moves,
            levels_path,
            ga_stats,
        });
        if follow {
            self.selected_round = Some(self.rounds.len() - 1);
        }
    }

    /// Handle the training events of a run's epochs. Returns true if any were
    /// processed. They are the Training tab's events: the server sends one
    /// stream, and only the tab with a run going takes them.
    pub fn handle_training_events(&mut self, events: &[TrainingEvent]) -> bool {
        let CurriculumStatus::Running(run) = &mut self.status else {
            return false;
        };
        if events.is_empty() {
            return false;
        }
        for event in events {
            match event {
                TrainingEvent::EpochStart { steps_in_epoch, .. } => {
                    run.steps_in_epoch = *steps_in_epoch;
                    run.step = 0;
                }
                TrainingEvent::Batch {
                    epoch_step,
                    loss,
                    acc,
                    ..
                } => {
                    run.step = *epoch_step;
                    run.loss = *loss;
                    run.acc = *acc;
                    run.training_phase = TrainingPhase::Training;
                }
                TrainingEvent::Status(text) => {
                    run.training_phase = TrainingPhase::Status(text.clone());
                }
                TrainingEvent::Log(msg) => self.logs.push(msg.clone()),
                _ => {}
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ws_client::ServerEvent;
    use crate::ws_client::tests::{SERVER_MESSAGES, assert_close, dispatch};

    #[test]
    fn utc_timestamp_formats_known_instants() {
        assert_eq!(utc_timestamp(0), "19700101-000000");
        // 2000-02-29 (a leap day in a century leap year) 12:34:56 UTC
        assert_eq!(utc_timestamp(951_827_696), "20000229-123456");
        assert_eq!(utc_timestamp(1_796_601_599), "20261206-235959");
    }

    #[test]
    fn default_config_is_recommended_in_a_new_directory() {
        let c = CurriculumConfig::default();
        assert!(c.checkpoint_dir.starts_with("checkpoints/curriculum-gs6-20"));
        assert_ne!(c.checkpoint_dir, "checkpoints/resnet-attn-width4");
        assert_ne!(c.checkpoint_dir, "checkpoints/curriculum-gs6-run2");
        let json = c.to_json().unwrap();
        // Run 2's sizes and model.
        assert_eq!(json["hparams"]["width"], 4);
        assert_eq!(json["hparams"]["attn_res"], true);
        assert_eq!(json["n_ga_runs"], 64);
        assert_eq!(json["batch_size"], 2048);
        // `curriculum_loop()`'s defaults for the rest, under its keyword names.
        assert_eq!(json["lr"], 3e-4);
        assert_eq!(json["ga_structure_weight"], 1.0);
        assert_eq!(json["ga_carry_over"], true);
        assert_eq!(json["holdout_frac"], 0.25);
        assert_eq!(json["real_replay_ratio"], 1.0);
        assert_eq!(json["dihedral_augment"], true);
        assert_eq!(json["weight_decay"], 0.01);
    }

    #[test]
    fn settings_turned_off_are_sent_as_set() {
        let c = CurriculumConfig {
            ga_structure_weight: 0.0,
            ga_carry_over: false,
            holdout_frac: 0.0,
            real_replay_ratio: 0.0,
            dihedral_augment: false,
            weight_decay: 0.0,
            ..CurriculumConfig::default()
        };
        let json = c.to_json().unwrap();
        for key in ["ga_structure_weight", "holdout_frac", "real_replay_ratio", "weight_decay"] {
            assert_eq!(json[key], 0.0, "{key}");
        }
        assert_eq!(json["ga_carry_over"], false);
        assert_eq!(json["dihedral_augment"], false);
    }

    /// A running tab's state after the captured messages `lines` of
    /// `SERVER_MESSAGES`.
    fn replay(lines: std::ops::Range<usize>) -> CurriculumState {
        let mut state = CurriculumState::new();
        state.status = CurriculumStatus::Running(RunningState::new(&state.config));
        let events: Vec<CurriculumEvent> = SERVER_MESSAGES
            .lines()
            .skip(lines.start)
            .take(lines.len())
            .map(|line| match dispatch(line) {
                Some(ServerEvent::Curriculum(ev)) => ev,
                other => panic!("{other:?}"),
            })
            .collect();
        assert!(state.handle_events(events));
        state
    }

    #[test]
    fn a_runs_events_fill_the_tab() {
        // The first 17 messages are one run from scratch, through its `done`.
        let mut state = replay(0..17);

        assert!(matches!(
            state.status,
            CurriculumStatus::Done { stopped: false, rounds_completed: 2 }
        ));
        assert_eq!(state.n_val_levels, 176);
        let baseline = state.baseline.unwrap();
        assert_close(baseline.mean, 0.024680767270597478);
        assert_close(baseline.mean_nonzero, 0.02585604190253069);
        assert_eq!(baseline.n_zero, 8);
        let epochs: Vec<u32> = state.eval_history.iter().map(|p| p.epoch).collect();
        assert_eq!(epochs, [1, 2]);
        // Both rounds held levels out, so both round series have points.
        let first = &state.eval_history[0];
        assert_close(first.round_wp, 0.6590000288367354);
        assert_close(first.round_train_wp.unwrap(), 0.168418060019391);
        assert_close(first.val.mean, 0.030633293490079986);
        assert_eq!(first.val.n_zero, 8);
        assert_close(state.eval_history[1].round_train_wp.unwrap(), 0.031855266068353164);
        assert_eq!(state.threshold, 0.8);
        assert_eq!(state.round_boundaries, [0, 1]);
        assert_eq!(state.ga_history.len(), 2);
        // The initial levels and round 0's; the last round makes none.
        let labels: Vec<String> = state.rounds.iter().map(|r| r.label()).collect();
        assert_eq!(labels, ["Initial", "Round 0"]);
        assert_eq!(state.rounds[0].ga_stats, None);
        assert_eq!(state.rounds[1].summary(), "Round 0 (1 levels, median 5 moves, 39 states)");
        assert_eq!(state.rounds[1].levels.len(), 1);
        assert_eq!(state.rounds[1].bfs_moves.len(), 1);
        assert_eq!(state.selected_round, Some(1));
        let logs = state.take_logs();
        assert!(logs.iter().any(|l| l.contains("baseline") && l.contains("8 of 176 unwinnable")));
        assert!(logs.iter().any(|l| l.contains("round 0 done") && l.contains("median 5 moves")));
        assert!(state.take_logs().is_empty());
    }

    #[test]
    fn a_resumed_runs_initial_ga_fills_the_tab() {
        // Messages 17 to 22: a run from a checkpoint, stopped after its baseline.
        let state = replay(17..23);
        assert!(matches!(
            state.status,
            CurriculumStatus::Done { stopped: true, rounds_completed: 0 }
        ));
        assert_eq!(state.baseline.map(|b| b.n_zero), Some(8));
        assert!(state.eval_history.is_empty());
        assert_eq!(state.rounds.len(), 1);
        assert_eq!(state.rounds[0].summary(), "Initial (1 levels, median 6 moves, 39 states)");
    }

    #[test]
    fn a_round_with_nothing_held_out_has_one_round_series() {
        let mut state = CurriculumState::new();
        state.status = CurriculumStatus::Running(RunningState::new(&state.config));
        let eval = |epoch| CurriculumEvent::Eval {
            round: 0,
            epoch_in_round: epoch - 1,
            epoch,
            round_mean_win_prob: 0.5,
            round_train_win_prob: 0.5,
            val_mean_win_prob: 0.7,
            val_mean_win_prob_nonzero: 0.75,
            n_val_zero: 3,
            win_prob_threshold: 0.8,
        };
        let start = |n_holdout| CurriculumEvent::RoundStart {
            round: 0,
            n_rounds: 2,
            n_round_levels: 4,
            n_holdout,
            n_total_states: 100,
        };
        state.handle_events(vec![start(0), eval(1), start(1), eval(2)]);
        let train: Vec<Option<f64>> = state.eval_history.iter().map(|p| p.round_train_wp).collect();
        assert_eq!(train, [None, Some(0.5)]);
    }

    #[test]
    fn bad_hparams_are_refused_before_sending() {
        let mut c = CurriculumConfig {
            hparams: "{width: 4}".into(),
            ..CurriculumConfig::default()
        };
        assert!(c.to_json().is_err());
        c.hparams = "[4]".into();
        assert!(c.to_json().is_err());
        c.hparams = "  ".into();
        assert!(c.to_json().unwrap()["hparams"].is_null());
    }
}
