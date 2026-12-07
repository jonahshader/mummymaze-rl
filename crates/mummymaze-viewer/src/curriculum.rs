//! Curriculum training state — a display layer over the server-side loop.
//!
//! The Python WS server runs `curriculum_loop` (`src/train/curriculum_loop.py`),
//! the same function `experiments/curriculum_gs6.py` runs. This module sends
//! start/stop commands and keeps what its events report.

use crate::data::TrainingPhase;
use crate::ws_client::{CurriculumEvent, CurriculumPhase, WsClient};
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
    pub n_total_states: u64,
    // Evaluations
    /// Evaluations done in the current round, and the cap on them.
    pub evals_in_round: u32,
    pub max_evals: u32,
    pub last_round_wp: Option<f64>,
    pub last_val_wp: Option<f64>,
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
            n_total_states: 0,
            evals_in_round: 0,
            max_evals: config.max_epochs_per_round,
            last_round_wp: None,
            last_val_wp: None,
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

/// One evaluation: the points of the win-probability plot.
pub struct EvalPoint {
    /// Cumulative epochs trained this run.
    pub epoch: u32,
    pub round_wp: f64,
    pub val_wp: f64,
}

/// The levels a GA made: the initial levels, or those made at a round's end.
pub struct GeneratedRound {
    /// `None` for the initial levels.
    pub round: Option<u32>,
    pub levels: Vec<Level>,
    /// BFS solution length of each level.
    pub bfs_moves: Vec<Option<u32>>,
    pub levels_path: Option<String>,
}

impl GeneratedRound {
    pub fn label(&self) -> String {
        match self.round {
            None => "Initial".into(),
            Some(r) => format!("Round {r}"),
        }
    }
}

pub struct CurriculumState {
    pub config: CurriculumConfig,
    pub show_config: bool,
    pub status: CurriculumStatus,
    /// The threshold of the running (or last) run, for the plot.
    pub threshold: f64,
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
            } => {
                self.logs.push(format!(
                    "Curriculum: {} initial levels ({source}); validating on {n_val_levels} real levels",
                    levels.len()
                ));
                self.push_round(None, &levels, levels_path);
            }
            CurriculumEvent::RoundStart {
                round,
                n_rounds,
                n_round_levels,
                n_total_states,
            } => {
                self.round_boundaries.push(self.epochs_done as usize);
                if let CurriculumStatus::Running(run) = &mut self.status {
                    run.round = Some(round);
                    run.n_rounds = n_rounds;
                    run.n_round_levels = n_round_levels;
                    run.n_total_states = n_total_states;
                    run.evals_in_round = 0;
                }
                self.logs.push(format!(
                    "Curriculum round {round}/{}: {n_round_levels} new levels, {n_total_states} training states",
                    n_rounds.saturating_sub(1)
                ));
            }
            CurriculumEvent::Eval {
                epoch_in_round,
                epoch,
                round_mean_win_prob,
                val_mean_win_prob,
                win_prob_threshold,
                ..
            } => {
                self.epochs_done = epoch;
                self.threshold = win_prob_threshold;
                self.eval_history.push(EvalPoint {
                    epoch,
                    round_wp: round_mean_win_prob,
                    val_wp: val_mean_win_prob,
                });
                if let CurriculumStatus::Running(run) = &mut self.status {
                    run.evals_in_round = epoch_in_round + 1;
                    run.last_round_wp = Some(round_mean_win_prob);
                    run.last_val_wp = Some(val_mean_win_prob);
                }
            }
            CurriculumEvent::RoundEnd {
                round,
                levels,
                levels_path,
                timings,
                threshold_reached,
                epochs_in_round,
            } => {
                let timing: Vec<String> = timings
                    .iter()
                    .filter(|(_, v)| **v > 0.0)
                    .map(|(k, v)| format!("{k}={v:.1}s"))
                    .collect();
                self.logs.push(format!(
                    "Curriculum round {round} done after {epochs_in_round} evals ({}), {} GA levels. {}",
                    if threshold_reached { "threshold reached" } else { "epoch cap" },
                    levels.len(),
                    timing.join(" | ")
                ));
                if !levels.is_empty() {
                    self.push_round(Some(round), &levels, levels_path);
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
    fn push_round(&mut self, round: Option<u32>, levels: &[String], levels_path: Option<String>) {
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

    #[test]
    fn a_runs_events_fill_the_tab() {
        use crate::ws_client::{ServerEvent, tests::{SERVER_MESSAGES, dispatch}};
        let mut state = CurriculumState::new();
        state.status = CurriculumStatus::Running(RunningState::new(&state.config));
        // The first 11 messages are one run from scratch, through its `done`.
        let events: Vec<CurriculumEvent> = SERVER_MESSAGES
            .lines()
            .take(11)
            .map(|line| match dispatch(line) {
                Some(ServerEvent::Curriculum(ev)) => ev,
                other => panic!("{other:?}"),
            })
            .collect();
        assert!(state.handle_events(events));

        assert!(matches!(
            state.status,
            CurriculumStatus::Done { stopped: false, rounds_completed: 2 }
        ));
        assert_eq!(state.eval_history.len(), 1);
        assert_eq!(state.eval_history[0].epoch, 1);
        assert_eq!(state.threshold, 0.8);
        assert_eq!(state.round_boundaries, [0]);
        assert_eq!(state.ga_history.len(), 1);
        // The initial levels and round 0's; the last round makes none.
        let labels: Vec<String> = state.rounds.iter().map(|r| r.label()).collect();
        assert_eq!(labels, ["Initial", "Round 0"]);
        assert_eq!(state.rounds[1].levels.len(), 1);
        assert_eq!(state.rounds[1].bfs_moves.len(), 1);
        assert_eq!(state.selected_round, Some(1));
        assert!(!state.take_logs().is_empty());
        assert!(state.take_logs().is_empty());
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
