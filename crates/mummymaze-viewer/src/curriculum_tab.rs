//! UI for the curriculum training tab.

use crate::adversarial_tab::draw_ga_charts;
use crate::curriculum::{
    CurriculumConfig, CurriculumState, CurriculumStatus, EvalPoint, RunningState, ValWinProb,
    ga_stats_text, val_text,
};
use crate::data::TrainingPhase;
use crate::training_tab::draw_round_vlines;
use crate::ws_client::{CurriculumPhase, WsClient};
use eframe::egui;
use egui::Ui;
use egui_plot::{HLine, Legend, Line, Plot, PlotPoints, Points};
use mummymaze::parse::Level;

/// Draw the curriculum panel. Returns a level if the user clicked one.
pub fn draw_panel(
    ui: &mut Ui,
    state: &mut CurriculumState,
    ws_client: Option<&WsClient>,
) -> Option<Level> {
    draw_controls(ui, state, ws_client);
    draw_config_window(ui, &mut state.config, &mut state.show_config);
    ui.separator();

    let mut clicked = None;
    egui::ScrollArea::vertical()
        .auto_shrink([false; 2])
        .show(ui, |ui: &mut Ui| {
            draw_win_prob_plot(ui, state);
            draw_ga_charts(ui, &state.ga_history);
            ui.separator();
            clicked = draw_levels(ui, state);
        });
    clicked
}

/// Status line, Configure / Start / Stop, and the end states.
fn draw_controls(ui: &mut Ui, state: &mut CurriculumState, ws_client: Option<&WsClient>) {
    match &state.status {
        CurriculumStatus::Idle => {
            ui.horizontal(|ui: &mut Ui| {
                if ui.button("Configure").clicked() {
                    state.show_config = !state.show_config;
                }
                let can_start = ws_client.is_some();
                let start = ui
                    .add_enabled(can_start, egui::Button::new("Start"))
                    .on_disabled_hover_text("No connection to the model server");
                if start.clicked()
                    && let Some(ws) = ws_client
                {
                    state.start(ws);
                }
                ui.label(format!("Writes to {}", state.config.checkpoint_dir));
            });
        }
        CurriculumStatus::Running(run) => {
            let run = run.clone();
            let threshold = state.threshold;
            ui.horizontal(|ui: &mut Ui| {
                match run.round {
                    Some(r) => ui.strong(format!("Round {}/{}", r + 1, run.n_rounds)),
                    None => ui.strong(format!("Setup (0/{} rounds)", run.n_rounds)),
                };
                ui.separator();
                ui.label(phase_label(run.phase));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Stop").clicked()
                        && let Some(ws) = ws_client
                    {
                        state.stop(ws);
                    }
                });
            });
            ui.horizontal(|ui: &mut Ui| draw_phase_progress(ui, &run));
            let latest = state.eval_history.last();
            if run.round.is_some() {
                ui.horizontal(|ui: &mut Ui| draw_latest_eval(ui, &run, latest, threshold));
            }
            if latest.is_some() || state.baseline.is_some() {
                ui.horizontal(|ui: &mut Ui| {
                    draw_validation(ui, latest, state.baseline.as_ref(), state.n_val_levels)
                });
            }
        }
        CurriculumStatus::Done {
            stopped,
            rounds_completed,
        } => {
            let text = if *stopped {
                format!("Curriculum run stopped after {rounds_completed} rounds")
            } else {
                format!("Curriculum run complete: {rounds_completed} rounds")
            };
            ui.horizontal(|ui: &mut Ui| {
                ui.colored_label(egui::Color32::GREEN, text);
                if ui.button("Reset").clicked() {
                    state.status = CurriculumStatus::Idle;
                }
            });
        }
        CurriculumStatus::Error(msg) => {
            let msg = msg.clone();
            ui.horizontal(|ui: &mut Ui| {
                ui.colored_label(egui::Color32::RED, format!("Error: {msg}"));
                if ui.button("Dismiss").clicked() {
                    state.status = CurriculumStatus::Idle;
                }
            });
        }
    }
}

fn phase_label(phase: Option<CurriculumPhase>) -> &'static str {
    match phase {
        None => "Loading dataset and model",
        Some(CurriculumPhase::InitialLevels) => "Making initial levels",
        Some(CurriculumPhase::Training) => "Training",
        Some(CurriculumPhase::Evaluating) => "Evaluating",
        Some(CurriculumPhase::Ga) => "GA",
    }
}

/// The second status line: what the current phase is doing.
fn draw_phase_progress(ui: &mut Ui, run: &RunningState) {
    match run.phase {
        Some(CurriculumPhase::Training) => {
            let evals = run.evals_in_round + 1;
            ui.add(
                egui::ProgressBar::new(run.evals_in_round as f32 / run.max_evals.max(1) as f32)
                    .text(format!("Eval {evals}/{} of round", run.max_evals))
                    .desired_width(140.0),
            );
            ui.separator();
            match &run.training_phase {
                TrainingPhase::Training => {
                    let frac = if run.steps_in_epoch > 0 {
                        run.step as f32 / run.steps_in_epoch as f32
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(frac)
                            .text(format!("Step {}/{}", run.step, run.steps_in_epoch))
                            .desired_width(120.0),
                    );
                    ui.separator();
                    ui.label(format!("Loss: {:.3}", run.loss));
                    ui.separator();
                    ui.label(format!("Acc: {:.3}", run.acc));
                }
                TrainingPhase::Status(text) => {
                    ui.spinner();
                    ui.label(text);
                }
            }
        }
        Some(CurriculumPhase::Ga) | Some(CurriculumPhase::InitialLevels)
            if run.ga_total_pop > 0 =>
        {
            ui.add(
                egui::ProgressBar::new(run.ga_generation as f32 / run.ga_generations.max(1) as f32)
                    .text(format!("Gen {}/{}", run.ga_generation, run.ga_generations))
                    .desired_width(120.0),
            );
            ui.separator();
            ui.label(format!("Best: {:.3}", run.ga_best_fitness));
            ui.separator();
            ui.label(format!("Avg: {:.3}", run.ga_avg_fitness));
            ui.separator();
            ui.label(format!("Solvable: {:.0}%", run.ga_solvable_rate * 100.0));
            ui.separator();
            ui.label(format!("Pop: {}", run.ga_total_pop));
        }
        Some(CurriculumPhase::Evaluating) => {
            ui.spinner();
            ui.label("Policy win probability on the round's levels and the real validation levels");
        }
        _ => {
            ui.spinner();
            ui.label(phase_label(run.phase));
        }
    }
}

/// The latest round win probabilities against the threshold, and the round's
/// data size.
fn draw_latest_eval(ui: &mut Ui, run: &RunningState, latest: Option<&EvalPoint>, threshold: f64) {
    // An evaluation of an earlier round still shows until this round's first.
    match latest {
        Some(eval) => {
            let color = if eval.round_wp >= threshold {
                egui::Color32::GREEN
            } else {
                ui.visuals().text_color()
            };
            let name = if eval.round_train_wp.is_some() {
                "Round WP (held out)"
            } else {
                "Round WP"
            };
            ui.colored_label(color, format!("{name}: {:.3}", eval.round_wp));
            ui.label(format!("/ threshold {threshold:.2}"));
            if let Some(train) = eval.round_train_wp {
                ui.weak(format!("(training levels {train:.3})"));
            }
        }
        None => {
            ui.label(format!("Threshold {threshold:.2}, no evaluation yet this run"));
        }
    }
    ui.separator();
    ui.label(format!(
        "{} round levels ({} held out), {} training states",
        run.n_round_levels, run.n_holdout, run.n_total_states
    ));
}

/// The latest validation win probability read against the baseline, the
/// starting model's before any training: the tab's goal metric.
fn draw_validation(
    ui: &mut Ui,
    latest: Option<&EvalPoint>,
    baseline: Option<&ValWinProb>,
    n_val_levels: u32,
) {
    let nonzero_hover = |val: &ValWinProb| {
        format!(
            "{:.3} leaving out the levels the policy cannot win, to compare with numbers \
             recorded before 2026-12-07",
            val.mean_nonzero
        )
    };
    if let Some(eval) = latest {
        ui.strong(format!("Val WP: {}", val_text(&eval.val, n_val_levels)))
            .on_hover_text(nonzero_hover(&eval.val));
        if let Some(baseline) = baseline {
            let delta = eval.val.mean - baseline.mean;
            let color = if delta >= 0.0 {
                egui::Color32::GREEN
            } else {
                egui::Color32::from_rgb(230, 90, 80)
            };
            ui.colored_label(color, format!("{delta:+.3} on baseline"));
        }
    }
    if let Some(baseline) = baseline {
        if latest.is_some() {
            ui.separator();
        }
        ui.label(format!("Baseline val WP: {}", val_text(baseline, n_val_levels)))
            .on_hover_text(format!(
                "The starting model, before any training. {}",
                nonzero_hover(baseline)
            ));
    }
}

/// Validation and round win probability against cumulative epoch, with the
/// validation baseline and the threshold.
fn draw_win_prob_plot(ui: &mut Ui, state: &CurriculumState) {
    if state.eval_history.is_empty() {
        return;
    }
    ui.label("Mean win probability (validation on real levels, read against its baseline, is the goal metric)");
    let series = |f: fn(&EvalPoint) -> Option<f64>| -> Vec<[f64; 2]> {
        state
            .eval_history
            .iter()
            .filter_map(|p| f(p).map(|y| [p.epoch as f64, y]))
            .collect()
    };
    let val = series(|p| Some(p.val.mean));
    let round = series(|p| Some(p.round_wp));
    // Empty when no round held levels out: the round series is then one.
    let round_train = series(|p| p.round_train_wp);
    let round_name = if round_train.is_empty() {
        "Round levels (threshold)"
    } else {
        "Round, held-out levels (threshold)"
    };
    let val_color = egui::Color32::from_rgb(80, 200, 120);
    let round_color = egui::Color32::from_rgb(70, 130, 230);
    let train_color = egui::Color32::from_rgb(150, 150, 200);

    Plot::new("curriculum_win_prob")
        .height(220.0)
        .x_axis_label("Epoch")
        .y_axis_label("Mean win prob")
        .include_y(0.0)
        .include_y(1.0)
        .legend(Legend::default())
        .show(ui, |plot_ui| {
            if let Some(baseline) = &state.baseline {
                plot_ui.hline(
                    HLine::new(baseline.mean)
                        .color(val_color)
                        .style(egui_plot::LineStyle::dashed_dense())
                        .name("Validation baseline (before training)"),
                );
            }
            plot_ui.line(
                Line::new(PlotPoints::from(val.clone()))
                    .color(val_color)
                    .width(2.0_f32)
                    .name("Validation (real levels)"),
            );
            plot_ui.points(Points::new(PlotPoints::from(val)).color(val_color).radius(2.5_f32));
            plot_ui.line(
                Line::new(PlotPoints::from(round.clone()))
                    .color(round_color)
                    .name(round_name),
            );
            plot_ui.points(Points::new(PlotPoints::from(round)).color(round_color).radius(2.0_f32));
            if !round_train.is_empty() {
                plot_ui.line(
                    Line::new(PlotPoints::from(round_train.clone()))
                        .color(train_color)
                        .style(egui_plot::LineStyle::dotted_dense())
                        .name("Round, training levels"),
                );
                plot_ui.points(
                    Points::new(PlotPoints::from(round_train))
                        .color(train_color)
                        .radius(1.5_f32),
                );
            }
            plot_ui.hline(
                HLine::new(state.threshold)
                    .color(egui::Color32::from_rgb(230, 150, 50))
                    .style(egui_plot::LineStyle::dashed_loose())
                    .name("Threshold"),
            );
            draw_round_vlines(plot_ui, &state.round_boundaries);
        });
}

/// Rounds of generated levels, and the selected round's levels. Returns the
/// clicked level.
fn draw_levels(ui: &mut Ui, state: &mut CurriculumState) -> Option<Level> {
    ui.strong("Generated levels");
    if state.rounds.is_empty() {
        ui.colored_label(egui::Color32::GRAY, "None yet");
        return None;
    }

    let mut selected = state.selected_round.unwrap_or(state.rounds.len() - 1);
    ui.horizontal(|ui: &mut Ui| {
        ui.label("Round:");
        egui::ComboBox::from_id_salt("curriculum_round_select")
            .selected_text(state.rounds[selected].label())
            .show_ui(ui, |ui| {
                for (i, r) in state.rounds.iter().enumerate() {
                    ui.selectable_value(&mut selected, i, r.summary());
                }
            });
        if let Some(stats) = &state.rounds[selected].ga_stats {
            ui.label(ga_stats_text(stats));
        }
        if let Some(path) = &state.rounds[selected].levels_path {
            ui.label(egui::RichText::new(path).weak());
        }
    });
    state.selected_round = Some(selected);

    let round = &state.rounds[selected];
    let mut clicked = None;
    egui::ScrollArea::vertical()
        .id_salt("curriculum_levels")
        .max_height(240.0)
        .show(ui, |ui: &mut Ui| {
            for (i, (level, bfs)) in round.levels.iter().zip(&round.bfs_moves).enumerate() {
                if ui.selectable_label(false, level_summary(i, level, *bfs)).clicked() {
                    clicked = Some(level.clone());
                }
            }
        });
    clicked
}

fn level_summary(i: usize, level: &Level, bfs: Option<u32>) -> String {
    let bfs = bfs.map_or("unsolvable".to_string(), |m| format!("BFS {m}"));
    let mut parts = vec![if level.has_mummy2 { "2 mummies" } else { "1 mummy" }.to_string()];
    if level.has_scorpion {
        parts.push("scorpion".into());
    }
    if level.trap_count > 0 {
        parts.push(format!("{} traps", level.trap_count));
    }
    if level.has_gate {
        parts.push("gate".into());
    }
    format!("#{i:<3} {bfs:<6}  {}", parts.join(", "))
}

/// The Configure window: every argument of `curriculum_loop`.
fn draw_config_window(ui: &mut Ui, config: &mut CurriculumConfig, show: &mut bool) {
    egui::Window::new("Curriculum Config")
        .open(show)
        .resizable(false)
        .default_width(360.0)
        .show(ui.ctx(), |ui| {
            ui.label(
                "Defaults are the loop's recommended settings: run 2's sizes and model \
                 (docs/CURRICULUM_TRAINING.md) with curriculum_loop()'s defaults for the rest.",
            );
            egui::Grid::new("curriculum_config_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Rounds:");
                    ui.add(egui::DragValue::new(&mut config.n_rounds).range(1..=10_000));
                    ui.end_row();

                    ui.label("Max epochs/round:").on_hover_text(
                        "Counts evaluations: each follows Epochs/eval epochs of training",
                    );
                    ui.add(egui::DragValue::new(&mut config.max_epochs_per_round).range(1..=1000));
                    ui.end_row();

                    ui.label("Epochs/eval:");
                    ui.add(egui::DragValue::new(&mut config.epochs_per_eval).range(1..=100));
                    ui.end_row();

                    ui.label("Win prob threshold:").on_hover_text(
                        "On the round's held-out levels, or its training levels when none are \
                         held out; reaching it ends the round",
                    );
                    ui.add(
                        egui::DragValue::new(&mut config.win_prob_threshold)
                            .range(0.0..=1.0)
                            .speed(0.01)
                            .max_decimals(3),
                    );
                    ui.end_row();

                    ui.label("Target log10 WP:")
                        .on_hover_text("GA fitness: -|log10(policy win prob) - target|");
                    ui.add(
                        egui::DragValue::new(&mut config.target_log_wp)
                            .range(-10.0..=0.0)
                            .speed(0.05)
                            .max_decimals(2),
                    );
                    ui.end_row();

                    ui.label("GA runs:");
                    ui.add(egui::DragValue::new(&mut config.n_ga_runs).range(1..=4096));
                    ui.end_row();

                    ui.label("Population per run:");
                    ui.add(egui::DragValue::new(&mut config.ga_pop_size).range(2..=4096));
                    ui.end_row();

                    ui.label("GA generations:");
                    ui.add(egui::DragValue::new(&mut config.ga_generations).range(0..=10_000));
                    ui.end_row();

                    ui.label("Random seed levels:");
                    ui.add(egui::DragValue::new(&mut config.n_random_levels).range(1..=100_000));
                    ui.end_row();

                    ui.label("GA structure weight:").on_hover_text(
                        "Weight of how far, in decades, a level's solution length and state \
                         count are from those of the real level its GA run aims at; 0 scores \
                         a level on policy win prob alone",
                    );
                    ui.add(
                        egui::DragValue::new(&mut config.ga_structure_weight)
                            .range(0.0..=f64::INFINITY)
                            .speed(0.05)
                            .max_decimals(3),
                    );
                    ui.end_row();

                    ui.label("GA carry-over:").on_hover_text(
                        "Each GA run continues from its population of the round before, with \
                         fresh random seed levels dealt in; off starts every round from the \
                         random levels alone",
                    );
                    ui.checkbox(&mut config.ga_carry_over, "");
                    ui.end_row();

                    ui.label("Holdout fraction:").on_hover_text(
                        "Share of each round's levels kept out of training until the next \
                         round, on which the threshold is checked; 0 checks it on the levels \
                         just trained on",
                    );
                    ui.add(
                        egui::DragValue::new(&mut config.holdout_frac)
                            .range(0.0..=0.9)
                            .speed(0.01)
                            .max_decimals(3),
                    );
                    ui.end_row();

                    ui.label("Real replay ratio:").on_hover_text(
                        "Real training states sampled into each epoch per GA training state; \
                         0 trains on GA levels alone",
                    );
                    ui.add(
                        egui::DragValue::new(&mut config.real_replay_ratio)
                            .range(0.0..=f64::INFINITY)
                            .speed(0.05)
                            .max_decimals(3),
                    );
                    ui.end_row();

                    ui.label("Dihedral augment:")
                        .on_hover_text("Train on each GA level's rotations and mirrors too");
                    ui.checkbox(&mut config.dihedral_augment, "");
                    ui.end_row();

                    ui.label("Batch size:");
                    ui.add(egui::DragValue::new(&mut config.batch_size).range(1..=65_536));
                    ui.end_row();

                    ui.label("Learning rate:");
                    ui.add(
                        egui::DragValue::new(&mut config.lr)
                            .range(1e-6..=1e-1)
                            .speed(1e-5)
                            .max_decimals(6),
                    );
                    ui.end_row();

                    ui.label("Weight decay:")
                        .on_hover_text("AdamW's weight decay; 0 is plain Adam");
                    ui.add(
                        egui::DragValue::new(&mut config.weight_decay)
                            .range(0.0..=f64::INFINITY)
                            .speed(1e-3)
                            .max_decimals(4),
                    );
                    ui.end_row();

                    ui.label("Seed:");
                    ui.add(egui::DragValue::new(&mut config.seed));
                    ui.end_row();

                    ui.label("Architecture:");
                    ui.text_edit_singleline(&mut config.arch);
                    ui.end_row();

                    ui.label("Hparams (JSON):");
                    ui.text_edit_singleline(&mut config.hparams);
                    ui.end_row();

                    ui.label("Start checkpoint:")
                        .on_hover_text("Empty to start from scratch on random levels");
                    ui.text_edit_singleline(&mut config.checkpoint);
                    ui.end_row();

                    ui.label("Checkpoint dir:")
                        .on_hover_text("Must not exist yet, or be empty");
                    ui.horizontal(|ui| {
                        ui.text_edit_singleline(&mut config.checkpoint_dir);
                        if ui.small_button("New").clicked() {
                            config.checkpoint_dir = crate::curriculum::fresh_checkpoint_dir();
                        }
                    });
                    ui.end_row();

                    ui.label("Wandb project:")
                        .on_hover_text("Empty for no wandb logging");
                    ui.text_edit_singleline(&mut config.wandb_project);
                    ui.end_row();
                });
            ui.separator();
            if ui.button("Reset to defaults").clicked() {
                *config = CurriculumConfig::default();
            }
        });
}
