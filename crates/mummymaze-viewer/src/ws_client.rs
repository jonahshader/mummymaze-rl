//! WebSocket client for communicating with the Python model server.
//!
//! Connects to `ws://host:port` and provides a synchronous API that
//! matches the viewer's egui polling model. A single IO thread owns
//! the socket and handles both reads and writes (via a channel).

use mummymaze::event_types::{self, RawTrainingEvent, TrainingEvent};
use mummymaze::game::State;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tungstenite::protocol::Message;
use tungstenite::stream::MaybeTlsStream;
use tungstenite::WebSocket;

type WsStream = WebSocket<MaybeTlsStream<std::net::TcpStream>>;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Server event received from the WebSocket.
#[derive(Debug)]
pub enum ServerEvent {
    Training(TrainingEvent),
    Adversarial(AdversarialEvent),
    Curriculum(CurriculumEvent),
    Ga(GaEvent),
    Evaluate(EvalResult),
    Error(String),
}

/// GA level generation progress event.
#[derive(Debug)]
pub enum GaEvent {
    Status(String),
    Generation {
        generation: u32,
        best_fitness: f64,
        avg_fitness: f64,
        #[allow(dead_code)]
        solvable_rate: f64,
        #[allow(dead_code)]
        pop_size: u32,
        best_bfs_moves: u32,
        best_n_states: u32,
        best_win_prob: f64,
        best_level: Option<mummymaze::parse::Level>,
    },
    Done,
    Error(String),
}

/// Adversarial loop progress event.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum AdversarialEvent {
    RoundStart {
        round: u32,
        n_rounds: u32,
    },
    GaGeneration {
        round: u32,
        grid_size: u32,
        generation: u32,
        best_fitness: f64,
        avg_fitness: f64,
        solvable_rate: f64,
        pop_size: u32,
    },
    ArchiveUpdate {
        round: u32,
        grid_size: u32,
        n_levels: u32,
        occupancy: u32,
        total_cells: u32,
        time: f64,
        #[serde(default)]
        bfs_bins: Option<usize>,
        #[serde(default)]
        states_bins: Option<usize>,
        #[serde(default)]
        bfs_range: Option<(usize, usize)>,
        #[serde(default)]
        states_range: Option<(usize, usize)>,
        #[serde(default)]
        target_log_wp: Option<f64>,
        #[serde(default)]
        cells: Option<Vec<Option<ArchiveCellJson>>>,
    },
    RoundEnd {
        round: u32,
        time: f64,
        ga_levels: u32,
    },
    Done {
        total_ga_levels: u32,
    },
    #[serde(skip)]
    Training(TrainingEvent),
}

/// Curriculum loop progress event: `curriculum_loop`'s `on_event` dicts, as
/// listed in the module docstring of `src/train/curriculum_loop.py`, plus the
/// server's `error`. `round` is `None` before round 0 (the initial levels).
/// Levels are `Level` JSON strings, parsed by the receiver. A mean win prob
/// counts a level the policy cannot win as 0; the `*_nonzero` means leave
/// such levels out, to compare with numbers recorded before 2026-12-07.
/// Fields the server adds later are ignored.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum CurriculumEvent {
    Phase {
        #[allow(dead_code)]
        round: Option<u32>,
        phase: CurriculumPhase,
    },
    GaGeneration {
        #[allow(dead_code)]
        round: Option<u32>,
        generation: u32,
        generations: u32,
        best_fitness: f64,
        avg_fitness: f64,
        solvable_rate: f64,
        total_pop: u32,
    },
    InitialLevels {
        source: String,
        levels: Vec<String>,
        levels_path: Option<String>,
        n_val_levels: u32,
        /// Of `levels`, how many are held out of training until round 0 ends.
        n_holdout: u32,
        /// `None` for random levels.
        ga_stats: Option<GaStats>,
    },
    /// The starting model on the validation levels, before any training:
    /// once, after `initial_levels` and before round 0.
    Baseline {
        val_mean_win_prob: f64,
        val_mean_win_prob_nonzero: f64,
        n_val_zero: u32,
    },
    RoundStart {
        round: u32,
        n_rounds: u32,
        n_round_levels: u32,
        /// Of the round's levels, how many are held out of its training.
        n_holdout: u32,
        n_total_states: u64,
    },
    Eval {
        #[allow(dead_code)]
        round: u32,
        epoch_in_round: u32,
        epoch: u32,
        /// The threshold metric: on the round's held-out levels, or on its
        /// training levels when none are held out.
        round_mean_win_prob: f64,
        /// On the round's training levels.
        round_train_win_prob: f64,
        val_mean_win_prob: f64,
        val_mean_win_prob_nonzero: f64,
        n_val_zero: u32,
        win_prob_threshold: f64,
    },
    RoundEnd {
        round: u32,
        levels: Vec<String>,
        levels_path: Option<String>,
        timings: BTreeMap<String, f64>,
        threshold_reached: bool,
        epochs_in_round: u32,
        /// `None` on the last round, which runs no GA.
        ga_stats: Option<GaStats>,
    },
    Done {
        stopped: bool,
        rounds_completed: u32,
    },
    Error {
        message: String,
    },
}

/// The medians of the levels a curriculum GA returned.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct GaStats {
    /// BFS solution length.
    pub bfs_moves_median: f64,
    pub n_states_median: f64,
}

/// What a curriculum run is doing, from its `phase` events.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurriculumPhase {
    InitialLevels,
    Training,
    Evaluating,
    Ga,
}

/// A single archive cell as received from JSON (WS event or file).
#[derive(Debug, Clone, Deserialize)]
pub struct ArchiveCellJson {
    pub level_json: String,
    pub bfs_moves: u32,
    pub n_states: usize,
    pub log_policy_win_prob: f64,
    pub fitness: f64,
}

/// Result from an evaluate request: per-state action probabilities.
#[derive(Debug)]
pub struct EvalResult {
    pub probs_by_state: HashMap<State, [f32; 5]>,
}

// ---------------------------------------------------------------------------
// Raw JSON deserialization types
// ---------------------------------------------------------------------------

/// Top-level WebSocket message from server.
#[derive(Debug, Deserialize)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
enum RawServerMessage {
    EvaluateResult {
        #[allow(dead_code)]
        request_id: Option<String>,
        states: Vec<RawStateProbs>,
    },
    TrainingEvent {
        event: serde_json::Value,
    },
    AdversarialEvent {
        event: serde_json::Value,
    },
    CurriculumEvent {
        event: serde_json::Value,
    },
    GaEvent {
        event: serde_json::Value,
    },
    Error {
        #[allow(dead_code)]
        request_id: Option<String>,
        message: String,
    },
    ReloadResult {
        #[allow(dead_code)]
        request_id: Option<String>,
        #[allow(dead_code)]
        status: String,
    },
    CheckpointsList {
        #[allow(dead_code)]
        request_id: Option<String>,
        checkpoints: Vec<String>,
    },
}

#[derive(Debug, Deserialize)]
struct RawStateProbs {
    state: Vec<i32>,
    probs: Vec<f32>,
}

// ---------------------------------------------------------------------------
// WsClient
// ---------------------------------------------------------------------------

/// WebSocket client for the Python model server.
pub struct WsClient {
    /// Channel to send outgoing messages to the IO thread.
    write_tx: Sender<String>,
    /// Register a oneshot for the next evaluate result.
    eval_register_tx: Mutex<Sender<Sender<Result<EvalResult, String>>>>,
    /// Register a oneshot for the next list_checkpoints result.
    checkpoints_register_tx: Mutex<Sender<Sender<Result<Vec<String>, String>>>>,
    /// Streaming events channel.
    event_rx: Mutex<Receiver<ServerEvent>>,
    /// Connection status.
    connected: Arc<AtomicBool>,
}

impl WsClient {
    /// Connect to the WebSocket server.
    pub fn connect(url: &str) -> Result<Self, String> {
        let (ws, _response) =
            tungstenite::connect(url).map_err(|e| format!("connect failed: {e}"))?;

        // Channels
        let (write_tx, write_rx) = mpsc::channel::<String>();
        let (event_tx, event_rx) = mpsc::channel::<ServerEvent>();
        let (eval_register_tx, eval_register_rx) =
            mpsc::channel::<Sender<Result<EvalResult, String>>>();
        let (ckpt_register_tx, ckpt_register_rx) =
            mpsc::channel::<Sender<Result<Vec<String>, String>>>();

        let connected = Arc::new(AtomicBool::new(true));
        let connected_clone = connected.clone();

        // Spawn IO thread — owns the socket, handles reads and writes
        std::thread::Builder::new()
            .name("ws-io".into())
            .spawn(move || {
                io_loop(ws, write_rx, event_tx, eval_register_rx, ckpt_register_rx);
                connected_clone.store(false, Ordering::Relaxed);
            })
            .map_err(|e| format!("spawn io thread: {e}"))?;

        Ok(Self {
            write_tx,
            eval_register_tx: Mutex::new(eval_register_tx),
            checkpoints_register_tx: Mutex::new(ckpt_register_tx),
            event_rx: Mutex::new(event_rx),
            connected,
        })
    }

    /// Send a raw JSON message.
    fn send(&self, msg: &serde_json::Value) -> Result<(), String> {
        let text = serde_json::to_string(msg).map_err(|e| e.to_string())?;
        self.write_tx
            .send(text)
            .map_err(|_| "io thread gone".to_string())
    }

    /// Send an evaluate request without blocking. The result will arrive
    /// as a `ServerEvent::Evaluate` via `poll_events()`.
    pub fn send_evaluate(&self, level_key: &str) -> Result<(), String> {
        self.send(&serde_json::json!({
            "type": "evaluate",
            "level_key": level_key
        }))
    }

    /// Evaluate a level by key, blocking until result arrives.
    pub fn evaluate(&self, level_key: &str) -> Result<EvalResult, String> {
        let (tx, rx) = mpsc::channel();
        self.eval_register_tx
            .lock()
            .unwrap()
            .send(tx)
            .map_err(|_| "io thread gone".to_string())?;

        self.send(&serde_json::json!({
            "type": "evaluate",
            "level_key": level_key
        }))?;

        rx.recv().map_err(|_| "io thread gone".to_string())?
    }

    /// Start training with the given config.
    pub fn send_train(&self, config: &serde_json::Value) -> Result<(), String> {
        self.send(&serde_json::json!({
            "type": "train",
            "config": config
        }))
    }

    /// Stop the current training run.
    pub fn send_stop_train(&self) -> Result<(), String> {
        self.send(&serde_json::json!({"type": "stop_train"}))
    }

    /// Start adversarial training loop.
    pub fn send_adversarial(&self, config: &serde_json::Value) -> Result<(), String> {
        self.send(&serde_json::json!({
            "type": "adversarial",
            "config": config
        }))
    }

    /// Stop the adversarial training loop.
    pub fn send_stop_adversarial(&self) -> Result<(), String> {
        self.send(&serde_json::json!({"type": "stop_adversarial"}))
    }

    /// Start a curriculum training run. `config` holds `curriculum_loop`'s
    /// keyword arguments.
    pub fn send_curriculum(&self, config: &serde_json::Value) -> Result<(), String> {
        self.send(&serde_json::json!({
            "type": "curriculum",
            "config": config
        }))
    }

    /// Stop the curriculum run.
    pub fn send_stop_curriculum(&self) -> Result<(), String> {
        self.send(&serde_json::json!({"type": "stop_curriculum"}))
    }

    /// Start a GA level generation run.
    pub fn send_ga(&self, config: &serde_json::Value) -> Result<(), String> {
        self.send(&serde_json::json!({
            "type": "ga",
            "config": config
        }))
    }

    /// Stop the current GA run.
    pub fn send_stop_ga(&self) -> Result<(), String> {
        self.send(&serde_json::json!({"type": "stop_ga"}))
    }

    /// Reload model weights from a checkpoint.
    pub fn send_reload_checkpoint(&self, path: &str) -> Result<(), String> {
        self.send(&serde_json::json!({
            "type": "reload_checkpoint",
            "path": path
        }))
    }

    /// List available checkpoints, blocking until result arrives.
    pub fn list_checkpoints(&self) -> Result<Vec<String>, String> {
        let (tx, rx) = mpsc::channel();
        self.checkpoints_register_tx
            .lock()
            .unwrap()
            .send(tx)
            .map_err(|_| "io thread gone".to_string())?;

        self.send(&serde_json::json!({"type": "list_checkpoints"}))?;

        rx.recv().map_err(|_| "io thread gone".to_string())?
    }

    /// Send shutdown request.
    pub fn send_shutdown(&self) -> Result<(), String> {
        self.send(&serde_json::json!({"type": "shutdown"}))
    }

    /// Non-blocking drain of pending server events.
    pub fn poll_events(&self) -> Vec<ServerEvent> {
        let rx = self.event_rx.lock().unwrap();
        let mut events = Vec::new();
        loop {
            match rx.try_recv() {
                Ok(ev) => events.push(ev),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
            }
        }
        events
    }

    /// Check if the connection is alive.
    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// IO thread — owns the socket, handles reads + writes
// ---------------------------------------------------------------------------

fn io_loop(
    mut ws: WsStream,
    write_rx: Receiver<String>,
    event_tx: Sender<ServerEvent>,
    eval_register_rx: Receiver<Sender<Result<EvalResult, String>>>,
    ckpt_register_rx: Receiver<Sender<Result<Vec<String>, String>>>,
) {
    // Set the underlying TCP stream to non-blocking so we can poll for
    // both incoming messages and outgoing write requests.
    let tcp = match ws.get_ref() {
        MaybeTlsStream::Plain(s) => s,
        _ => {
            eprintln!("ws_client: TLS streams not supported");
            return;
        }
    };
    if let Err(e) = tcp.set_nonblocking(true) {
        eprintln!("ws_client: set_nonblocking: {e}");
        return;
    }

    loop {
        // 1. Flush any pending writes
        loop {
            match write_rx.try_recv() {
                Ok(text) => match ws.send(Message::Text(text.into())) {
                    Ok(()) => {}
                    Err(tungstenite::Error::Io(ref e))
                        if e.kind() == std::io::ErrorKind::WouldBlock =>
                    {
                        // Send buffer full — flush will retry on next iteration
                        break;
                    }
                    Err(e) => {
                        eprintln!("ws_client: send error: {e}");
                        return;
                    }
                },
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            }
        }

        // 2. Try to read a message (non-blocking)
        match ws.read() {
            Ok(Message::Text(t)) => {
                dispatch_message(
                    &t,
                    &event_tx,
                    &eval_register_rx,
                    &ckpt_register_rx,
                );
            }
            Ok(Message::Close(_)) => {
                eprintln!("ws_client: server closed connection");
                return;
            }
            Ok(Message::Binary(_)) => {
                eprintln!("ws_client: unexpected binary message");
            }
            Ok(_) => {} // Ping/Pong/Frame
            Err(tungstenite::Error::Io(ref e))
                if e.kind() == std::io::ErrorKind::WouldBlock =>
            {
                // No data available — flush pending writes and sleep briefly
                let _ = ws.flush();
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(tungstenite::Error::ConnectionClosed | tungstenite::Error::AlreadyClosed) => {
                eprintln!("ws_client: connection closed");
                return;
            }
            Err(e) => {
                eprintln!("ws_client: read error: {e}");
                return;
            }
        }
    }
}

fn dispatch_message(
    text: &str,
    event_tx: &Sender<ServerEvent>,
    eval_register_rx: &Receiver<Sender<Result<EvalResult, String>>>,
    ckpt_register_rx: &Receiver<Sender<Result<Vec<String>, String>>>,
) {
    let raw: RawServerMessage = match serde_json::from_str(text) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ws_client: parse error: {e}: {text}");
            return;
        }
    };

    match raw {
        RawServerMessage::EvaluateResult { states, .. } => {
            let result = parse_eval_result(states);
            // Route to blocking oneshot if registered, otherwise to event stream
            if let Ok(tx) = eval_register_rx.try_recv() {
                let _ = tx.send(Ok(result));
            } else {
                let _ = event_tx.send(ServerEvent::Evaluate(result));
            }
        }

        RawServerMessage::TrainingEvent { event } => {
            match serde_json::from_value::<RawTrainingEvent>(event) {
                Ok(raw_ev) => {
                    let ev = event_types::raw_to_training_event(raw_ev);
                    let _ = event_tx.send(ServerEvent::Training(ev));
                }
                Err(e) => {
                    eprintln!("ws_client: bad training event: {e}");
                }
            }
        }

        RawServerMessage::AdversarialEvent { event } => {
            // Try as adversarial event first (consumes value), fall back to training
            match serde_json::from_value::<AdversarialEvent>(event.clone()) {
                Ok(adv) => {
                    let _ = event_tx.send(ServerEvent::Adversarial(adv));
                }
                Err(_) => {
                    if let Ok(raw_train) = serde_json::from_value::<RawTrainingEvent>(event) {
                        let ev = event_types::raw_to_training_event(raw_train);
                        let _ =
                            event_tx.send(ServerEvent::Adversarial(AdversarialEvent::Training(ev)));
                    }
                }
            }
        }

        RawServerMessage::CurriculumEvent { event } => {
            match serde_json::from_value::<CurriculumEvent>(event) {
                Ok(ev) => {
                    let _ = event_tx.send(ServerEvent::Curriculum(ev));
                }
                Err(e) => {
                    eprintln!("ws_client: bad curriculum event: {e}");
                }
            }
        }

        RawServerMessage::GaEvent { event } => {
            let ga_event = parse_ga_event(&event);
            let _ = event_tx.send(ServerEvent::Ga(ga_event));
        }

        RawServerMessage::Error { message, .. } => {
            if let Ok(tx) = eval_register_rx.try_recv() {
                let _ = tx.send(Err(message));
            } else if let Ok(tx) = ckpt_register_rx.try_recv() {
                let _ = tx.send(Err(message));
            } else {
                let _ = event_tx.send(ServerEvent::Error(message));
            }
        }

        RawServerMessage::ReloadResult { .. } => {}

        RawServerMessage::CheckpointsList { checkpoints, .. } => {
            if let Ok(tx) = ckpt_register_rx.try_recv() {
                let _ = tx.send(Ok(checkpoints));
            }
        }
    }
}

fn parse_ga_event(event: &serde_json::Value) -> GaEvent {
    let event_type = event.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match event_type {
        "status" => {
            let message = event
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            GaEvent::Status(message)
        }
        "generation" => {
            let best = event.get("best");
            let best_level = best
                .and_then(|b| b.get("level"))
                .and_then(|v| v.as_str())
                .and_then(|s| serde_json::from_str::<mummymaze::parse::Level>(s).ok());
            GaEvent::Generation {
                generation: event.get("generation").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                best_fitness: event.get("best_fitness").and_then(|v| v.as_f64()).unwrap_or(0.0),
                avg_fitness: event.get("avg_fitness").and_then(|v| v.as_f64()).unwrap_or(0.0),
                solvable_rate: event.get("solvable_rate").and_then(|v| v.as_f64()).unwrap_or(0.0),
                pop_size: event.get("pop_size").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                best_bfs_moves: best.and_then(|b| b.get("bfs_moves")).and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                best_n_states: best.and_then(|b| b.get("n_states")).and_then(|v| v.as_u64()).unwrap_or(0) as u32,
                best_win_prob: best.and_then(|b| b.get("win_prob")).and_then(|v| v.as_f64()).unwrap_or(0.0),
                best_level,
            }
        }
        "done" => GaEvent::Done,
        "error" => {
            let message = event
                .get("message")
                .and_then(|v| v.as_str())
                .unwrap_or("Unknown error")
                .to_string();
            GaEvent::Error(message)
        }
        _ => GaEvent::Error(format!("Unknown GA event type: {event_type}")),
    }
}

fn parse_eval_result(states: Vec<RawStateProbs>) -> EvalResult {
    let mut probs_by_state = HashMap::with_capacity(states.len());
    for sp in states {
        if sp.state.len() == 12 && sp.probs.len() == 5 {
            let mut arr = [0i32; 12];
            arr.copy_from_slice(&sp.state);
            let state = State::from_i32_array(&arr);
            let mut probs = [0.0f32; 5];
            probs.copy_from_slice(&sp.probs);
            probs_by_state.insert(state, probs);
        }
    }
    EvalResult { probs_by_state }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Every shape of `curriculum_event` the server sends, as it sends them:
    /// captured from `curriculum_loop` at tiny settings (`n_rounds=2`,
    /// `max_epochs_per_round=1`, `ga_generations=1`, `n_ga_runs=3`, the rest
    /// its defaults), on CPU. Lines 0 to 16 are a run from scratch; 17 to 22
    /// a run from that run's last checkpoint, stopped at its `baseline`; the
    /// last line is the server's `error` for an exception in the loop. Paths
    /// are shortened and level lists cut to one.
    pub(crate) const SERVER_MESSAGES: &str = r##"{"type": "curriculum_event", "event": {"type": "phase", "round": null, "phase": "initial_levels"}}
{"type": "curriculum_event", "event": {"type": "initial_levels", "source": "random", "levels": ["{\"grid_size\":6,\"flip\":false,\"walls\":[9,8,12,8,8,10,0,0,0,0,5,0,8,2,1,2,0,0,0,0,9,2,1,0,4,2,0,0,0,0,1,0,2,5,8,6,0,0,0,0,7,1,0,8,0,10,0,0,0,0,13,4,4,66,5,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],\"player_row\":4,\"player_col\":3,\"mummy1_row\":2,\"mummy1_col\":1,\"mummy2_row\":99,\"mummy2_col\":99,\"scorpion_row\":2,\"scorpion_col\":5,\"trap1_row\":99,\"trap1_col\":99,\"trap2_row\":99,\"trap2_col\":99,\"trap_count\":0,\"has_mummy2\":false,\"has_scorpion\":true,\"gate_row\":1,\"gate_col\":0,\"has_gate\":true,\"key_row\":1,\"key_col\":0,\"exit_row\":5,\"exit_col\":3,\"exit_mask\":64}"], "levels_path": "checkpoints/curriculum-gs6-20261207-010000/levels/round_initial.jsonl", "n_val_levels": 176, "n_holdout": 3, "ga_stats": null}}
{"type": "curriculum_event", "event": {"type": "baseline", "val_mean_win_prob": 0.024680767270597478, "val_mean_win_prob_nonzero": 0.02585604190253069, "n_val_zero": 8}}
{"type": "curriculum_event", "event": {"type": "round_start", "round": 0, "n_rounds": 2, "n_round_levels": 12, "n_holdout": 3, "n_total_states": 880}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 0, "phase": "training"}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 0, "phase": "evaluating"}}
{"type": "curriculum_event", "event": {"type": "eval", "round": 0, "epoch_in_round": 0, "epoch": 1, "round_mean_win_prob": 0.6590000288367354, "round_train_win_prob": 0.168418060019391, "val_mean_win_prob": 0.030633293490079986, "val_mean_win_prob_nonzero": 0.032092021751512365, "n_val_zero": 8, "win_prob_threshold": 0.8}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 0, "phase": "ga"}}
{"type": "curriculum_event", "event": {"type": "ga_generation", "round": 0, "generation": 0, "generations": 1, "best_fitness": -0.8288082043045361, "avg_fitness": -1.834622038351507, "solvable_rate": 1.0, "total_pop": 23}}
{"type": "curriculum_event", "event": {"type": "ga_generation", "round": 0, "generation": 1, "generations": 1, "best_fitness": -0.7387652943412102, "avg_fitness": -1.6266768237237754, "solvable_rate": 0.6666666666666666, "total_pop": 17}}
{"type": "curriculum_event", "event": {"type": "round_end", "round": 0, "levels": ["{\"grid_size\":6,\"flip\":false,\"walls\":[129,8,12,12,12,10,0,0,0,0,1,0,8,8,12,2,0,0,0,0,1,0,0,0,14,3,0,0,0,0,1,4,0,6,15,7,0,0,0,0,3,9,0,8,8,10,0,0,0,0,5,4,4,4,4,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],\"player_row\":0,\"player_col\":5,\"mummy1_row\":3,\"mummy1_col\":4,\"mummy2_row\":4,\"mummy2_col\":3,\"scorpion_row\":2,\"scorpion_col\":3,\"trap1_row\":2,\"trap1_col\":0,\"trap2_row\":99,\"trap2_col\":99,\"trap_count\":1,\"has_mummy2\":true,\"has_scorpion\":true,\"gate_row\":99,\"gate_col\":99,\"has_gate\":false,\"key_row\":99,\"key_col\":99,\"exit_row\":0,\"exit_col\":0,\"exit_mask\":128}"], "levels_path": "checkpoints/curriculum-gs6-20261207-010000/levels/round_000.jsonl", "timings": {"train": 15.16759869499947, "eval_round": 1.1752706309998757, "eval_val": 1.6925631779995456, "ga": 0.8354501579997304, "augment": 0.16451926900117542}, "threshold_reached": false, "epochs_in_round": 1, "ga_stats": {"bfs_moves_median": 5.0, "n_states_median": 39.0}}}
{"type": "curriculum_event", "event": {"type": "round_start", "round": 1, "n_rounds": 2, "n_round_levels": 3, "n_holdout": 1, "n_total_states": 1240}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 1, "phase": "training"}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 1, "phase": "evaluating"}}
{"type": "curriculum_event", "event": {"type": "eval", "round": 1, "epoch_in_round": 0, "epoch": 2, "round_mean_win_prob": 0.05457975910798498, "round_train_win_prob": 0.031855266068353164, "val_mean_win_prob": 0.029587344605747565, "val_mean_win_prob_nonzero": 0.03099626577744983, "n_val_zero": 8, "win_prob_threshold": 0.8}}
{"type": "curriculum_event", "event": {"type": "round_end", "round": 1, "levels": [], "levels_path": null, "timings": {"train": 10.740917507999256, "eval_round": 1.2306251199988765, "eval_val": 1.8166466900001979, "ga": 0.0, "augment": 0.0}, "threshold_reached": false, "epochs_in_round": 1, "ga_stats": null}}
{"type": "curriculum_event", "event": {"type": "done", "stopped": false, "rounds_completed": 2}}
{"type": "curriculum_event", "event": {"type": "phase", "round": null, "phase": "initial_levels"}}
{"type": "curriculum_event", "event": {"type": "ga_generation", "round": null, "generation": 0, "generations": 1, "best_fitness": -0.9847268847645656, "avg_fitness": -2.0117890091474995, "solvable_rate": 1.0, "total_pop": 21}}
{"type": "curriculum_event", "event": {"type": "ga_generation", "round": null, "generation": 1, "generations": 1, "best_fitness": -0.5185126655120047, "avg_fitness": -1.5855259088403066, "solvable_rate": 0.5714285714285714, "total_pop": 15}}
{"type": "curriculum_event", "event": {"type": "initial_levels", "source": "ga", "levels": ["{\"grid_size\":6,\"flip\":false,\"walls\":[24,8,10,13,8,10,0,0,0,0,1,4,0,14,7,3,0,0,0,0,5,12,2,13,8,2,0,0,0,0,15,11,1,8,2,7,0,0,0,0,9,4,0,2,1,10,0,0,0,0,5,12,6,5,6,7,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],\"player_row\":3,\"player_col\":3,\"mummy1_row\":5,\"mummy1_col\":0,\"mummy2_row\":99,\"mummy2_col\":99,\"scorpion_row\":99,\"scorpion_col\":99,\"trap1_row\":99,\"trap1_col\":99,\"trap2_row\":99,\"trap2_col\":99,\"trap_count\":0,\"has_mummy2\":false,\"has_scorpion\":false,\"gate_row\":4,\"gate_col\":2,\"has_gate\":true,\"key_row\":2,\"key_col\":0,\"exit_row\":0,\"exit_col\":0,\"exit_mask\":16}"], "levels_path": "checkpoints/curriculum-gs6-20261207-011500/levels/round_initial.jsonl", "n_val_levels": 176, "n_holdout": 1, "ga_stats": {"bfs_moves_median": 6.0, "n_states_median": 39.0}}}
{"type": "curriculum_event", "event": {"type": "baseline", "val_mean_win_prob": 0.029587344605747565, "val_mean_win_prob_nonzero": 0.03099626577744983, "n_val_zero": 8}}
{"type": "curriculum_event", "event": {"type": "done", "stopped": true, "rounds_completed": 0}}
{"type": "curriculum_event", "event": {"type": "error", "message": "TypeError: curriculum_loop() got an unexpected keyword argument 'no_such_knob'"}}"##;

    /// serde_json parses a float to within an ulp, not exactly.
    pub(crate) fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    pub(crate) fn dispatch(text: &str) -> Option<ServerEvent> {
        let (event_tx, event_rx) = mpsc::channel();
        let (_eval_tx, eval_rx) = mpsc::channel();
        let (_ckpt_tx, ckpt_rx) = mpsc::channel();
        dispatch_message(text, &event_tx, &eval_rx, &ckpt_rx);
        event_rx.try_recv().ok()
    }

    #[test]
    fn every_curriculum_event_shape_deserializes() {
        let mut phases = Vec::new();
        let mut kinds = Vec::new();
        for line in SERVER_MESSAGES.lines() {
            let Some(ServerEvent::Curriculum(ev)) = dispatch(line) else {
                panic!("not a curriculum event: {line}");
            };
            match &ev {
                CurriculumEvent::Phase { phase, .. } => phases.push(*phase),
                CurriculumEvent::InitialLevels { levels, .. }
                | CurriculumEvent::RoundEnd { levels, .. } => {
                    for level in levels {
                        serde_json::from_str::<mummymaze::parse::Level>(level)
                            .expect("level JSON parses");
                    }
                }
                _ => {}
            }
            kinds.push(std::mem::discriminant(&ev));
        }
        phases.dedup();
        for phase in [
            CurriculumPhase::InitialLevels,
            CurriculumPhase::Training,
            CurriculumPhase::Evaluating,
            CurriculumPhase::Ga,
        ] {
            assert!(phases.contains(&phase), "{phase:?}");
        }
        kinds.sort_by_key(|d| format!("{d:?}"));
        kinds.dedup();
        assert_eq!(kinds.len(), 9, "one of each CurriculumEvent variant");
    }

    fn curriculum_event(line: usize) -> CurriculumEvent {
        match dispatch(SERVER_MESSAGES.lines().nth(line).unwrap()) {
            Some(ServerEvent::Curriculum(ev)) => ev,
            other => panic!("not a curriculum event: {other:?}"),
        }
    }

    #[test]
    fn curriculum_event_fields_survive() {
        match curriculum_event(1) {
            CurriculumEvent::InitialLevels {
                source,
                n_val_levels: 176,
                n_holdout: 3,
                ga_stats: None,
                ..
            } => assert_eq!(source, "random"),
            other => panic!("expected random initial levels, got {other:?}"),
        }
        match curriculum_event(2) {
            CurriculumEvent::Baseline {
                val_mean_win_prob,
                val_mean_win_prob_nonzero,
                n_val_zero: 8,
            } => {
                assert_close(val_mean_win_prob, 0.024680767270597478);
                assert_close(val_mean_win_prob_nonzero, 0.02585604190253069);
            }
            other => panic!("expected the baseline, got {other:?}"),
        }
        match curriculum_event(3) {
            CurriculumEvent::RoundStart {
                round: 0,
                n_round_levels: 12,
                n_holdout: 3,
                n_total_states: 880,
                ..
            } => {}
            other => panic!("expected round 0's start, got {other:?}"),
        }
        match curriculum_event(6) {
            CurriculumEvent::Eval {
                round,
                epoch_in_round,
                epoch,
                round_mean_win_prob,
                round_train_win_prob,
                val_mean_win_prob,
                val_mean_win_prob_nonzero,
                n_val_zero,
                win_prob_threshold,
            } => {
                assert_eq!((round, epoch_in_round, epoch), (0, 0, 1));
                assert_close(round_mean_win_prob, 0.6590000288367354);
                assert_close(round_train_win_prob, 0.168418060019391);
                assert_close(val_mean_win_prob, 0.030633293490079986);
                assert_close(val_mean_win_prob_nonzero, 0.032092021751512365);
                assert_eq!(n_val_zero, 8);
                assert_eq!(win_prob_threshold, 0.8);
            }
            other => panic!("expected eval, got {other:?}"),
        }
        match curriculum_event(10) {
            CurriculumEvent::RoundEnd {
                round: 0,
                levels,
                ga_stats: Some(stats),
                ..
            } => {
                assert_eq!(levels.len(), 1);
                assert_eq!(
                    stats,
                    GaStats { bfs_moves_median: 5.0, n_states_median: 39.0 }
                );
            }
            other => panic!("expected round 0's end, got {other:?}"),
        }
        match curriculum_event(15) {
            CurriculumEvent::RoundEnd {
                round: 1,
                levels,
                levels_path: None,
                timings,
                ga_stats: None,
                ..
            } => {
                assert!(levels.is_empty());
                assert!(timings.contains_key("eval_val"));
            }
            other => panic!("expected the last round's end, got {other:?}"),
        }
        match curriculum_event(18) {
            CurriculumEvent::GaGeneration {
                round: None,
                total_pop: 21,
                ..
            } => {}
            other => panic!("expected the initial GA's generation, got {other:?}"),
        }
        match curriculum_event(20) {
            CurriculumEvent::InitialLevels {
                source,
                n_holdout: 1,
                ga_stats: Some(stats),
                ..
            } => {
                assert_eq!(source, "ga");
                assert_eq!(
                    stats,
                    GaStats { bfs_moves_median: 6.0, n_states_median: 39.0 }
                );
            }
            other => panic!("expected the initial GA's levels, got {other:?}"),
        }
        match curriculum_event(22) {
            CurriculumEvent::Done {
                stopped: true,
                rounds_completed: 0,
            } => {}
            other => panic!("expected a stopped done, got {other:?}"),
        }
    }

    #[test]
    fn a_field_the_server_adds_later_is_ignored() {
        let line = SERVER_MESSAGES
            .lines()
            .nth(2)
            .unwrap()
            .replace(r#""n_val_zero": 8"#, r#""n_val_zero": 8, "not_yet_sent": [1, 2]"#);
        assert_ne!(line, SERVER_MESSAGES.lines().nth(2).unwrap());
        assert!(matches!(
            dispatch(&line),
            Some(ServerEvent::Curriculum(CurriculumEvent::Baseline { n_val_zero: 8, .. }))
        ));
    }
}
