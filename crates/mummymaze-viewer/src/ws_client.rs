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
/// Levels are `Level` JSON strings, parsed by the receiver.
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
    },
    RoundStart {
        round: u32,
        n_rounds: u32,
        n_round_levels: u32,
        n_total_states: u64,
    },
    Eval {
        #[allow(dead_code)]
        round: u32,
        epoch_in_round: u32,
        epoch: u32,
        round_mean_win_prob: f64,
        val_mean_win_prob: f64,
        win_prob_threshold: f64,
    },
    RoundEnd {
        round: u32,
        levels: Vec<String>,
        levels_path: Option<String>,
        timings: BTreeMap<String, f64>,
        threshold_reached: bool,
        epochs_in_round: u32,
    },
    Done {
        stopped: bool,
        rounds_completed: u32,
    },
    Error {
        message: String,
    },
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
    /// captured from `curriculum_loop` runs started from scratch and from a
    /// checkpoint (paths shortened, level lists cut to one), plus a stopped
    /// run's `done` and the server's `error` for an exception in the loop.
    pub(crate) const SERVER_MESSAGES: &str = r##"{"type": "curriculum_event", "event": {"type": "phase", "round": null, "phase": "initial_levels"}}
{"type": "curriculum_event", "event": {"type": "initial_levels", "source": "random", "levels": ["{\"grid_size\":6,\"flip\":false,\"walls\":[24,8,12,12,10,15,0,0,0,0,1,4,12,8,0,10,0,0,0,0,3,11,11,3,3,3,0,0,0,0,1,2,1,0,0,6,0,0,0,0,1,0,0,2,1,14,0,0,0,0,5,4,4,4,4,14,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],\"player_row\":4,\"player_col\":5,\"mummy1_row\":3,\"mummy1_col\":0,\"mummy2_row\":99,\"mummy2_col\":99,\"scorpion_row\":99,\"scorpion_col\":99,\"trap1_row\":5,\"trap1_col\":0,\"trap2_row\":0,\"trap2_col\":3,\"trap_count\":2,\"has_mummy2\":false,\"has_scorpion\":false,\"gate_row\":99,\"gate_col\":99,\"has_gate\":false,\"key_row\":99,\"key_col\":99,\"exit_row\":0,\"exit_col\":0,\"exit_mask\":16}"], "levels_path": "checkpoints/curriculum-gs6-20261206-230000/levels/round_initial.jsonl", "n_val_levels": 176}}
{"type": "curriculum_event", "event": {"type": "round_start", "round": 0, "n_rounds": 2, "n_round_levels": 4, "n_total_states": 95}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 0, "phase": "training"}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 0, "phase": "evaluating"}}
{"type": "curriculum_event", "event": {"type": "eval", "round": 0, "epoch_in_round": 0, "epoch": 1, "round_mean_win_prob": 0.21358895097870986, "val_mean_win_prob": 0.028658783477516523, "win_prob_threshold": 0.8}}
{"type": "curriculum_event", "event": {"type": "phase", "round": 0, "phase": "ga"}}
{"type": "curriculum_event", "event": {"type": "ga_generation", "round": 0, "generation": 0, "generations": 1, "best_fitness": -0.09885716069519668, "avg_fitness": -0.2814968846257939, "solvable_rate": 1.0, "total_pop": 8}}
{"type": "curriculum_event", "event": {"type": "round_end", "round": 0, "levels": ["{\"grid_size\":6,\"flip\":false,\"walls\":[9,12,8,8,8,14,0,0,0,0,1,12,2,1,0,14,0,0,0,0,1,12,6,1,0,10,0,0,0,0,1,8,12,4,4,2,0,0,0,0,1,2,15,9,10,3,0,0,0,0,65,6,15,7,5,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],\"player_row\":3,\"player_col\":1,\"mummy1_row\":5,\"mummy1_col\":4,\"mummy2_row\":99,\"mummy2_col\":99,\"scorpion_row\":2,\"scorpion_col\":4,\"trap1_row\":99,\"trap1_col\":99,\"trap2_row\":99,\"trap2_col\":99,\"trap_count\":0,\"has_mummy2\":false,\"has_scorpion\":true,\"gate_row\":99,\"gate_col\":99,\"has_gate\":false,\"key_row\":99,\"key_col\":99,\"exit_row\":5,\"exit_col\":0,\"exit_mask\":64}"], "levels_path": "checkpoints/curriculum-gs6-20261206-230000/levels/round_000.jsonl", "timings": {"train": 2.900592535999749, "eval_round": 0.9362814859996433, "eval_val": 2.344401607999316, "ga": 1.2533596499997657, "augment": 0.2796587590019044}, "threshold_reached": false, "epochs_in_round": 1}}
{"type": "curriculum_event", "event": {"type": "round_end", "round": 1, "levels": [], "levels_path": null, "timings": {"train": 2.406768001997989, "eval_round": 0.9272189520015672, "eval_val": 2.301223161000962, "ga": 0.0, "augment": 0.0}, "threshold_reached": false, "epochs_in_round": 1}}
{"type": "curriculum_event", "event": {"type": "done", "stopped": false, "rounds_completed": 2}}
{"type": "curriculum_event", "event": {"type": "ga_generation", "round": null, "generation": 0, "generations": 1, "best_fitness": -0.009309832475399515, "avg_fitness": -1.162407652868725, "solvable_rate": 1.0, "total_pop": 8}}
{"type": "curriculum_event", "event": {"type": "initial_levels", "source": "ga", "levels": ["{\"grid_size\":6,\"flip\":false,\"walls\":[9,10,15,9,8,10,0,0,0,0,5,0,8,0,2,3,0,0,0,0,13,0,0,4,0,32,0,0,0,0,13,0,0,8,2,3,0,0,0,0,11,5,4,0,0,2,0,0,0,0,5,12,12,4,4,6,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],\"player_row\":0,\"player_col\":4,\"mummy1_row\":0,\"mummy1_col\":1,\"mummy2_row\":99,\"mummy2_col\":99,\"scorpion_row\":5,\"scorpion_col\":0,\"trap1_row\":99,\"trap1_col\":99,\"trap2_row\":99,\"trap2_col\":99,\"trap_count\":0,\"has_mummy2\":false,\"has_scorpion\":true,\"gate_row\":1,\"gate_col\":0,\"has_gate\":true,\"key_row\":5,\"key_col\":2,\"exit_row\":2,\"exit_col\":5,\"exit_mask\":32}"], "levels_path": "checkpoints/curriculum-gs6-20261206-231500/levels/round_initial.jsonl", "n_val_levels": 176}}
{"type": "curriculum_event", "event": {"type": "done", "stopped": true, "rounds_completed": 0}}
{"type": "curriculum_event", "event": {"type": "error", "message": "TypeError: curriculum_loop() got an unexpected keyword argument 'no_such_knob'"}}"##;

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
        assert_eq!(
            phases,
            [
                CurriculumPhase::InitialLevels,
                CurriculumPhase::Training,
                CurriculumPhase::Evaluating,
                CurriculumPhase::Ga,
            ]
        );
        kinds.sort_by_key(|d| format!("{d:?}"));
        kinds.dedup();
        assert_eq!(kinds.len(), 8, "one of each CurriculumEvent variant");
    }

    #[test]
    fn curriculum_event_fields_survive() {
        let lines: Vec<&str> = SERVER_MESSAGES.lines().collect();
        match dispatch(lines[5]) {
            Some(ServerEvent::Curriculum(CurriculumEvent::Eval {
                round,
                epoch_in_round,
                epoch,
                round_mean_win_prob,
                val_mean_win_prob,
                win_prob_threshold,
            })) => {
                assert_eq!((round, epoch_in_round, epoch), (0, 0, 1));
                assert!((round_mean_win_prob - 0.21358895097870986).abs() < 1e-12);
                assert!((val_mean_win_prob - 0.028658783477516523).abs() < 1e-12);
                assert_eq!(win_prob_threshold, 0.8);
            }
            other => panic!("expected eval, got {other:?}"),
        }
        match dispatch(lines[11]) {
            Some(ServerEvent::Curriculum(CurriculumEvent::GaGeneration {
                round: None,
                total_pop: 8,
                ..
            })) => {}
            other => panic!("expected the initial GA's generation, got {other:?}"),
        }
        match dispatch(lines[9]) {
            Some(ServerEvent::Curriculum(CurriculumEvent::RoundEnd {
                round: 1,
                levels,
                levels_path: None,
                timings,
                ..
            })) => {
                assert!(levels.is_empty());
                assert!(timings.contains_key("eval_val"));
            }
            other => panic!("expected the last round's end, got {other:?}"),
        }
        match dispatch(lines[13]) {
            Some(ServerEvent::Curriculum(CurriculumEvent::Done {
                stopped: true,
                rounds_completed: 0,
            })) => {}
            other => panic!("expected a stopped done, got {other:?}"),
        }
    }
}
