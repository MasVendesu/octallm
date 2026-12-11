//! The dedicated engine thread.
//!
//! The engine is single-threaded (one GPU, one state arena), so it is owned by a
//! plain OS thread that repeatedly drains incoming requests and calls
//! [`Engine::step`]. HTTP handlers talk to it through a `std::sync::mpsc`
//! channel and receive token events through a `tokio::sync::mpsc` channel.

use octallm_engine::{Engine, Event, GenerateRequest, Metrics};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

/// Health of the engine thread, shared with the HTTP handlers.
#[derive(Debug, Default)]
pub struct WorkerStatus {
    pub alive: AtomicBool,
    /// consecutive failed/panicked steps since the last success
    pub consecutive_failures: AtomicU64,
    /// milliseconds since the process start of the last successful step
    pub last_step_age_ms: AtomicU64,
}

impl WorkerStatus {
    pub fn is_healthy(&self) -> bool {
        self.alive.load(Ordering::Relaxed) && self.consecutive_failures.load(Ordering::Relaxed) == 0
    }
}

/// Messages sent from HTTP handlers to the engine thread.
pub enum WorkerMsg {
    Submit { request: GenerateRequest, events: EventSender },
    Shutdown,
}

/// Token events (and fatal request errors) sent back to a handler.
pub type EventSender = tokio::sync::mpsc::UnboundedSender<WorkerEvent>;

#[derive(Debug)]
pub enum WorkerEvent {
    Engine(Event),
    Error(String),
}

/// Spawns the engine thread. The returned handle must be joined after sending
/// [`WorkerMsg::Shutdown`].
pub fn spawn(
    mut engine: Engine,
    rx: Receiver<WorkerMsg>,
    metrics: Arc<Mutex<Metrics>>,
) -> (std::thread::JoinHandle<()>, Arc<WorkerStatus>) {
    let status = Arc::new(WorkerStatus::default());
    status.alive.store(true, Ordering::Relaxed);
    let st = status.clone();
    let handle = std::thread::Builder::new()
        .name("octallm-engine".to_string())
        .spawn(move || run(&mut engine, rx, &metrics, &st))
        .expect("spawn engine thread");
    (handle, status)
}

fn run(
    engine: &mut Engine,
    rx: Receiver<WorkerMsg>,
    metrics: &Arc<Mutex<Metrics>>,
    status: &Arc<WorkerStatus>,
) {
    // CUDA contexts are thread-affine: bind the model's context to this thread.
    engine.model.backend.attach_thread();
    tracing::info!("engine worker started (backend {})", engine.model.backend_name());
    let mut shutting_down = false;
    loop {
        // Drain everything queued, without blocking, so one lock-free burst of
        // requests becomes one scheduling iteration.
        loop {
            match rx.try_recv() {
                Ok(WorkerMsg::Submit { request, events }) => submit(engine, request, events),
                Ok(WorkerMsg::Shutdown) => {
                    shutting_down = true;
                    break;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    shutting_down = true;
                    break;
                }
            }
        }
        if shutting_down {
            break;
        }

        if engine.has_work() {
            // A bug in a kernel must not take the whole server down: fail the
            // in-flight requests and keep serving.
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| engine.step())) {
                Ok(Ok(_)) => {
                    status.consecutive_failures.store(0, Ordering::Relaxed);
                    status.last_step_age_ms.store(0, Ordering::Relaxed);
                }
                Ok(Err(e)) => {
                    let n = status.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
                    tracing::error!("engine step failed ({n} in a row): {e:#}");
                    engine.abort_all();
                    if n >= 1 {
                        tracing::error!("engine step failed: the CUDA context is unrecoverable; exiting so a supervisor can restart it");
                        status.alive.store(false, Ordering::Relaxed);
                        std::process::exit(1);
                    }
                }
                Err(_) => {
                    let n = status.consecutive_failures.fetch_add(1, Ordering::Relaxed) + 1;
                    tracing::error!("engine step panicked ({n} in a row); aborting in-flight requests");
                    engine.abort_all();
                    if n >= 1 {
                        tracing::error!("engine panicked: exiting so a supervisor can restart it");
                        status.alive.store(false, Ordering::Relaxed);
                        std::process::exit(1);
                    }
                }
            }
        } else {
            match rx.recv_timeout(Duration::from_millis(10)) {
                Ok(WorkerMsg::Submit { request, events }) => submit(engine, request, events),
                Ok(WorkerMsg::Shutdown) => break,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        *metrics.lock() = engine.metrics.clone();
    }

    status.alive.store(false, Ordering::Relaxed);
    engine.abort_all();
    let m = engine.metrics.clone();
    *metrics.lock() = m.clone();
    tracing::info!(
        "engine worker stopped: requests={} prompt_tokens={} generated_tokens={} steps={} avg_tps={:.1}",
        m.num_requests,
        m.prompt_tokens,
        m.generated_tokens,
        m.steps,
        m.total_tps()
    );
}

fn submit(engine: &mut Engine, mut request: GenerateRequest, events: EventSender) {
    // If the client disconnects, the sink send fails; flip the cancel flag so the
    // scheduler stops spending GPU time on a request nobody is reading.
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    request.cancel = Some(cancel.clone());
    let sink_tx = events.clone();
    let sink: Box<dyn FnMut(Event) + Send> = Box::new(move |ev: Event| {
        if sink_tx.send(WorkerEvent::Engine(ev)).is_err() {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    if let Err(e) = engine.add_request(request, sink) {
        tracing::warn!("rejecting request: {e:#}");
        let _ = events.send(WorkerEvent::Error(format!("{e:#}")));
    }
}
