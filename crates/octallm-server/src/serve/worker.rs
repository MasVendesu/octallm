//! The dedicated engine thread.
//!
//! The engine is single-threaded (one GPU, one state arena), so it is owned by a
//! plain OS thread that repeatedly drains incoming requests and calls
//! [`Engine::step`]. HTTP handlers talk to it through a `std::sync::mpsc`
//! channel and receive token events through a `tokio::sync::mpsc` channel.

use octallm_engine::{Engine, Event, GenerateRequest, Metrics};
use parking_lot::Mutex;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::sync::Arc;
use std::time::Duration;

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
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("octallm-engine".to_string())
        .spawn(move || run(&mut engine, rx, &metrics))
        .expect("spawn engine thread")
}

fn run(engine: &mut Engine, rx: Receiver<WorkerMsg>, metrics: &Arc<Mutex<Metrics>>) {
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
            if let Err(e) = engine.step() {
                tracing::error!("engine step failed: {e:#}");
                engine.abort_all();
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

fn submit(engine: &mut Engine, request: GenerateRequest, events: EventSender) {
    let sink_tx = events.clone();
    let sink: Box<dyn FnMut(Event) + Send> = Box::new(move |ev: Event| {
        let _ = sink_tx.send(WorkerEvent::Engine(ev));
    });
    if let Err(e) = engine.add_request(request, sink) {
        tracing::warn!("rejecting request: {e:#}");
        let _ = events.send(WorkerEvent::Error(format!("{e:#}")));
    }
}
