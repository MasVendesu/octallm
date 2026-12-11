//! `octallm serve` — OpenAI-compatible HTTP server.
//!
//! Architecture: the model is loaded synchronously, then handed to a dedicated
//! engine thread ([`worker`]). HTTP handlers (axum/tokio) submit requests over a
//! `std::sync::mpsc` channel and stream token [`Event`]s back over a
//! `tokio::sync::mpsc` channel. The engine thread is the only place where
//! `Engine::step` runs.

mod openai;
mod worker;

use crate::util::{
    load_engine_parts, model_name_from_dir, parse_quant, unix_now, EngineParts, LoadTuning,
    ModelArgs,
};
use anyhow::{bail, Context, Result};
use axum::body::{Body, Bytes};
use axum::extract::{Path, Request, State};
use axum::http::{header, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::Args as ClapArgs;
use octallm_core::tokenizer::Tokenizer;
use octallm_engine::{Engine, EngineConfig, Metrics};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::json;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Instant;
use worker::{WorkerMsg, EventSender};

/// Default `max_tokens` / `max_completion_tokens` when a request omits both.
pub(crate) const DEFAULT_MAX_TOKENS: usize = 256;

#[derive(Debug, ClapArgs)]
pub struct ServeArgs {
    #[command(flatten)]
    pub model_args: ModelArgs,

    /// Address to bind.
    #[arg(long, default_value = "0.0.0.0")]
    pub host: String,
    /// Port to bind.
    #[arg(long, default_value_t = 8000)]
    pub port: u16,
    /// Maximum number of sequences in flight.
    #[arg(long = "max-num-seqs", default_value_t = 16)]
    pub max_num_seqs: usize,
    /// Total tokens per scheduling step.
    #[arg(long = "max-batch-tokens", default_value_t = 2048)]
    pub max_batch_tokens: usize,
    /// Maximum prompt tokens per prefill chunk.
    #[arg(long = "max-prefill-chunk", default_value_t = 512)]
    pub max_prefill_chunk: usize,
    /// Maximum context length (prompt + generation).
    #[arg(long = "max-seq-len", default_value_t = 32768)]
    pub max_seq_len: usize,
    /// KV-cache pages available (0 = size automatically from free VRAM).
    #[arg(long = "num-blocks", default_value_t = 0)]
    pub num_blocks: usize,
    /// Model id reported by `/v1/models` (default: directory name).
    #[arg(long = "served-model-name")]
    pub served_model_name: Option<String>,
    /// Require `Authorization: Bearer <key>` on API endpoints.
    #[arg(long = "api-key")]
    pub api_key: Option<String>,
    /// `owned_by` / implementation name reported by `/v1/models`.
    #[arg(long = "impl-name", default_value = "octallm")]
    pub impl_name: String,
    /// Sampling seed used by the scheduler.
    #[arg(long, default_value_t = 0x5EED_1234)]
    pub seed: u64,
}

#[derive(Clone)]
pub(crate) struct AppState {
    pub tx: std::sync::mpsc::Sender<WorkerMsg>,
    pub tokenizer: Arc<Tokenizer>,
    pub metrics: Arc<Mutex<Metrics>>,
    pub info: Arc<EngineInfo>,
    pub api_key: Option<Arc<String>>,
    pub started: Instant,
    pub worker_status: Arc<crate::serve::worker::WorkerStatus>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct EngineInfo {
    pub model_name: String,
    pub model_dir: String,
    pub backend: String,
    pub device: String,
    pub quant: String,
    pub ple_device: String,
    pub impl_name: String,
    pub vocab_size: usize,
    pub num_layers: usize,
    pub total_params: u64,
    pub active_params: u64,
    pub max_num_seqs: usize,
    pub max_batch_tokens: usize,
    pub max_prefill_chunk: usize,
    pub max_seq_len: usize,
    pub num_blocks: usize,
    pub created: u64,
}

pub fn run(args: &ServeArgs, verbose: bool) -> Result<()> {
    if args.max_num_seqs == 0 {
        bail!("--max-num-seqs must be > 0");
    }
    if args.max_batch_tokens == 0 {
        bail!("--max-batch-tokens must be > 0");
    }
    if args.max_prefill_chunk == 0 {
        bail!("--max-prefill-chunk must be > 0");
    }
    if args.max_seq_len == 0 {
        bail!("--max-seq-len must be > 0");
    }
    let ip: IpAddr = args
        .host
        .parse()
        .with_context(|| format!("invalid --host `{}` (expected an IP address)", args.host))?;
    let addr = SocketAddr::new(ip, args.port);

    let quant = parse_quant(&args.model_args.quant)?;
    let served_name = args
        .served_model_name
        .clone()
        .unwrap_or_else(|| model_name_from_dir(&args.model_args.model));

    let tuning = LoadTuning {
        num_slots: args.max_num_seqs,
        max_batch_tokens: args.max_batch_tokens,
        max_seq_len: args.max_seq_len,
        num_blocks: args.num_blocks,
    };
    let parts = load_engine_parts(&args.model_args.load_spec(tuning, verbose))?;
    let EngineParts { model, geom, tokenizer } = parts;

    let info = Arc::new(EngineInfo {
        model_name: served_name.clone(),
        model_dir: args.model_args.model.display().to_string(),
        backend: model.backend_name().to_string(),
        device: args.model_args.device.clone(),
        quant: quant.tag(),
        ple_device: args.model_args.ple_device.clone(),
        impl_name: args.impl_name.clone(),
        vocab_size: geom.vocab_size,
        num_layers: geom.num_layers,
        total_params: geom.total_params(),
        active_params: geom.approx_active_params(),
        max_num_seqs: args.max_num_seqs,
        max_batch_tokens: args.max_batch_tokens,
        max_prefill_chunk: args.max_prefill_chunk,
        max_seq_len: args.max_seq_len,
        num_blocks: args.num_blocks,
        created: unix_now(),
    });
    tracing::info!(
        "serving '{}' ({} layers, vocab {}) on http://{addr}",
        served_name,
        geom.num_layers,
        geom.vocab_size
    );

    let cfg = EngineConfig {
        max_batch_tokens: args.max_batch_tokens,
        max_num_seqs: args.max_num_seqs,
        max_prefill_chunk: args.max_prefill_chunk,
        max_seq_len: args.max_seq_len,
        seed: args.seed,
        stop: Vec::new(),
    };
    let engine = Engine::new(model, tokenizer.clone(), cfg);
    let metrics = Arc::new(Mutex::new(engine.metrics.clone()));

    let (tx, rx) = std::sync::mpsc::channel::<WorkerMsg>();
    let (worker, worker_status) = worker::spawn(engine, rx, metrics.clone());

    let api_key = args
        .api_key
        .clone()
        .filter(|k| !k.is_empty())
        .map(Arc::new);
    if api_key.is_some() {
        tracing::info!("API key authentication enabled");
    }

    let state = AppState {
        tx: tx.clone(),
        tokenizer,
        metrics,
        info,
        api_key,
        started: Instant::now(),
        worker_status,
    };

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("building tokio runtime")?;

    let result: Result<()> = rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("binding {addr}"))?;
        let local = listener.local_addr().unwrap_or(addr);
        println!("octallm listening on http://{local}  (model: {served_name})");
        tracing::info!("listening on http://{local}");

        let app = router(state);
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
            .context("http server")?;
        Ok(())
    });

    let _ = tx.send(WorkerMsg::Shutdown);
    if let Err(e) = worker.join() {
        tracing::error!("engine worker panicked: {e:?}");
    } else if result.is_ok() {
        tracing::info!("shutdown complete");
    }
    result
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics_text))
        .route("/stats", get(stats))
        .route("/tokenize", post(tokenize))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(get_model))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .fallback(not_found)
        .layer(middleware::from_fn_with_state(state.clone(), auth_middleware))
        .with_state(state)
}

// ---------------------------------------------------------------------------
// Auth
// ---------------------------------------------------------------------------

async fn auth_middleware(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if let Some(key) = &state.api_key {
        // Health and metrics are deliberately unauthenticated (load balancer /
        // Prometheus scrapes).
        let path = req.uri().path();
        if path != "/health" && path != "/metrics" {
            let presented = req
                .headers()
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.strip_prefix("Bearer "))
                .unwrap_or("");
            if presented != key.as_str() {
                return api_error(
                    StatusCode::UNAUTHORIZED,
                    "missing or invalid API key",
                    "invalid_request_error",
                    Some("invalid_api_key"),
                );
            }
        }
    }
    next.run(req).await
}

// ---------------------------------------------------------------------------
// Auxiliary endpoints
// ---------------------------------------------------------------------------

async fn health(State(state): State<AppState>) -> Response {
    // Liveness: a worker that keeps failing (kernel bug, OOM, ...) must make the
    // orchestrator restart the container instead of silently returning 503s.
    let healthy = state.worker_status.is_healthy();
    let body = json!({
        "status": if healthy { "ok" } else { "unhealthy" },
        "model": state.info.model_name,
        "backend": state.info.backend,
        "uptime_seconds": state.started.elapsed().as_secs_f64(),
        "engine_alive": state.worker_status.alive.load(std::sync::atomic::Ordering::Relaxed),
        "consecutive_step_failures": state
            .worker_status
            .consecutive_failures
            .load(std::sync::atomic::Ordering::Relaxed),
    });
    if healthy {
        Json(body).into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
    }
}

async fn list_models(State(state): State<AppState>) -> Response {
    Json(json!({
        "object": "list",
        "data": [model_object(&state.info)],
    }))
    .into_response()
}

async fn get_model(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if id == state.info.model_name || id == state.info.model_dir {
        Json(model_object(&state.info)).into_response()
    } else {
        api_error(
            StatusCode::NOT_FOUND,
            format!("model '{id}' not found"),
            "invalid_request_error",
            Some("model_not_found"),
        )
    }
}

fn model_object(info: &EngineInfo) -> serde_json::Value {
    json!({
        "id": info.model_name,
        "object": "model",
        "created": info.created,
        "owned_by": info.impl_name,
    })
}

async fn stats(State(state): State<AppState>) -> Response {
    let m = state.metrics.lock().clone();
    Json(json!({
        "model": state.info.model_name,
        "model_dir": state.info.model_dir,
        "backend": state.info.backend,
        "device": state.info.device,
        "quant": state.info.quant,
        "ple_device": state.info.ple_device,
        "impl": state.info.impl_name,
        "vocab_size": state.info.vocab_size,
        "num_layers": state.info.num_layers,
        "total_params": state.info.total_params,
        "active_params": state.info.active_params,
        "max_num_seqs": state.info.max_num_seqs,
        "max_batch_tokens": state.info.max_batch_tokens,
        "max_prefill_chunk": state.info.max_prefill_chunk,
        "max_seq_len": state.info.max_seq_len,
        "num_blocks": state.info.num_blocks,
        "uptime_seconds": state.started.elapsed().as_secs_f64(),
        "requests_total": m.num_requests,
        "prompt_tokens_total": m.prompt_tokens,
        "generated_tokens_total": m.generated_tokens,
        "prefill_tokens_total": m.prefill_tokens,
        "decode_tokens_total": m.decode_tokens,
        "running_sequences": m.num_running,
        "waiting_sequences": m.num_waiting,
        "steps": m.steps,
        "total_step_seconds": m.total_step_secs,
        "decode_tps": m.total_tps(),
        "step_tps": m.step_tps(),
    }))
    .into_response()
}

async fn tokenize(State(state): State<AppState>, body: Bytes) -> Response {
    let value: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            return bad_request(
                format!("invalid JSON body: {e}"),
                Some("invalid_json"),
            )
        }
    };
    let text = match value.get("text").and_then(|v| v.as_str()) {
        Some(t) => t,
        None => {
            return bad_request(
                "missing required string field `text`",
                Some("invalid_request"),
            )
        }
    };
    let add_special = value
        .get("add_special")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    match state.tokenizer.encode(text, add_special) {
        Ok(tokens) => Json(json!({
            "tokens": tokens,
            "count": tokens.len(),
        }))
        .into_response(),
        Err(e) => bad_request(format!("tokenization failed: {e}"), Some("tokenization_error")),
    }
}

async fn metrics_text(State(state): State<AppState>) -> Response {
    use std::fmt::Write as _;

    let m = state.metrics.lock().clone();
    let info = &state.info;
    let uptime = state.started.elapsed().as_secs_f64();
    let mut out = String::with_capacity(2048);

    let _ = writeln!(
        out,
        "# HELP octallm_requests_total Total number of generation requests admitted."
    );
    let _ = writeln!(out, "# TYPE octallm_requests_total counter");
    let _ = writeln!(out, "octallm_requests_total {}", m.num_requests);

    let _ = writeln!(
        out,
        "# HELP octallm_generated_tokens_total Total number of tokens generated."
    );
    let _ = writeln!(out, "# TYPE octallm_generated_tokens_total counter");
    let _ = writeln!(out, "octallm_generated_tokens_total {}", m.generated_tokens);

    let _ = writeln!(
        out,
        "# HELP octallm_prompt_tokens_total Total number of prompt tokens processed."
    );
    let _ = writeln!(out, "# TYPE octallm_prompt_tokens_total counter");
    let _ = writeln!(out, "octallm_prompt_tokens_total {}", m.prompt_tokens);

    let _ = writeln!(out, "# HELP octallm_prefill_tokens_total Prefill tokens processed.");
    let _ = writeln!(out, "# TYPE octallm_prefill_tokens_total counter");
    let _ = writeln!(out, "octallm_prefill_tokens_total {}", m.prefill_tokens);

    let _ = writeln!(out, "# HELP octallm_decode_tokens_total Decode tokens processed.");
    let _ = writeln!(out, "# TYPE octallm_decode_tokens_total counter");
    let _ = writeln!(out, "octallm_decode_tokens_total {}", m.decode_tokens);

    let _ = writeln!(out, "# HELP octallm_running_sequences Sequences currently decoding.");
    let _ = writeln!(out, "# TYPE octallm_running_sequences gauge");
    let _ = writeln!(out, "octallm_running_sequences {}", m.num_running);

    let _ = writeln!(out, "# HELP octallm_waiting_sequences Sequences waiting for prefill.");
    let _ = writeln!(out, "# TYPE octallm_waiting_sequences gauge");
    let _ = writeln!(out, "octallm_waiting_sequences {}", m.num_waiting);

    let _ = writeln!(
        out,
        "# HELP octallm_decode_tps Generated tokens per second, averaged over the lifetime of the server."
    );
    let _ = writeln!(out, "# TYPE octallm_decode_tps gauge");
    let _ = writeln!(out, "octallm_decode_tps {:.3}", m.total_tps());

    let _ = writeln!(
        out,
        "# HELP octallm_model_info Per-engine-load information (always 1)."
    );
    let _ = writeln!(out, "# TYPE octallm_model_info gauge");
    let _ = writeln!(
        out,
        "octallm_model_info{{model=\"{}\",path=\"{}\",backend=\"{}\",device=\"{}\",quant=\"{}\",ple_device=\"{}\",impl=\"{}\"}} 1",
        prom_escape(&info.model_name),
        prom_escape(&info.model_dir),
        prom_escape(&info.backend),
        prom_escape(&info.device),
        prom_escape(&info.quant),
        prom_escape(&info.ple_device),
        prom_escape(&info.impl_name),
    );

    let _ = writeln!(out, "# HELP octallm_vocab_size Model vocabulary size.");
    let _ = writeln!(out, "# TYPE octallm_vocab_size gauge");
    let _ = writeln!(out, "octallm_vocab_size {}", info.vocab_size);

    let _ = writeln!(out, "# HELP octallm_max_num_seqs Configured sequence limit.");
    let _ = writeln!(out, "# TYPE octallm_max_num_seqs gauge");
    let _ = writeln!(out, "octallm_max_num_seqs {}", info.max_num_seqs);

    let _ = writeln!(out, "# HELP octallm_max_batch_tokens Configured batch-token limit.");
    let _ = writeln!(out, "# TYPE octallm_max_batch_tokens gauge");
    let _ = writeln!(out, "octallm_max_batch_tokens {}", info.max_batch_tokens);

    let _ = writeln!(out, "# HELP octallm_max_prefill_chunk Configured prefill chunk size.");
    let _ = writeln!(out, "# TYPE octallm_max_prefill_chunk gauge");
    let _ = writeln!(out, "octallm_max_prefill_chunk {}", info.max_prefill_chunk);

    let _ = writeln!(out, "# HELP octallm_max_seq_len Configured context length.");
    let _ = writeln!(out, "# TYPE octallm_max_seq_len gauge");
    let _ = writeln!(out, "octallm_max_seq_len {}", info.max_seq_len);

    let _ = writeln!(out, "# HELP octallm_num_blocks Configured KV-cache blocks.");
    let _ = writeln!(out, "# TYPE octallm_num_blocks gauge");
    let _ = writeln!(out, "octallm_num_blocks {}", info.num_blocks);

    let _ = writeln!(out, "# HELP octallm_uptime_seconds Server uptime.");
    let _ = writeln!(out, "# TYPE octallm_uptime_seconds gauge");
    let _ = writeln!(out, "octallm_uptime_seconds {uptime:.3}");

    let _ = writeln!(out, "# HELP octallm_model_total_params Total model parameters.");
    let _ = writeln!(out, "# TYPE octallm_model_total_params gauge");
    let _ = writeln!(out, "octallm_model_total_params {}", info.total_params);

    let _ = writeln!(out, "# HELP octallm_model_active_params Parameters active per token.");
    let _ = writeln!(out, "# TYPE octallm_model_active_params gauge");
    let _ = writeln!(out, "octallm_model_active_params {}", info.active_params);

    let mut resp = Response::new(Body::from(out));
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    resp
}

fn prom_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

async fn not_found() -> Response {
    api_error(
        StatusCode::NOT_FOUND,
        "not found",
        "invalid_request_error",
        Some("not_found"),
    )
}

// ---------------------------------------------------------------------------
// Shared response helpers
// ---------------------------------------------------------------------------

pub(crate) fn api_error(
    status: StatusCode,
    message: impl Into<String>,
    ty: &str,
    code: Option<&str>,
) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": ty,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

pub(crate) fn bad_request(message: impl Into<String>, code: Option<&str>) -> Response {
    api_error(StatusCode::BAD_REQUEST, message, "invalid_request_error", code)
}

pub(crate) fn parse_body<T: serde::de::DeserializeOwned>(
    body: &Bytes,
) -> std::result::Result<T, Response> {
    serde_json::from_slice(body).map_err(|e| {
        bad_request(
            format!("invalid JSON body: {e}"),
            Some("invalid_json"),
        )
    })
}

/// Maps an engine-side error string onto an OpenAI-style response.
pub(crate) fn engine_error_response(message: &str) -> Response {
    if message.contains("engine full") {
        api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            message,
            "server_error",
            Some("engine_overloaded"),
        )
    } else if message.contains("exceeds max_seq_len") {
        api_error(
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            Some("context_length_exceeded"),
        )
    } else {
        bad_request(message, Some("invalid_request"))
    }
}

pub(crate) fn submit(
    state: &AppState,
    request: octallm_engine::GenerateRequest,
) -> std::result::Result<tokio::sync::mpsc::UnboundedReceiver<worker::WorkerEvent>, Response> {
    let (tx, rx): (EventSender, _) = tokio::sync::mpsc::unbounded_channel();
    state
        .tx
        .send(WorkerMsg::Submit { request, events: tx })
        .map_err(|_| {
            api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "engine worker is not running",
                "server_error",
                Some("engine_unavailable"),
            )
        })?;
    Ok(rx)
}

// ---------------------------------------------------------------------------
// Signals
// ---------------------------------------------------------------------------

async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!("failed to install Ctrl-C handler: {e}");
            std::future::pending::<()>().await;
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                tracing::error!("failed to install SIGTERM handler: {e}");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    tracing::info!("shutdown signal received; draining requests");
}

/// Builds the SSE payload response headers (no buffering).
pub(crate) fn sse_response(body: Body) -> Response {
    let mut resp = Response::new(body);
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    resp.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp
}
