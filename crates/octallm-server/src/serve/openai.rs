//! OpenAI-compatible `/v1/chat/completions` and `/v1/completions`.
//!
//! Validation happens in the handler so client errors are reported as HTTP 400
//! before any stream starts; engine-side admission errors (context length, full
//! scheduler) are mapped when they arrive from the worker thread.

use super::{
    api_error, bad_request, engine_error_response, parse_body, sse_response, submit, AppState,
    DEFAULT_MAX_TOKENS,
};
use crate::util::{short_id, unix_now, SamplingOverrides};
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures::Stream;
use octallm_core::chat_template::{render, ChatMessage, TemplateOptions, ToolCall};
use octallm_core::sampling::SampleParams;
use octallm_engine::{Event, FinishReason, GenerateRequest};
use serde_json::{json, Value};
use super::worker::WorkerEvent;

// ---------------------------------------------------------------------------
// Request schemas
// ---------------------------------------------------------------------------

#[derive(Debug, serde::Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<RawMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub logprobs: Option<bool>,
}

#[derive(Debug, serde::Deserialize)]
pub struct RawMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Value>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

#[derive(Debug, Default, serde::Deserialize)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub thinking: Option<bool>,
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(untagged)]
pub enum StopSpec {
    One(String),
    Many(Vec<String>),
}

impl StopSpec {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopSpec::One(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            StopSpec::Many(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Debug, serde::Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: PromptSpec,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub n: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub ignore_eos: Option<bool>,
}

/// Legacy completions accept a string, token ids, or a list of strings.
#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
pub enum PromptSpec {
    Ids(Vec<u32>),
    Texts(Vec<String>),
    Text(String),
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

pub async fn chat_completions(State(state): State<AppState>, body: Bytes) -> Response {
    let req: ChatCompletionRequest = match parse_body(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Some(n) = req.n {
        if n != 1 {
            return bad_request(
                format!("only n=1 is supported (got n={n})"),
                Some("unsupported_value"),
            );
        }
    }
    if req.messages.is_empty() {
        return bad_request("messages must not be empty", Some("invalid_messages"));
    }

    let overrides = sampling_overrides(
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
    );
    if let Err(e) = overrides.validate() {
        return bad_request(format!("{e}"), Some("invalid_request"));
    }
    let stops = req.stop.clone().map(StopSpec::into_vec).unwrap_or_default();
    let ignore_eos = req.ignore_eos.unwrap_or(false);

    // ---- chat template ----
    let mut messages: Vec<ChatMessage> = Vec::with_capacity(req.messages.len());
    for raw in &req.messages {
        match message_from_raw(raw) {
            Ok(m) => messages.push(m),
            Err(e) => return bad_request(e, Some("invalid_messages")),
        }
    }
    let thinking = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.enable_thinking.or(k.thinking))
        .unwrap_or(true);
    let template_opts = TemplateOptions {
        add_generation_prompt: true,
        thinking,
        default_system: None,
        tools: req.tools.clone().unwrap_or_default(),
    };
    let rendered = render(&messages, &template_opts);

    let prompt_tokens = match state.tokenizer.encode(&rendered, false) {
        Ok(tokens) => tokens,
        Err(e) => {
            return bad_request(
                format!("tokenization failed: {e}"),
                Some("tokenization_error"),
            )
        }
    };

    let max_new = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    let gen_request = match build_request(
        &state,
        prompt_tokens,
        max_new,
        overrides.resolve(),
        stops,
        ignore_eos,
    ) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let events = match submit(&state, gen_request) {
        Ok(rx) => rx,
        Err(resp) => return resp,
    };

    let id = short_id("chatcmpl-");
    let created = unix_now();
    let model = req.model.clone().unwrap_or_else(|| state.info.model_name.clone());

    if req.stream {
        let stream = sse_stream(events, true, id, created, model);
        sse_response(Body::from_stream(stream))
    } else {
        match collect(events).await {
            Ok(done) => Json(chat_response_json(&id, created, &model, &done)).into_response(),
            Err(resp) => resp,
        }
    }
}

pub async fn completions(State(state): State<AppState>, body: Bytes) -> Response {
    let req: CompletionRequest = match parse_body(&body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Some(n) = req.n {
        if n != 1 {
            return bad_request(
                format!("only n=1 is supported (got n={n})"),
                Some("unsupported_value"),
            );
        }
    }

    let overrides = sampling_overrides(
        req.temperature,
        req.top_p,
        req.top_k,
        req.min_p,
        req.presence_penalty,
        req.frequency_penalty,
        req.repetition_penalty,
        req.seed,
    );
    if let Err(e) = overrides.validate() {
        return bad_request(format!("{e}"), Some("invalid_request"));
    }
    let stops = req.stop.clone().map(StopSpec::into_vec).unwrap_or_default();
    let ignore_eos = req.ignore_eos.unwrap_or(false);

    let prompt_tokens = match &req.prompt {
        PromptSpec::Text(text) => match state.tokenizer.encode(text, false) {
            Ok(tokens) => tokens,
            Err(e) => {
                return bad_request(
                    format!("tokenization failed: {e}"),
                    Some("tokenization_error"),
                )
            }
        },
        PromptSpec::Ids(ids) => ids.clone(),
        PromptSpec::Texts(texts) => {
            if texts.len() != 1 {
                return bad_request(
                    "batch prompts are not supported; provide a single prompt string",
                    Some("unsupported_value"),
                );
            }
            match state.tokenizer.encode(&texts[0], false) {
                Ok(tokens) => tokens,
                Err(e) => {
                    return bad_request(
                        format!("tokenization failed: {e}"),
                        Some("tokenization_error"),
                    )
                }
            }
        }
    };

    let max_new = req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS);
    let gen_request = match build_request(
        &state,
        prompt_tokens,
        max_new,
        overrides.resolve(),
        stops,
        ignore_eos,
    ) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let events = match submit(&state, gen_request) {
        Ok(rx) => rx,
        Err(resp) => return resp,
    };

    let id = short_id("cmpl-");
    let created = unix_now();
    let model = req.model.clone().unwrap_or_else(|| state.info.model_name.clone());

    if req.stream {
        let stream = sse_stream(events, false, id, created, model);
        sse_response(Body::from_stream(stream))
    } else {
        match collect(events).await {
            Ok(done) => Json(completion_response_json(&id, created, &model, &done)).into_response(),
            Err(resp) => resp,
        }
    }
}

// ---------------------------------------------------------------------------
// Request building
// ---------------------------------------------------------------------------

fn sampling_overrides(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    seed: Option<u64>,
) -> SamplingOverrides {
    SamplingOverrides {
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        seed,
    }
}

fn build_request(
    state: &AppState,
    prompt_tokens: Vec<u32>,
    max_new_tokens: usize,
    sampling: SampleParams,
    stop_strings: Vec<String>,
    ignore_eos: bool,
) -> std::result::Result<GenerateRequest, Response> {
    if prompt_tokens.is_empty() {
        return Err(bad_request(
            "prompt is empty after tokenization",
            Some("empty_prompt"),
        ));
    }
    if max_new_tokens == 0 {
        return Err(bad_request(
            "max_tokens must be >= 1",
            Some("unsupported_value"),
        ));
    }
    if prompt_tokens.len() >= state.info.max_seq_len {
        return Err(bad_request(
            format!(
                "prompt ({} tokens) exceeds the configured max_seq_len ({})",
                prompt_tokens.len(),
                state.info.max_seq_len
            ),
            Some("context_length_exceeded"),
        ));
    }
    // Clients routinely send huge `max_tokens` values (128000 is common). Clamp
    // the *generation* budget to what is left instead of rejecting the request;
    // the client sees a normal completion with finish_reason="length".
    let remaining = state.info.max_seq_len - prompt_tokens.len();
    let max_new_tokens = max_new_tokens.min(remaining).max(1);
    Ok(GenerateRequest {
        prompt_tokens,
        max_new_tokens,
        sampling,
        stop_ids: Vec::new(),
        stop_strings,
        eos_ids: state.tokenizer.eos_ids.clone(),
        ignore_eos,
        cancel: None,
    })
}

fn message_from_raw(raw: &RawMessage) -> std::result::Result<ChatMessage, String> {
    if raw.role.is_empty() {
        return Err("message role must not be empty".to_string());
    }
    let content = match &raw.content {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for part in parts {
                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    text.push_str(t);
                } else if let Some(s) = part.as_str() {
                    text.push_str(s);
                }
            }
            Some(text)
        }
        Some(Value::Object(obj)) => obj
            .get("text")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        Some(other) => Some(other.to_string()),
    };

    let mut tool_calls = Vec::new();
    if let Some(Value::Array(list)) = &raw.tool_calls {
        for tc in list {
            let function = tc.get("function");
            let name = function
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let arguments = match function.and_then(|f| f.get("arguments")) {
                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                    .unwrap_or_else(|_| Value::String(s.clone())),
                Some(v) => v.clone(),
                None => Value::Null,
            };
            tool_calls.push(ToolCall { name: name.to_string(), arguments });
        }
    }

    Ok(ChatMessage {
        role: raw.role.clone(),
        content,
        tool_calls,
        name: raw.name.clone(),
    })
}

// ---------------------------------------------------------------------------
// Completion collection (non-streaming)
// ---------------------------------------------------------------------------

struct CompletionResult {
    text: String,
    finish: &'static str,
    prompt_tokens: usize,
    completion_tokens: usize,
}

async fn collect(
    mut events: tokio::sync::mpsc::UnboundedReceiver<WorkerEvent>,
) -> std::result::Result<CompletionResult, Response> {
    while let Some(event) = events.recv().await {
        match event {
            WorkerEvent::Engine(Event::Done {
                finish_reason,
                text,
                num_prompt_tokens,
                num_gen_tokens,
            }) => {
                if finish_reason == FinishReason::Abort {
                    return Err(api_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "generation aborted (server is shutting down)",
                        "server_error",
                        Some("aborted"),
                    ));
                }
                return Ok(CompletionResult {
                    text,
                    finish: finish_name(finish_reason),
                    prompt_tokens: num_prompt_tokens,
                    completion_tokens: num_gen_tokens,
                });
            }
            WorkerEvent::Engine(Event::Delta { .. }) => {}
            WorkerEvent::Error(message) => return Err(engine_error_response(&message)),
        }
    }
    Err(api_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "engine closed the response channel without a completion",
        "server_error",
        Some("internal_error"),
    ))
}

fn finish_name(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::Abort => "stop",
    }
}

fn chat_response_json(id: &str, created: u64, model: &str, done: &CompletionResult) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": done.text },
            "finish_reason": done.finish,
        }],
        "usage": {
            "prompt_tokens": done.prompt_tokens,
            "completion_tokens": done.completion_tokens,
            "total_tokens": done.prompt_tokens + done.completion_tokens,
        },
    })
}

fn completion_response_json(id: &str, created: u64, model: &str, done: &CompletionResult) -> Value {
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "text": done.text,
            "logprobs": Value::Null,
            "finish_reason": done.finish,
        }],
        "usage": {
            "prompt_tokens": done.prompt_tokens,
            "completion_tokens": done.completion_tokens,
            "total_tokens": done.prompt_tokens + done.completion_tokens,
        },
    })
}

// ---------------------------------------------------------------------------
// Streaming (SSE)
// ---------------------------------------------------------------------------

type SseItem = Result<Bytes, std::io::Error>;

fn ok_item(bytes: Bytes) -> SseItem {
    Ok(bytes)
}

fn sse_bytes(value: &Value) -> Bytes {
    let text = serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string());
    Bytes::from(format!("data: {text}\n\n"))
}

struct SseStream {
    events: tokio::sync::mpsc::UnboundedReceiver<WorkerEvent>,
    chat: bool,
    id: String,
    created: u64,
    model: String,
    role_sent: bool,
    final_sent: bool,
    done_sent: bool,
    engine_done: bool,
    error: Option<String>,
    finish: String,
    prompt_tokens: usize,
    completion_tokens: usize,
}

fn sse_stream(
    events: tokio::sync::mpsc::UnboundedReceiver<WorkerEvent>,
    chat: bool,
    id: String,
    created: u64,
    model: String,
) -> impl Stream<Item = SseItem> + Send + 'static {
    let init = SseStream {
        events,
        chat,
        id,
        created,
        model,
        role_sent: false,
        final_sent: false,
        done_sent: false,
        engine_done: false,
        error: None,
        finish: "stop".to_string(),
        prompt_tokens: 0,
        completion_tokens: 0,
    };

    futures::stream::unfold(init, |mut s: SseStream| async move {
        loop {
            if s.done_sent {
                return None;
            }

            if !s.role_sent {
                s.role_sent = true;
                let chunk = if s.chat {
                    json!({
                        "id": s.id,
                        "object": "chat.completion.chunk",
                        "created": s.created,
                        "model": s.model,
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant" },
                            "finish_reason": Value::Null,
                        }],
                    })
                } else {
                    json!({
                        "id": s.id,
                        "object": "text_completion",
                        "created": s.created,
                        "model": s.model,
                        "choices": [{
                            "index": 0,
                            "text": "",
                            "finish_reason": Value::Null,
                        }],
                    })
                };
                return Some((ok_item(sse_bytes(&chunk)), s));
            }

            if s.engine_done {
                if !s.final_sent {
                    s.final_sent = true;
                    let chunk = match &s.error {
                        Some(err) => json!({
                            "error": {
                                "message": err,
                                "type": "server_error",
                                "code": "internal_error",
                            }
                        }),
                        None => final_chunk(&s),
                    };
                    return Some((ok_item(sse_bytes(&chunk)), s));
                }
                s.done_sent = true;
                return Some((ok_item(Bytes::from_static(b"data: [DONE]\n\n")), s));
            }

            // Keep-alive: a 1 M-token prefill can take minutes before the first
            // token exists. Without a periodic byte, proxies and clients time the
            // connection out. An SSE comment is ignored by every OpenAI client.
            let received = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                s.events.recv(),
            )
            .await;
            let received = match received {
                Ok(v) => v,
                Err(_) => {
                    return Some((ok_item(Bytes::from_static(b": keep-alive\n\n")), s));
                }
            };
            match received {
                Some(WorkerEvent::Engine(Event::Delta { text, .. })) => {
                    let chunk = if s.chat {
                        json!({
                            "id": s.id,
                            "object": "chat.completion.chunk",
                            "created": s.created,
                            "model": s.model,
                            "choices": [{
                                "index": 0,
                                "delta": { "content": text },
                                "finish_reason": Value::Null,
                            }],
                        })
                    } else {
                        json!({
                            "id": s.id,
                            "object": "text_completion",
                            "created": s.created,
                            "model": s.model,
                            "choices": [{
                                "index": 0,
                                "text": text,
                                "finish_reason": Value::Null,
                            }],
                        })
                    };
                    return Some((ok_item(sse_bytes(&chunk)), s));
                }
                Some(WorkerEvent::Engine(Event::Done {
                    finish_reason,
                    num_prompt_tokens,
                    num_gen_tokens,
                    ..
                })) => {
                    if finish_reason == FinishReason::Abort {
                        s.error = Some("generation aborted (server is shutting down)".to_string());
                    }
                    s.finish = finish_name(finish_reason).to_string();
                    s.prompt_tokens = num_prompt_tokens;
                    s.completion_tokens = num_gen_tokens;
                    s.engine_done = true;
                    continue;
                }
                Some(WorkerEvent::Error(message)) => {
                    s.error = Some(message);
                    s.engine_done = true;
                    continue;
                }
                None => {
                    if s.error.is_none() {
                        s.error = Some("engine worker stopped".to_string());
                    }
                    s.engine_done = true;
                    continue;
                }
            }
        }
    })
}

fn final_chunk(s: &SseStream) -> Value {
    let usage = json!({
        "prompt_tokens": s.prompt_tokens,
        "completion_tokens": s.completion_tokens,
        "total_tokens": s.prompt_tokens + s.completion_tokens,
    });
    if s.chat {
        json!({
            "id": s.id,
            "object": "chat.completion.chunk",
            "created": s.created,
            "model": s.model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": s.finish,
            }],
            "usage": usage,
        })
    } else {
        json!({
            "id": s.id,
            "object": "text_completion",
            "created": s.created,
            "model": s.model,
            "choices": [{
                "index": 0,
                "text": "",
                "finish_reason": s.finish,
            }],
            "usage": usage,
        })
    }
}
