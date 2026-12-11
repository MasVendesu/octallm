//! Request scheduling and the continuous-batching generation loop.
//!
//! Scheduling model (vLLM-style, simplified):
//!
//! * Every sequence owns a slot (a fixed index into the per-sequence state arrays)
//!   and KV pages allocated lazily from a shared pool.
//! * Each step builds one token batch. Every active sequence contributes exactly
//!   one contiguous chunk: one token when decoding, up to `max_prefill_chunk`
//!   tokens while prefilling.
//! * Tokens are laid out sequence-major, which the PLE / conv / delta-rule kernels
//!   rely on to process each sequence's tokens in order.
//! * Logits are reduced to a top-128 candidate list on the device; the host
//!   finishes sampling (temperature, top-p, min-p, penalties).

use crate::backend::{SampleParams, TokenMeta};
use crate::model::{Model, TOPK_LOGITS};
use anyhow::{bail, Result};
use octallm_core::sampling::{sample, Rng};
use octallm_core::tokenizer::Tokenizer;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub max_batch_tokens: usize,
    pub max_num_seqs: usize,
    pub max_prefill_chunk: usize,
    pub max_seq_len: usize,
    pub seed: u64,
    pub stop: Vec<String>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            max_batch_tokens: 2048,
            max_num_seqs: 16,
            max_prefill_chunk: 512,
            max_seq_len: 32768,
            seed: 0x5EED_1234,
            stop: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GenerateRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_new_tokens: usize,
    pub sampling: SampleParams,
    pub stop_ids: Vec<u32>,
    pub stop_strings: Vec<String>,
    pub eos_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// Set by the server when the client goes away: the scheduler aborts the
    /// sequence on the next step instead of generating tokens nobody reads.
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

#[derive(Debug, Clone)]
pub enum Event {
    Delta { text: String, token_id: u32 },
    Done { finish_reason: FinishReason, text: String, num_prompt_tokens: usize, num_gen_tokens: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Abort,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Abort => "abort",
        }
    }
}

pub type EventSink = Box<dyn FnMut(Event) + Send>;

struct Seq {
    id: u64,
    slot: usize,
    tokens: Vec<u32>,
    num_prompt: usize,
    num_generated: usize,
    prefilled: usize,
    max_new: usize,
    sampling: SampleParams,
    stop_ids: Vec<u32>,
    stop_strings: Vec<String>,
    eos_ids: Vec<u32>,
    ignore_eos: bool,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    rng: Rng,
    counts: HashMap<u32, u32>,
    text: String,
    pending_delta: String,
    finished: bool,
    sink: Option<EventSink>,
    #[allow(dead_code)]
    created_at: std::time::Instant,
    first_token_at: Option<std::time::Instant>,
}

#[derive(Debug, Default, Clone)]
pub struct Metrics {
    pub num_requests: u64,
    pub num_running: usize,
    pub num_waiting: usize,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub steps: u64,
    pub total_step_secs: f64,
    pub last_step_tokens: usize,
    pub last_step_secs: f64,
}

impl Metrics {
    pub fn total_tps(&self) -> f64 {
        if self.total_step_secs > 0.0 {
            self.generated_tokens as f64 / self.total_step_secs
        } else {
            0.0
        }
    }
    pub fn step_tps(&self) -> f64 {
        if self.last_step_secs > 0.0 {
            self.last_step_tokens as f64 / self.last_step_secs
        } else {
            0.0
        }
    }
}

pub struct Engine {
    pub model: Model,
    pub tok: Arc<Tokenizer>,
    pub cfg: EngineConfig,
    seqs: Vec<Option<Seq>>,
    free_slots: Vec<usize>,
    waiting: VecDeque<u64>,
    running: Vec<u64>,
    next_id: u64,
    pub metrics: Metrics,
    batch_tokens: Vec<u32>,
    pairs: Vec<(u32, u32)>,
    last_rows: Vec<u32>,
    meta: TokenMeta,
    trace: bool,
}

#[derive(Debug, Clone, Copy)]
struct Chunk {
    id: u64,
    start: usize,
    count: usize,
}

impl Engine {
    pub fn new(model: Model, tok: Arc<Tokenizer>, cfg: EngineConfig) -> Self {
        let nslots = model.num_slots;
        let mut free_slots: Vec<usize> = (0..nslots).collect();
        free_slots.reverse();
        Engine {
            model,
            tok,
            cfg,
            seqs: (0..nslots).map(|_| None).collect(),
            free_slots,
            waiting: VecDeque::new(),
            running: Vec::new(),
            next_id: 1,
            metrics: Metrics::default(),
            batch_tokens: Vec::new(),
            pairs: Vec::new(),
            last_rows: Vec::new(),
            meta: TokenMeta::default(),
            trace: std::env::var("OCTALLM_TRACE").is_ok(),
        }
    }

    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    pub fn add_request(&mut self, req: GenerateRequest, sink: EventSink) -> Result<u64> {
        if req.prompt_tokens.is_empty() {
            bail!("empty prompt");
        }
        if req.max_new_tokens == 0 {
            bail!("max_new_tokens must be > 0");
        }
        if req.prompt_tokens.len() + req.max_new_tokens > self.cfg.max_seq_len {
            bail!(
                "prompt ({}) + max_new_tokens ({}) exceeds max_seq_len ({})",
                req.prompt_tokens.len(),
                req.max_new_tokens,
                self.cfg.max_seq_len
            );
        }
        let slot = self.free_slots.pop().ok_or_else(|| {
            anyhow::anyhow!(
                "engine full: {} sequences already in flight",
                self.cfg.max_num_seqs
            )
        })?;
        let id = self.next_id;
        self.next_id += 1;
        let mut counts = HashMap::with_capacity(req.prompt_tokens.len());
        for &t in &req.prompt_tokens {
            *counts.entry(t).or_insert(0u32) += 1;
        }
        let rng = Rng::new(self.cfg.seed ^ id.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        self.seqs[slot] = Some(Seq {
            id,
            slot,
            tokens: req.prompt_tokens,
            num_prompt: 0,
            num_generated: 0,
            prefilled: 0,
            max_new: req.max_new_tokens,
            sampling: req.sampling,
            stop_ids: req.stop_ids,
            stop_strings: {
                let mut v = req.stop_strings;
                v.extend(self.cfg.stop.iter().cloned());
                v.retain(|s| !s.is_empty());
                v
            },
            eos_ids: req.eos_ids,
            ignore_eos: req.ignore_eos,
            cancel: req.cancel,
            rng,
            counts,
            text: String::new(),
            pending_delta: String::new(),
            finished: false,
            sink: Some(sink),
            created_at: std::time::Instant::now(),
            first_token_at: None,
        });
        self.seqs[slot].as_mut().unwrap().num_prompt = self.seqs[slot].as_ref().unwrap().tokens.len();
        self.waiting.push_back(id);
        self.metrics.num_requests += 1;
        if self.trace {
            tracing::debug!("admitted seq {id} slot {slot}");
        }
        Ok(id)
    }

    fn slot_of(&self, id: u64) -> Option<usize> {
        self.seqs
            .iter()
            .position(|s| s.as_ref().map(|s| s.id == id).unwrap_or(false))
    }
    fn seq(&self, id: u64) -> &Seq {
        &self.seqs[self.slot_of(id).expect("seq")].as_ref().unwrap()
    }
    fn seq_mut(&mut self, id: u64) -> &mut Seq {
        let s = self.slot_of(id).expect("seq");
        self.seqs[s].as_mut().unwrap()
    }

    /// Cancels sequences whose client disappeared.
    fn reap_cancelled(&mut self) {
        let running = self.running.clone();
        for id in running {
            let cancelled = self
                .seq(id)
                .cancel
                .as_ref()
                .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
                .unwrap_or(false);
            if cancelled {
                let seq = self.seq_mut(id);
                seq.finished = true;
                let text = seq.text.clone();
                let (np, ng) = (seq.num_prompt, seq.num_generated);
                if let Some(mut sink) = seq.sink.take() {
                    sink(Event::Done {
                        finish_reason: FinishReason::Abort,
                        text,
                        num_prompt_tokens: np,
                        num_gen_tokens: ng,
                    });
                }
                if self.trace {
                    tracing::debug!("seq {id} cancelled by client");
                }
            }
        }
    }

    /// Plans the chunks for this step.
    fn plan(&mut self) -> (Vec<Chunk>, VecDeque<u64>) {
        let mut budget = self.cfg.max_batch_tokens;
        let mut chunks: Vec<Chunk> = Vec::new();
        // decodes first: they must not be starved
        let mut remaining_running: Vec<u64> = Vec::new();
        for &id in &self.running {
            let s = self.seq(id);
            if s.finished {
                continue;
            }
            if s.prefilled < s.num_prompt {
                remaining_running.push(id);
                continue;
            }
            if budget == 0 {
                remaining_running.push(id);
                continue;
            }
            chunks.push(Chunk { id, start: s.tokens.len() - 1, count: 1 });
            remaining_running.push(id);
            budget -= 1;
        }
        // prefills
        let mut waiting = VecDeque::new();
        let mut promoted: Vec<u64> = Vec::new();
        while let Some(id) = self.waiting.pop_front() {
            let s = self.seq(id);
            let remaining = s.num_prompt - s.prefilled;
            let chunk = remaining.min(self.cfg.max_prefill_chunk).min(budget);
            if chunk == 0 {
                waiting.push_back(id);
                continue;
            }
            chunks.push(Chunk { id, start: s.prefilled, count: chunk });
            budget -= chunk;
            promoted.push(id);
        }
        for &id in &promoted {
            let s = self.seq_mut(id);
            s.prefilled += chunks.iter().find(|c| c.id == id).map(|c| c.count).unwrap_or(0);
            if s.prefilled == s.num_prompt {
                remaining_running.push(id);
            } else {
                waiting.push_back(id);
            }
        }
        remaining_running.sort_unstable();
        remaining_running.dedup();
        self.running = remaining_running;
        (chunks, waiting)
    }

    fn build_batch(&mut self, chunks: &[Chunk]) -> Result<()> {
        self.batch_tokens.clear();
        self.pairs.clear();
        self.last_rows.clear();
        self.meta.clear();
        let eos = self.model.geom.ple_eos_token;
        for c in chunks {
            // reserve KV pages for the chunk
            let slots = self.model.backend.slot_map(self.model.cache, self.seq(c.id).slot, c.start, c.count)?;
            let seq_slot = self.seq(c.id).slot as u32;
            for k in 0..c.count {
                let pos = c.start + k;
                let (tok, p2, p1) = {
                    let s = self.seq(c.id);
                    let (p2, p1) = pair_at(&s.tokens, pos, eos);
                    (s.tokens[pos], p2, p1)
                };
                self.batch_tokens.push(tok);
                self.pairs.push((p2, p1));
                self.meta.seq_of_token.push(seq_slot);
                self.meta.pos_of_token.push(pos as u32);
                self.meta.slot_of_token.push(slots[k]);
                self.meta.kv_len_of_token.push((pos + 1) as u32);
            }
            self.meta.tokens_per_seq.push(c.count as u32);
            self.last_rows.push((self.batch_tokens.len() - 1) as u32);
        }
        Ok(())
    }

    /// One scheduling step. Returns the number of tokens in the batch.
    pub fn step(&mut self) -> Result<usize> {
        self.model.backend.attach_thread();
        self.reap_cancelled();
        let (chunks, waiting) = self.plan();
        self.waiting = waiting;
        let n = chunks.iter().map(|c| c.count).sum::<usize>();
        if n == 0 {
            return Ok(0);
        }
        self.build_batch(&chunks)?;
        let t0 = std::time::Instant::now();
        self.model.forward(&self.meta, &self.batch_tokens, &self.pairs, &self.last_rows)?;
        let elapsed_prefill = t0.elapsed().as_secs_f64();

        // sample for every chunk that finished its prompt
        let (vals, ids) = self.model.read_topk(chunks.len());
        for (i, c) in chunks.iter().enumerate() {
            let complete = {
                let s = self.seq(c.id);
                s.prefilled == s.num_prompt && !s.finished
            };
            if !complete {
                self.metrics.prefill_tokens += c.count as u64;
                continue;
            }
            if c.count > 1 || self.seq(c.id).num_generated == 0 {
                self.metrics.prefill_tokens += c.count as u64;
            } else {
                self.metrics.decode_tokens += 1;
            }
            let base = i * TOPK_LOGITS;
            self.sample_for(c.id, &vals[base..base + TOPK_LOGITS], &ids[base..base + TOPK_LOGITS])?;
        }

        self.metrics.steps += 1;
        self.metrics.total_step_secs += elapsed_prefill;
        self.metrics.last_step_secs = t0.elapsed().as_secs_f64();
        self.metrics.last_step_tokens = n;
        self.retire_finished();
        self.metrics.num_running = self.running.len();
        self.metrics.num_waiting = self.waiting.len();
        Ok(n)
    }

    fn sample_for(&mut self, id: u64, vals: &[f32], ids: &[u32]) -> Result<()> {
        // ---- decide the token ----
        let tokenizer = self.tok.clone();
        let (tok, delta, done_with) = {
            let seq = self.seq_mut(id);
            let tok = sample(vals, ids, &seq.sampling, &seq.counts, &mut seq.rng);
            seq.num_generated += 1;
            seq.tokens.push(tok);
            *seq.counts.entry(tok).or_insert(0) += 1;
            if seq.first_token_at.is_none() {
                seq.first_token_at = Some(std::time::Instant::now());
            }
            let gen = &seq.tokens[seq.num_prompt..];
            let full = tokenizer.decode(gen, true);
            let delta = if full.starts_with(&seq.text) {
                full[seq.text.len()..].to_string()
            } else {
                full.clone()
            };
            seq.text = full;
            seq.pending_delta.push_str(&delta);
            let mut reason: Option<FinishReason> = None;
            if (!seq.ignore_eos && seq.eos_ids.contains(&tok)) || seq.stop_ids.contains(&tok) {
                reason = Some(FinishReason::Stop);
            } else if seq.num_generated >= seq.max_new
                || seq.tokens.len() >= self.cfg.max_seq_len
            {
                reason = Some(FinishReason::Length);
            }
            (tok, delta, reason)
        };
        let _ = delta;

        // ---- stop strings ----
        let mut reason = done_with;
        if reason.is_none() {
            let seq = self.seq(id);
            let hit = seq
                .stop_strings
                .clone()
                .into_iter()
                .filter_map(|s| seq.text.find(&s).map(|p| (p, s)))
                .min_by_key(|(p, _)| *p);
            if let Some((pos, _s)) = hit {
                let seq = self.seq_mut(id);
                let keep = seq.text[..pos].to_string();
                seq.pending_delta = keep.clone();
                seq.text = keep;
                reason = Some(FinishReason::Stop);
            }
        }

        if std::env::var("OCTALLM_DEBUG_GEN").is_ok() {
            let s = self.seq(id);
            eprintln!("[sample] seq {id} gen={} max={} reason={:?} tokens={}", s.num_generated, s.max_new, reason, s.tokens.len());
        }
        let seq = self.seq_mut(id);
        if let Some(r) = reason {
            seq.finished = true;
            let delta = std::mem::take(&mut seq.pending_delta);
            let text = seq.text.clone();
            let (np, ng) = (seq.num_prompt, seq.num_generated);
            if let Some(mut sink) = seq.sink.take() {
                if !delta.is_empty() {
                    sink(Event::Delta { text: delta, token_id: tok });
                }
                if r != FinishReason::Abort {
                    self.metrics.generated_tokens += ng as u64;
                    self.metrics.prompt_tokens += np as u64;
                }
                sink(Event::Done {
                    finish_reason: r,
                    text,
                    num_prompt_tokens: np,
                    num_gen_tokens: ng,
                });
            }
        } else {
            let delta = std::mem::take(&mut seq.pending_delta);
            if !delta.is_empty() {
                if let Some(sink) = seq.sink.as_mut() {
                    sink(Event::Delta { text: delta, token_id: tok });
                }
            }
        }
        Ok(())
    }

    fn retire_finished(&mut self) {
        let mut keep = Vec::with_capacity(self.running.len());
        for &id in &self.running {
            let Some(slot) = self.slot_of(id) else { continue };
            let finished = self.seqs[slot].as_ref().map(|s| s.finished).unwrap_or(true);
            if finished {
                self.model.release(slot);
                self.seqs[slot] = None;
                self.free_slots.push(slot);
            } else {
                keep.push(id);
            }
        }
        self.running = keep;
    }

    pub fn abort_all(&mut self) {
        let ids: Vec<u64> = self.running.iter().chain(self.waiting.iter()).copied().collect();
        for id in ids {
            let Some(slot) = self.slot_of(id) else { continue };
            let mut seq = self.seqs[slot].take().unwrap();
            if let Some(mut sink) = seq.sink.take() {
                sink(Event::Done {
                    finish_reason: FinishReason::Abort,
                    text: seq.text.clone(),
                    num_prompt_tokens: seq.num_prompt,
                    num_gen_tokens: seq.num_generated,
                });
            }
            self.model.release(slot);
            self.free_slots.push(slot);
        }
        self.running.clear();
        self.waiting.clear();
    }

    /// Blocking single-request generation (CLI / tests).
    pub fn generate_blocking(&mut self, req: GenerateRequest) -> Result<(String, usize, usize)> {
        let (tx, rx) = std::sync::mpsc::channel::<Event>();
        let sink: EventSink = Box::new(move |ev: Event| {
            let _ = tx.send(ev);
        });
        self.add_request(req, sink)?;
        let mut text = String::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(24 * 3600);
        loop {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    Event::Delta { text: d, .. } => text.push_str(&d),
                    Event::Done { text: t, num_prompt_tokens, num_gen_tokens, finish_reason } => {
                        if finish_reason == FinishReason::Abort {
                            bail!("request aborted");
                        }
                        return Ok((t, num_prompt_tokens, num_gen_tokens));
                    }
                }
            }
            if std::env::var("OCTALLM_DEBUG_GEN").is_ok() {
                eprintln!(
                    "[gen] running={} waiting={} metrics_steps={} text_len={}",
                    self.running.len(),
                    self.waiting.len(),
                    self.metrics.steps,
                    text.len()
                );
            }
            if !self.has_work() {
                // give queued sinks a last chance
                while let Ok(ev) = rx.try_recv() {
                    if let Event::Done { text: t, num_prompt_tokens, num_gen_tokens, .. } = ev {
                        return Ok((t, num_prompt_tokens, num_gen_tokens));
                    }
                }
                return Ok((text, 0, 0));
            }
            if std::time::Instant::now() > deadline {
                bail!("generation timed out");
            }
            self.step()?;
        }
    }
}

fn pair_at(tokens: &[u32], pos: usize, eos: u32) -> (u32, u32) {
    let prev1 = if pos >= 1 { tokens[pos - 1] } else { eos };
    let prev2 = if pos >= 2 { tokens[pos - 2] } else { eos };
    (prev2, prev1)
}
