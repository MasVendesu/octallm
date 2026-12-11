//! `octallm bench` — offline throughput benchmark (prefill + batched decode).

use crate::util::{load_engine_parts, LoadTuning, ModelArgs};
use anyhow::{bail, Context, Result};
use clap::Args as ClapArgs;
use octallm_core::sampling::SampleParams;
use octallm_engine::{Engine, EngineConfig, Event, GenerateRequest};
use parking_lot::Mutex;
use std::sync::Arc;
use std::time::Instant;

/// A paragraph that tokenizes to a few tokens and repeats without meaningful
/// structure; the goal is to fill the context with realistic token ids.
const SAMPLE_TEXT: &str = "The quick brown fox jumps over the lazy dog. Pack my box with five dozen \
liquor jugs. How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. \
The five boxing wizards jump quickly. Jackdaws love my big sphinx of quartz. \
We promptly judged antique ivory buckles for the next prize. A very bad quack might jinx zippy fowls.";

#[derive(Debug, ClapArgs)]
pub struct BenchArgs {
    #[command(flatten)]
    pub model_args: ModelArgs,

    /// Number of concurrent sequences to decode.
    #[arg(long, default_value_t = 1)]
    pub batch: usize,
    /// Number of tokens to generate per sequence.
    #[arg(long = "gen-len", default_value_t = 128)]
    pub gen_len: usize,
    /// Number of prompt tokens per sequence.
    #[arg(long = "prompt-len", default_value_t = 512)]
    pub prompt_len: usize,
    #[arg(long = "max-batch-tokens", default_value_t = 2048)]
    pub max_batch_tokens: usize,
    #[arg(long = "max-num-seqs", default_value_t = 16)]
    pub max_num_seqs: usize,
    #[arg(long = "max-seq-len", default_value_t = 32768)]
    pub max_seq_len: usize,
    #[arg(long = "num-blocks", default_value_t = 4096)]
    pub num_blocks: usize,
    /// Ignore end-of-sequence tokens (forces exactly --gen-len tokens/stream).
    #[arg(long = "ignore-eos")]
    pub ignore_eos: bool,
}

pub fn run(args: &BenchArgs, verbose: bool) -> Result<()> {
    if args.batch == 0 {
        bail!("--batch must be > 0");
    }
    if args.gen_len == 0 {
        bail!("--gen-len must be > 0");
    }
    if args.prompt_len == 0 {
        bail!("--prompt-len must be > 0");
    }
    if args.batch > args.max_num_seqs {
        bail!(
            "--batch ({}) cannot exceed --max-num-seqs ({})",
            args.batch,
            args.max_num_seqs
        );
    }
    if args.prompt_len + args.gen_len > args.max_seq_len {
        bail!(
            "--prompt-len ({}) + --gen-len ({}) exceeds --max-seq-len ({})",
            args.prompt_len,
            args.gen_len,
            args.max_seq_len
        );
    }

    let tuning = LoadTuning {
        num_slots: args.max_num_seqs,
        max_batch_tokens: args.max_batch_tokens,
        max_seq_len: args.max_seq_len,
        num_blocks: args.num_blocks,
    };
    let parts = load_engine_parts(&args.model_args.load_spec(tuning, verbose))?;

    // Synthetic prompt of exactly `--prompt-len` tokens.
    let base = parts
        .tokenizer
        .encode(SAMPLE_TEXT, false)
        .context("tokenizing benchmark prompt")?;
    if base.is_empty() {
        bail!("benchmark prompt tokenized to zero tokens");
    }
    let mut prompt: Vec<u32> = Vec::with_capacity(args.prompt_len);
    while prompt.len() < args.prompt_len {
        let need = args.prompt_len - prompt.len();
        let take = need.min(base.len());
        prompt.extend_from_slice(&base[..take]);
    }
    prompt.truncate(args.prompt_len);

    let cfg = EngineConfig {
        max_batch_tokens: args.max_batch_tokens,
        max_num_seqs: args.max_num_seqs,
        max_prefill_chunk: 512.min(args.max_batch_tokens.max(1)),
        max_seq_len: args.max_seq_len,
        seed: EngineConfig::default().seed,
        stop: Vec::new(),
    };
    let eos_ids = parts.tokenizer.eos_ids.clone();
    let sampling = SampleParams { temperature: 0.0, ..SampleParams::default() };
    let mut engine = Engine::new(parts.model, parts.tokenizer, cfg);
    let backend = engine.model.backend_name().to_string();

    println!("model:   {}", args.model_args.model.display());
    println!(
        "config:  backend={backend} quant={} batch={} gen_len={} prompt_len={} max_batch_tokens={} max_seq_len={} num_blocks={}",
        args.model_args.quant,
        args.batch,
        args.gen_len,
        args.prompt_len,
        args.max_batch_tokens,
        args.max_seq_len,
        args.num_blocks
    );

    // ------------------------------------------------------------------
    // 1) single-sequence prefill latency (prefill + the first token)
    // ------------------------------------------------------------------
    let req = GenerateRequest {
        prompt_tokens: prompt.clone(),
        max_new_tokens: 1,
        sampling: sampling.clone(),
        stop_ids: Vec::new(),
        stop_strings: Vec::new(),
        eos_ids: eos_ids.clone(),
        ignore_eos: true,
        cancel: None,
    };
    let t0 = Instant::now();
    engine.add_request(req, Box::new(|_: Event| {}))?;
    while engine.has_work() {
        engine.step()?;
    }
    let prefill_secs = t0.elapsed().as_secs_f64();
    let prefill_tps = if prefill_secs > 0.0 {
        args.prompt_len as f64 / prefill_secs
    } else {
        0.0
    };
    println!(
        "prefill: {} tokens in {:.3}s -> {:.1} tok/s (single sequence, includes first token)",
        args.prompt_len, prefill_secs, prefill_tps
    );

    // ------------------------------------------------------------------
    // 2) batched decode
    // ------------------------------------------------------------------
    let per_stream: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(vec![0usize; args.batch]));
    for i in 0..args.batch {
        let slot = per_stream.clone();
        let req = GenerateRequest {
            prompt_tokens: prompt.clone(),
            max_new_tokens: args.gen_len,
            sampling: sampling.clone(),
            stop_ids: Vec::new(),
            stop_strings: Vec::new(),
            eos_ids: eos_ids.clone(),
            ignore_eos: args.ignore_eos,
            cancel: None,
        };
        let sink: Box<dyn FnMut(Event) + Send> = Box::new(move |ev: Event| {
            if let Event::Done { num_gen_tokens, .. } = ev {
                slot.lock()[i] = num_gen_tokens;
            }
        });
        engine.add_request(req, sink)?;
    }

    let mut prev_prefill = engine.metrics.prefill_tokens;
    let mut prev_decode = engine.metrics.decode_tokens;
    let mut pure_decode_secs = 0.0f64;
    let mut pure_decode_tokens = 0u64;
    let mut decode_steps = 0u64;
    let wall = Instant::now();
    while engine.has_work() {
        engine.step()?;
        let dp = engine.metrics.prefill_tokens - prev_prefill;
        let dd = engine.metrics.decode_tokens - prev_decode;
        // Only count steps whose entire batch was decoding: those measure the
        // steady-state decode throughput without prefill interference.
        if dd > 0 && dp == 0 {
            pure_decode_secs += engine.metrics.last_step_secs;
            pure_decode_tokens += dd;
            decode_steps += 1;
        }
        prev_prefill = engine.metrics.prefill_tokens;
        prev_decode = engine.metrics.decode_tokens;
    }
    let total_secs = wall.elapsed().as_secs_f64();

    let generated: usize = per_stream.lock().iter().sum();
    let finished_streams = per_stream.lock().iter().filter(|&&n| n > 0).count();
    let decode_tps = if pure_decode_secs > 0.0 {
        pure_decode_tokens as f64 / pure_decode_secs
    } else {
        0.0
    };
    let per_stream_tps = if args.batch > 0 { decode_tps / args.batch as f64 } else { 0.0 };
    let overall_tps = if total_secs > 0.0 {
        generated as f64 / total_secs
    } else {
        0.0
    };

    println!(
        "decode:  {} decode tokens over {} pure-decode steps in {:.3}s -> {:.1} tok/s aggregate, {:.1} tok/s/stream",
        pure_decode_tokens, decode_steps, pure_decode_secs, decode_tps, per_stream_tps
    );
    println!(
        "total:   {} generated tokens ({} streams, {} finished) in {:.3}s including prefill -> {:.1} tok/s",
        generated, args.batch, finished_streams, total_secs, overall_tps
    );
    Ok(())
}
