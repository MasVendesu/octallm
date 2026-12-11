//! `octallm generate` — one-shot CLI generation.

use crate::util::{
    load_engine_parts, LoadTuning, ModelArgs, SamplingOverrides,
};
use anyhow::{bail, Context, Result};
use clap::Args as ClapArgs;
use octallm_core::chat_template::{render, ChatMessage, TemplateOptions};
use octallm_core::sampling::SampleParams;
use octallm_engine::{Engine, EngineConfig, GenerateRequest};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, ClapArgs)]
pub struct GenerateArgs {
    #[command(flatten)]
    pub model_args: ModelArgs,

    /// Prompt text.
    #[arg(long, conflicts_with_all = ["prompt_file", "raw_ids"])]
    pub prompt: Option<String>,
    /// Read the prompt from a file.
    #[arg(long = "prompt-file", conflicts_with_all = ["prompt", "raw_ids"])]
    pub prompt_file: Option<PathBuf>,
    /// Comma-separated prompt token ids (alternative to a text prompt).
    #[arg(long = "raw-ids", value_delimiter = ',', conflicts_with_all = ["prompt", "prompt_file"])]
    pub raw_ids: Option<Vec<u32>>,
    /// Render the prompt through the Qwen chat template as a single user turn.
    #[arg(long)]
    pub chat: bool,
    /// System prompt used with --chat (defaults to the template's).
    #[arg(long, requires = "chat")]
    pub system: Option<String>,
    /// Disable thinking mode in --chat (closes the reasoning block).
    #[arg(long = "no-think", requires = "chat")]
    pub no_think: bool,

    #[arg(long = "max-tokens", default_value_t = 256)]
    pub max_tokens: usize,
    #[arg(long, default_value_t = 0.7)]
    pub temperature: f32,
    #[arg(long = "top-p", default_value_t = 0.95)]
    pub top_p: f32,
    #[arg(long = "top-k", default_value_t = 0)]
    pub top_k: usize,
    #[arg(long = "min-p", default_value_t = 0.08)]
    pub min_p: f32,
    #[arg(long = "repeat-penalty", default_value_t = 1.0)]
    pub repeat_penalty: f32,
    #[arg(long, default_value_t = 0x5EED_1234)]
    pub seed: u64,
    /// Ignore end-of-sequence tokens and always generate exactly --max-tokens.
    #[arg(long = "ignore-eos")]
    pub ignore_eos: bool,
    /// Print detailed engine statistics.
    #[arg(long)]
    pub stats: bool,
}

pub fn run(args: &GenerateArgs, verbose: bool) -> Result<()> {
    if args.max_tokens == 0 {
        bail!("--max-tokens must be > 0");
    }
    let overrides = SamplingOverrides {
        temperature: Some(args.temperature),
        top_p: Some(args.top_p),
        top_k: Some(args.top_k),
        min_p: Some(args.min_p),
        presence_penalty: None,
        frequency_penalty: None,
        repetition_penalty: Some(args.repeat_penalty),
        seed: Some(args.seed),
    };
    overrides.validate()?;

    // Resolve the prompt text (or raw ids) before the expensive model load.
    let raw_ids = args.raw_ids.clone();
    let prompt_text: Option<String> = if raw_ids.is_some() {
        if args.chat {
            bail!("--chat cannot be combined with --raw-ids");
        }
        None
    } else {
        let text = match (&args.prompt, &args.prompt_file) {
            (Some(t), _) => t.clone(),
            (_, Some(path)) => std::fs::read_to_string(path)
                .with_context(|| format!("reading prompt from {}", path.display()))?,
            _ => bail!("provide --prompt, --prompt-file or --raw-ids"),
        };
        if text.trim().is_empty() {
            bail!("prompt is empty");
        }
        Some(if args.chat {
            let user = ChatMessage::user(text);
            let messages = match &args.system {
                Some(sys) => vec![ChatMessage::system(sys.clone()), user],
                None => vec![user],
            };
            let mut opts = TemplateOptions::default();
            opts.thinking = !args.no_think;
            if args.no_think {
                opts.default_system = Some("Reasoning effort is set to off.".to_string());
            }
            render(&messages, &opts)
        } else {
            text
        })
    };

    if raw_ids.as_ref().map(|v| v.is_empty()).unwrap_or(false) {
        bail!("--raw-ids must not be empty");
    }

    let tuning = LoadTuning { num_slots: 1, ..LoadTuning::default() };
    let parts = load_engine_parts(&args.model_args.load_spec(tuning, verbose))?;

    let prompt_tokens = match &prompt_text {
        Some(text) => parts
            .tokenizer
            .encode(text, false)
            .context("tokenizing prompt")?,
        None => raw_ids.unwrap_or_default(),
    };
    if prompt_tokens.is_empty() {
        bail!("prompt tokenized to zero tokens");
    }
    let max_seq_len = tuning.max_seq_len;
    if prompt_tokens.len() + args.max_tokens > max_seq_len {
        bail!(
            "prompt ({} tokens) + --max-tokens ({}) exceeds max-seq-len ({max_seq_len})",
            prompt_tokens.len(),
            args.max_tokens
        );
    }

    let cfg = EngineConfig {
        max_batch_tokens: tuning.max_batch_tokens,
        max_num_seqs: 1,
        max_prefill_chunk: 512,
        max_seq_len,
        seed: args.seed,
        stop: Vec::new(),
    };
    let eos_ids = parts.tokenizer.eos_ids.clone();
    let mut engine = Engine::new(parts.model, parts.tokenizer, cfg);

    let sampling = SampleParams { seed: args.seed, ..overrides.resolve() };
    let req = GenerateRequest {
        prompt_tokens,
        max_new_tokens: args.max_tokens,
        sampling,
        stop_ids: Vec::new(),
        stop_strings: Vec::new(),
        eos_ids,
        ignore_eos: args.ignore_eos,
        cancel: None,
    };

    let t0 = Instant::now();
    let (text, prompt_tokens, gen_tokens) = engine.generate_blocking(req)?;
    let elapsed = t0.elapsed().as_secs_f64();

    // Completion to stdout.
    print!("{text}");
    if !text.ends_with('\n') {
        println!();
    }
    std::io::stdout().flush().ok();

    // Short stats line to stderr (always).
    let tok_s = if elapsed > 0.0 { gen_tokens as f64 / elapsed } else { 0.0 };
    eprintln!(
        "stats: prompt_tokens={prompt_tokens} gen_tokens={gen_tokens} time={elapsed:.2}s tok/s={tok_s:.1}"
    );
    if args.stats {
        let m = &engine.metrics;
        eprintln!(
            "engine: steps={} prefill_tokens={} decode_tokens={} total_tps={:.1} step_tps={:.1}",
            m.steps,
            m.prefill_tokens,
            m.decode_tokens,
            m.total_tps(),
            m.step_tps()
        );
    }
    Ok(())
}
