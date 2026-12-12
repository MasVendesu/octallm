//! Shared helpers: model loading, sampling resolution and tiny formatting utils.

use anyhow::{bail, Context, Result};
use octallm_core::config::TextGeometry;
use octallm_core::quant::Quant;
use octallm_core::sampling::SampleParams;
use octallm_core::tokenizer::Tokenizer;
use octallm_engine::load::{Device, ModelLoadOptions, PleDevice};
use octallm_engine::{LoadOptions, Model};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn parse_device(s: &str) -> Result<Device> {
    s.parse::<Device>()
}

pub fn parse_ple_device(s: &str) -> Result<PleDevice> {
    s.parse::<PleDevice>()
}

pub fn parse_quant(s: &str) -> Result<Quant> {
    Quant::from_tag(s)
}

/// Model + tokenizer + geometry, ready to be turned into an [`octallm_engine::Engine`].
pub struct EngineParts {
    pub model: Model,
    pub geom: TextGeometry,
    pub tokenizer: Arc<Tokenizer>,
}

pub struct LoadSpec<'a> {
    pub model_dir: &'a Path,
    pub device: &'a str,
    pub quant: &'a str,
    pub ple_device: &'a str,
    pub kv_dtype: &'a str,
    pub kv_location: &'a str,
    pub num_slots: usize,
    pub max_batch_tokens: usize,
    pub max_seq_len: usize,
    pub num_blocks: usize,
    pub verbose: bool,
}

/// Loads the checkpoint (or its quantized cache) plus the tokenizer.
///
/// This is a blocking call and deliberately happens before any async runtime
/// is started: loading a real 112 GiB checkpoint takes minutes.
pub fn load_engine_parts(spec: &LoadSpec<'_>) -> Result<EngineParts> {
    if spec.num_slots == 0 {
        bail!("num_slots must be > 0");
    }
    if spec.max_batch_tokens == 0 {
        bail!("max_batch_tokens must be > 0");
    }
    if spec.max_seq_len == 0 {
        bail!("max_seq_len must be > 0");
    }

    let device = parse_device(spec.device)?;
    let ple_device = parse_ple_device(spec.ple_device)?;
    let kv_bits: u8 = match spec.kv_dtype {
        "int8" | "i8" => 8,
        "int4" | "i4" => 4,
        "bf16" | "auto" => 0,
        other => anyhow::bail!("unknown --kv-dtype {other} (use bf16, int8 or int4)"),
    };
    let kv_in_ram = match spec.kv_location {
        "ram" | "host" => true,
        "vram" | "gpu" | "auto" => false,
        other => anyhow::bail!("unknown --kv-location {other} (use vram or ram)"),
    };
    let quant = parse_quant(spec.quant)?;

    tracing::info!(
        "loading model from {} (device={}, quant={}, ple-device={}, slots={})",
        spec.model_dir.display(),
        spec.device,
        quant.tag(),
        spec.ple_device,
        spec.num_slots
    );

    let load = LoadOptions {
        model_dir: spec.model_dir.to_path_buf(),
        quant,
        ple_quant: None,
        ple_cache: None,
        max_batch_tokens: spec.max_batch_tokens,
        num_slots: spec.num_slots,
        max_seq_len: spec.max_seq_len,
        kv_block_size: 16,
        num_blocks: spec.num_blocks,
        kv_bits,
        kv_in_ram,
        disable_tc: std::env::var("OCTALLM_DISABLE_TC").is_ok(),
        tc_min_tokens: usize::MAX, // TC GEMM not validated yet
        verbose: spec.verbose,
    };
    let (model, geom) = octallm_engine::load_model(&ModelLoadOptions { load, device, ple_device })?;

    let mut tokenizer = octallm_core::tokenizer::load(spec.model_dir)
        .with_context(|| format!("loading tokenizer from {}", spec.model_dir.display()))?;
    tokenizer.set_special(geom.eos_token_ids.clone(), geom.bos_token_id);

    tracing::info!(
        "model ready: {} layers, hidden {}, experts {} top-{}, vocab {}, backend {}",
        geom.num_layers,
        geom.hidden_size,
        geom.num_experts,
        geom.num_experts_per_tok,
        geom.vocab_size,
        model.backend_name()
    );

    Ok(EngineParts { model, geom, tokenizer: Arc::new(tokenizer) })
}

/// Sampling overrides coming from an HTTP/CLI request. `None` means "use the
/// engine default", which is what an OpenAI client that omits a field expects.
#[derive(Debug, Clone, Copy, Default)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
}

impl SamplingOverrides {
    pub fn validate(&self) -> Result<()> {
        if let Some(t) = self.temperature {
            if !t.is_finite() || t < 0.0 {
                bail!("temperature must be a finite value >= 0");
            }
        }
        if let Some(p) = self.top_p {
            if !p.is_finite() || p <= 0.0 || p > 1.0 {
                bail!("top_p must be in (0, 1]");
            }
        }
        if let Some(p) = self.min_p {
            if !p.is_finite() || p < 0.0 || p > 1.0 {
                bail!("min_p must be in [0, 1]");
            }
        }
        if let Some(r) = self.repetition_penalty {
            if !r.is_finite() || r <= 0.0 {
                bail!("repetition_penalty must be > 0");
            }
        }
        if let Some(p) = self.presence_penalty {
            if !p.is_finite() {
                bail!("presence_penalty must be finite");
            }
        }
        if let Some(p) = self.frequency_penalty {
            if !p.is_finite() {
                bail!("frequency_penalty must be finite");
            }
        }
        Ok(())
    }

    pub fn resolve(&self) -> SampleParams {
        let d = SampleParams::default();
        SampleParams {
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            min_p: self.min_p.unwrap_or(d.min_p),
            repetition_penalty: self.repetition_penalty.unwrap_or(d.repetition_penalty),
            presence_penalty: self.presence_penalty.unwrap_or(d.presence_penalty),
            frequency_penalty: self.frequency_penalty.unwrap_or(d.frequency_penalty),
            seed: self.seed.unwrap_or(0),
        }
    }
}

/// The name reported by `/v1/models` and used when a request omits `model`.
pub fn model_name_from_dir(dir: &Path) -> String {
    dir.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "octallm".to_string())
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A short unique id for an OpenAI response object (`chatcmpl-…`, `cmpl-…`).
pub fn short_id(prefix: &str) -> String {
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0) as u64;
    let mixed = nanos
        ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (std::process::id() as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    format!("{prefix}{mixed:016x}{n:04x}")
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= KIB * KIB * KIB {
        format!("{:.2} GiB", b / (KIB * KIB * KIB))
    } else if b >= KIB * KIB {
        format!("{:.2} MiB", b / (KIB * KIB))
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

// ---------------------------------------------------------------------------
// Shared CLI flags for commands that load a checkpoint
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, clap::Args)]
pub struct ModelArgs {
    /// Model directory (HF checkpoint, or a directory containing octallm-cache).
    #[arg(long)]
    pub model: std::path::PathBuf,
    /// Compute device: cpu, cuda or cuda:N.
    #[arg(long, default_value = "cpu")]
    pub device: String,
    /// Weight quantization: q4, q8, bf16, f32, q4g64, q8g64.
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Where the n-gram (PLE) table lives: auto, host or device.
    #[arg(long, default_value = "auto")]
    pub ple_device: String,
    /// KV-cache precision: bf16, int8 or int4 (int4 is needed for very long
    /// contexts / high concurrency; quality is slightly lower).
    #[arg(long, default_value = "int8")]
    pub kv_dtype: String,
    /// Where the KV page pool lives: vram (fast) or ram (pinned host memory,
    /// enables contexts/concurrency that do not fit in VRAM).
    #[arg(long, default_value = "vram")]
    pub kv_location: String,
}

impl ModelArgs {
    pub fn load_spec<'a>(
        &'a self,
        cfg: LoadTuning,
        verbose: bool,
    ) -> LoadSpec<'a> {
        LoadSpec {
            model_dir: self.model.as_path(),
            device: self.device.as_str(),
            quant: self.quant.as_str(),
            ple_device: self.ple_device.as_str(),
            kv_dtype: self.kv_dtype.as_str(),
            kv_location: self.kv_location.as_str(),
            num_slots: cfg.num_slots,
            max_batch_tokens: cfg.max_batch_tokens,
            max_seq_len: cfg.max_seq_len,
            num_blocks: cfg.num_blocks,
            verbose,
        }
    }
}

/// Load-time tuning knobs shared by the commands.
#[derive(Debug, Clone, Copy)]
pub struct LoadTuning {
    pub num_slots: usize,
    pub max_batch_tokens: usize,
    pub max_seq_len: usize,
    pub num_blocks: usize,
}

impl Default for LoadTuning {
    fn default() -> Self {
        LoadTuning {
            num_slots: 16,
            max_batch_tokens: 2048,
            max_seq_len: 32768,
            num_blocks: 4096,
        }
    }
}
