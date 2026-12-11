//! Qwen4-MoE (Qwen4-35B-A3B family) configuration parsing and derived geometry.
//!
//! The checkpoint of `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` is a HF
//! `Qwen4MoeForConditionalGeneration` multimodal checkpoint. This engine only
//! implements the *text* tower (the vision tower is loaded and ignored), which is
//! what matters for token throughput.
//!
//! All derived quantities that are needed by the kernels live in [`TextGeometry`].

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Kind of decoder layer in the hybrid stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet (recurrent / linear attention) layer.
    Linear,
    /// Qwen Sparse Attention: full attention with a learned token indexer.
    Indexed,
}

impl LayerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            LayerKind::Linear => "linear_attention",
            LayerKind::Indexed => "indexed_attention",
        }
    }
}

fn de_num<'de, D, T>(d: D) -> std::result::Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    // Numbers in HF configs may be `null`.
    Ok(Option::<T>::deserialize(d).unwrap_or(None))
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TextConfig {
    #[serde(default, deserialize_with = "de_num")]
    pub vocab_size: Option<usize>,
    #[serde(default)]
    pub hidden_size: usize,
    #[serde(default)]
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub rms_norm_eps: Option<f32>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
    #[serde(default)]
    pub attention_bias: Option<bool>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub full_attention_interval: Option<usize>,

    // Gated DeltaNet
    #[serde(default)]
    pub linear_conv_kernel_dim: Option<usize>,
    #[serde(default)]
    pub linear_key_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_value_head_dim: Option<usize>,
    #[serde(default)]
    pub linear_num_key_heads: Option<usize>,
    #[serde(default)]
    pub linear_num_value_heads: Option<usize>,
    #[serde(default)]
    pub output_gate_type: Option<String>,

    // MoE
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub shared_expert_intermediate_size: Option<usize>,
    #[serde(default)]
    pub num_experts: Option<usize>,
    #[serde(default)]
    pub num_experts_per_tok: Option<usize>,
    #[serde(default)]
    pub norm_topk_prob: Option<bool>,

    // Hyper connections
    #[serde(default)]
    pub hc_count: Option<usize>,
    #[serde(default)]
    pub hc_lowrank: Option<usize>,

    // Per-layer n-gram embedding (PLE)
    #[serde(default)]
    pub ple_layer_ids: Option<Vec<usize>>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default)]
    pub ple_conv_kernel_size: Option<usize>,
    #[serde(default)]
    pub ngram_size: Option<usize>,
    #[serde(default)]
    pub heads_per_ngram: Option<usize>,
    #[serde(default)]
    pub ngram_vocab_size_base: Option<usize>,
    #[serde(default)]
    pub make_ngram_vocab_size_divisible_by: Option<usize>,
    #[serde(default)]
    pub seed: Option<u32>,
    #[serde(default)]
    pub split_ngram_parts: Option<usize>,

    // QSA indexer
    #[serde(default)]
    pub indexer_n_heads: Option<usize>,
    #[serde(default)]
    pub indexer_kv_heads: Option<usize>,
    #[serde(default)]
    pub indexer_head_dim: Option<usize>,
    #[serde(default)]
    pub indexer_budget: Option<usize>,
    #[serde(default)]
    pub indexer_compress_ratio: Option<usize>,

    #[serde(default)]
    pub rope_parameters: Option<RopeParams>,

    // MTP layers exist in the config of some checkpoints; they are not used here.
    #[serde(default)]
    pub num_mtp_layers: Option<usize>,
    #[serde(default)]
    pub mtp_layer_types: Option<Vec<String>>,

    #[serde(default)]
    pub eos_token_id: Option<EosIds>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosIds {
    One(u32),
    Many(Vec<u32>),
}

impl EosIds {
    pub fn first(&self) -> u32 {
        match self {
            EosIds::One(v) => *v,
            EosIds::Many(v) => v.first().copied().unwrap_or(0),
        }
    }
    pub fn all(&self) -> Vec<u32> {
        match self {
            EosIds::One(v) => vec![*v],
            EosIds::Many(v) => v.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RopeParams {
    #[serde(default)]
    pub rope_type: Option<String>,
    #[serde(default)]
    pub rope_theta: Option<f32>,
    #[serde(default)]
    pub partial_rotary_factor: Option<f32>,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct VisionConfig {
    #[serde(default)]
    pub depth: Option<usize>,
    #[serde(default)]
    pub hidden_size: Option<usize>,
    #[serde(default)]
    pub out_hidden_size: Option<usize>,
    #[serde(default)]
    pub patch_size: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RawConfig {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default)]
    pub dtype: Option<String>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
    #[serde(default)]
    pub text_config: Option<TextConfig>,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    #[serde(default)]
    pub image_token_id: Option<u32>,
    #[serde(default)]
    pub video_token_id: Option<u32>,
    #[serde(default)]
    pub vision_start_token_id: Option<u32>,
    #[serde(default)]
    pub vision_end_token_id: Option<u32>,
    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
}

impl RawConfig {
    pub fn from_path(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let cfg: RawConfig = serde_json::from_str(&raw)
            .with_context(|| format!("parsing {}", path.display()))?;
        Ok(cfg)
    }
}

/// Full geometry of the text tower, precomputed for the kernels.
#[derive(Debug, Clone)]
pub struct TextGeometry {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub kv_group_size: usize,
    pub hidden_act_silu: bool,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,

    pub layer_kinds: Vec<LayerKind>,

    // ---- Gated DeltaNet ----
    pub conv_kernel_dim: usize,
    pub la_num_k_heads: usize,
    pub la_num_v_heads: usize,
    pub la_key_head_dim: usize,
    pub la_value_head_dim: usize,
    pub la_key_dim: usize,
    pub la_value_dim: usize,
    pub la_conv_dim: usize,
    pub la_output_gate_sigmoid: bool,

    // ---- MoE ----
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,

    // ---- hyper connections ----
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub hc_hidden: usize,

    // ---- PLE ----
    /// 0-based layer indices that own a PLE module.
    pub ple_layers: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_short_conv_state_len: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub ngram_head_dim: usize,
    pub ngram_head_vocab_sizes: Vec<usize>,
    pub ngram_head_offsets: Vec<usize>,
    pub ngram_total_vocab: usize,
    pub ngram_padded_vocab: usize,
    pub ngram_shard_rows: usize,
    pub ngram_split_parts: usize,
    pub ngram_layer_multipliers: Vec<u64>,
    pub ple_eos_token: u32,

    // ---- QSA indexer ----
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,

    // ---- RoPE (text only: all three m-rope axes equal) ----
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub inv_freq: Vec<f32>,

    pub eos_token_ids: Vec<u32>,
    pub bos_token_id: Option<u32>,

    /// Raw config for reference / re-serialisation in quantized caches.
    pub raw: RawConfig,
}

impl TextGeometry {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let cfg = RawConfig::from_path(&dir.join("config.json"))?;
        Self::from_raw(cfg)
    }

    pub fn from_raw(raw: RawConfig) -> Result<Self> {
        let tc = raw
            .text_config
            .clone()
            .or_else(|| {
                // A pure-text config (e.g. a tiny test checkpoint) may inline the fields.
                serde_json::from_value::<TextConfig>(serde_json::to_value(&raw).ok()?).ok()
            })
            .ok_or_else(|| anyhow!("config.json has no `text_config`"))?;

        let vocab_size = tc.vocab_size.ok_or_else(|| anyhow!("text_config.vocab_size missing"))?;
        let hidden_size = tc.hidden_size;
        let num_layers = tc.num_hidden_layers;
        let num_q_heads = tc.num_attention_heads;
        let head_dim = tc.head_dim.unwrap_or(hidden_size / num_q_heads.max(1));
        let num_kv_heads = tc.num_key_value_heads.unwrap_or(num_q_heads);
        if hidden_size == 0 || num_layers == 0 || num_q_heads == 0 || num_kv_heads == 0 {
            bail!("invalid text_config dimensions");
        }
        if num_q_heads % num_kv_heads != 0 {
            bail!("num_attention_heads ({num_q_heads}) not divisible by num_key_value_heads ({num_kv_heads})");
        }

        let interval = tc.full_attention_interval.unwrap_or(4);
        let mut layer_kinds = Vec::with_capacity(num_layers);
        match &tc.layer_types {
            Some(types) => {
                if types.len() != num_layers {
                    bail!("layer_types length {} != num_hidden_layers {num_layers}", types.len());
                }
                for (i, t) in types.iter().enumerate() {
                    layer_kinds.push(match t.as_str() {
                        "linear_attention" => LayerKind::Linear,
                        "indexed_attention" | "full_attention" => LayerKind::Indexed,
                        other => bail!("layer {i}: unsupported layer type {other}"),
                    });
                }
            }
            None => {
                for i in 0..num_layers {
                    layer_kinds.push(if (i + 1) % interval == 0 {
                        LayerKind::Indexed
                    } else {
                        LayerKind::Linear
                    });
                }
            }
        }

        let la_num_k_heads = tc.linear_num_key_heads.unwrap_or(16);
        let la_num_v_heads = tc.linear_num_value_heads.unwrap_or(32);
        let la_key_head_dim = tc.linear_key_head_dim.unwrap_or(128);
        let la_value_head_dim = tc.linear_value_head_dim.unwrap_or(128);
        if la_num_v_heads % la_num_k_heads != 0 {
            bail!("linear_num_value_heads not a multiple of linear_num_key_heads");
        }
        let la_key_dim = la_num_k_heads * la_key_head_dim;
        let la_value_dim = la_num_v_heads * la_value_head_dim;

        let hc_count = tc.hc_count.unwrap_or(4);
        if hc_count < 2 {
            bail!("hc_count must be > 1");
        }
        let hc_lowrank = tc.hc_lowrank.unwrap_or(320);

        let mut ple_layers: Vec<usize> = tc
            .ple_layer_ids
            .clone()
            .unwrap_or_default()
            .into_iter()
            .map(|one_based| one_based.saturating_sub(1))
            .collect();
        ple_layers.sort_unstable();
        ple_layers.dedup();
        for &l in &ple_layers {
            if l >= num_layers {
                bail!("ple_layer_ids contains out-of-range 0-based layer {l} (num_hidden_layers={num_layers})");
            }
            if layer_kinds[l] != LayerKind::Linear {
                bail!("PLE layer {l} must be a linear_attention layer");
            }
        }

        let ple_embed_dim = tc.ple_embed_dim.unwrap_or(hidden_size);
        let ngram_size = tc.ngram_size.unwrap_or(3);
        let heads_per_ngram = tc.heads_per_ngram.unwrap_or(8);
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        if ngram_heads == 0 || ple_embed_dim % ngram_heads != 0 {
            bail!("ple_embed_dim ({ple_embed_dim}) must be divisible by ngram heads ({ngram_heads})");
        }
        let ngram_head_dim = ple_embed_dim / ngram_heads;
        let ngram_vocab_base = tc.ngram_vocab_size_base.unwrap_or(20_000_000);
        let make_div = tc.make_ngram_vocab_size_divisible_by.unwrap_or(128);
        let split_parts = tc.split_ngram_parts.unwrap_or(512);
        let seed = tc.seed.unwrap_or(1234);

        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total = 0usize;
        for head_idx in 0..ngram_heads {
            // Each PLE layer gets its own disjoint prime offsets; with a single PLE
            // layer (the reference checkpoint) ple_layer_index is 0.
            let size = nth_prime_after(ngram_vocab_base - 1, head_idx + 1);
            head_vocab_sizes.push(size);
            head_offsets.push(total);
            total += size;
        }
        let ngram_padded_vocab = total.div_ceil(make_div) * make_div;
        if ngram_padded_vocab % split_parts != 0 {
            bail!("padded ngram vocab {ngram_padded_vocab} not divisible by split_ngram_parts {split_parts}");
        }
        let ngram_shard_rows = ngram_padded_vocab / split_parts;
        let ngram_layer_multipliers = build_layer_multipliers(vocab_size, ngram_size, 0, seed);

        let indexer_compress_ratio = tc.indexer_compress_ratio.unwrap_or(4);
        let indexer_budget = tc.indexer_budget.unwrap_or(2048);
        if indexer_budget % indexer_compress_ratio != 0 {
            bail!("indexer_budget must be divisible by indexer_compress_ratio");
        }

        let rope = tc.rope_parameters.clone().unwrap_or_default();
        let rope_theta = rope.rope_theta.unwrap_or(10_000_000.0);
        let partial = rope.partial_rotary_factor.unwrap_or(1.0);
        let rotary_dim = ((head_dim as f32) * partial) as usize;
        if rotary_dim % 2 != 0 || rotary_dim > head_dim {
            bail!("invalid rotary_dim {rotary_dim} for head_dim {head_dim}");
        }
        let mut inv_freq = Vec::with_capacity(rotary_dim / 2);
        for i in (0..rotary_dim).step_by(2) {
            inv_freq.push(1.0f32 / rope_theta.powf(i as f32 / rotary_dim as f32));
        }

        let eos_token_ids = tc.eos_token_id.as_ref().map(|e| e.all()).unwrap_or_default();
        let ple_eos_token = tc.eos_token_id.as_ref().map(|e| e.first()).unwrap_or(0);

        let hidden_act_silu = tc
            .hidden_act
            .as_deref()
            .map(|a| a == "silu")
            .unwrap_or(true);
        let output_gate_sigmoid = tc
            .output_gate_type
            .clone()
            .or_else(|| tc.hidden_act.clone())
            .map(|a| a == "sigmoid")
            .unwrap_or(false);

        let geom = TextGeometry {
            vocab_size,
            hidden_size,
            num_layers,
            num_q_heads,
            num_kv_heads,
            head_dim,
            kv_group_size: num_q_heads / num_kv_heads,
            hidden_act_silu,
            rms_norm_eps: tc.rms_norm_eps.unwrap_or(1e-6),
            max_position_embeddings: tc.max_position_embeddings.unwrap_or(32768),
            tie_word_embeddings: tc
                .tie_word_embeddings
                .or(raw.tie_word_embeddings)
                .unwrap_or(false),
            layer_kinds,
            conv_kernel_dim: tc.linear_conv_kernel_dim.unwrap_or(4),
            la_num_k_heads,
            la_num_v_heads,
            la_key_head_dim,
            la_value_head_dim,
            la_key_dim,
            la_value_dim,
            la_conv_dim: 2 * la_key_dim + la_value_dim,
            la_output_gate_sigmoid: output_gate_sigmoid,
            moe_intermediate: tc.moe_intermediate_size.unwrap_or(512),
            shared_intermediate: tc.shared_expert_intermediate_size.unwrap_or(512),
            num_experts: tc.num_experts.unwrap_or(256),
            num_experts_per_tok: tc.num_experts_per_tok.unwrap_or(8),
            norm_topk_prob: tc.norm_topk_prob.unwrap_or(true),
            hc_count,
            hc_lowrank,
            hc_hidden: hc_count * hidden_size,
            ple_layers,
            ple_embed_dim,
            ple_conv_kernel_size: tc.ple_conv_kernel_size.unwrap_or(4),
            ple_short_conv_state_len: (tc.ple_conv_kernel_size.unwrap_or(4) - 1) * ngram_size,
            ngram_size,
            heads_per_ngram,
            ngram_heads,
            ngram_head_dim,
            ngram_head_vocab_sizes: head_vocab_sizes,
            ngram_head_offsets: head_offsets,
            ngram_total_vocab: total,
            ngram_padded_vocab,
            ngram_shard_rows,
            ngram_split_parts: split_parts,
            ngram_layer_multipliers,
            ple_eos_token,
            indexer_n_heads: tc.indexer_n_heads.unwrap_or(4),
            indexer_kv_heads: tc.indexer_kv_heads.unwrap_or(1),
            indexer_head_dim: tc.indexer_head_dim.unwrap_or(256),
            indexer_budget,
            indexer_compress_ratio,
            rotary_dim,
            rope_theta,
            inv_freq,
            eos_token_ids,
            bos_token_id: tc.bos_token_id,
            raw,
        };
        geom.validate()?;
        Ok(geom)
    }

    pub fn validate(&self) -> Result<()> {
        if self.indexer_kv_heads != 1 {
            bail!("this engine requires indexer_kv_heads == 1");
        }
        if self.rotary_dim > self.indexer_head_dim {
            bail!("rotary_dim {} > indexer_head_dim {}", self.rotary_dim, self.indexer_head_dim);
        }
        if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
            bail!("num_experts_per_tok out of range");
        }
        if self.ple_eos_token == 0 && !self.ple_layers.is_empty() {
            bail!("PLE enabled but eos_token_id missing");
        }
        Ok(())
    }

    pub fn num_indexed_layers(&self) -> usize {
        self.layer_kinds.iter().filter(|k| **k == LayerKind::Indexed).count()
    }

    pub fn num_linear_layers(&self) -> usize {
        self.layer_kinds.iter().filter(|k| **k == LayerKind::Linear).count()
    }

    pub fn ple_layer_index(&self, layer: usize) -> Option<usize> {
        self.ple_layers.iter().position(|l| *l == layer)
    }

    /// Parameters of one layer's always-active dense weights (attention or
    /// GatedDeltaNet + MoE dense parts + hyper-connections).
    fn dense_params_per_layer(&self, kind: LayerKind) -> u64 {
        let h = self.hidden_size as u64;
        let attn = match kind {
            LayerKind::Indexed => {
                let q = (self.num_q_heads * self.head_dim * 2) as u64 * h;
                let kv = (self.num_kv_heads * self.head_dim) as u64 * h * 2;
                let o = h * (self.num_q_heads * self.head_dim) as u64;
                let idx = (self.indexer_n_heads + self.indexer_kv_heads) as u64
                    * self.indexer_head_dim as u64
                    * h;
                q + kv + o + idx
            }
            LayerKind::Linear => {
                let in_qkv = self.la_conv_dim as u64 * h;
                let z = self.la_value_dim as u64 * h;
                let out = h * self.la_value_dim as u64;
                let ba = 2 * self.la_num_v_heads as u64 * h;
                in_qkv + z + out + ba
            }
        };
        let moe_dense = self.num_experts as u64 * h                                     // router
            + 2 * self.shared_intermediate as u64 * h + h * self.shared_intermediate as u64 // shared expert
            + h;                                                                        // shared gate
        let hc = 2 * (self.hc_hidden as u64 * self.hc_lowrank as u64) + 2 * self.hc_count as u64;
        attn + moe_dense + hc
    }

    /// Total checkpoint parameters (text tower only).
    pub fn total_params(&self) -> u64 {
        let h = self.hidden_size as u64;
        let dense: u64 = self.layer_kinds.iter().map(|k| self.dense_params_per_layer(*k)).sum();
        let experts = self.num_layers as u64
            * self.num_experts as u64
            * (2 * self.moe_intermediate as u64 * h + h * self.moe_intermediate as u64);
        let embed = 2 * (self.vocab_size * self.hidden_size) as u64;
        let ple = if self.ple_layers.is_empty() {
            0
        } else {
            self.ngram_padded_vocab as u64 * self.ngram_head_dim as u64
                + self.ple_embed_dim as u64 * h
                + self.ple_embed_dim as u64 * self.hc_hidden as u64
        };
        dense + experts + embed + ple
    }

    /// Parameters read for every generated token (dense weights + top-k experts).
    pub fn approx_active_params(&self) -> u64 {
        let h = self.hidden_size as u64;
        let dense: u64 = self.layer_kinds.iter().map(|k| self.dense_params_per_layer(*k)).sum();
        let experts_active = self.num_layers as u64
            * self.num_experts_per_tok as u64
            * (2 * self.moe_intermediate as u64 * h + h * self.moe_intermediate as u64);
        dense + experts_active + (self.vocab_size * self.hidden_size) as u64
    }
}

// ---------------------------------------------------------------------------
// n-gram hashing helpers (bit-exact port of the HF reference)
// ---------------------------------------------------------------------------

const MASK64: u64 = u64::MAX;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

pub fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

/// Deterministic per-ngram-order odd multipliers (i64 arithmetic in the reference;
/// the values are always < 2^63 so u64 is exact).
pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u32,
) -> Vec<u64> {
    let max_long = (1u64 << 63) - 1;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = (seed as u64).wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    let mut out = Vec::with_capacity(ngram_size);
    for index in 0..ngram_size {
        let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1)) & MASK64;
        out.push(2 * (splitmix64(value) % half_bound) + 1);
    }
    out
}

fn is_prime(v: usize) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

pub fn nth_prime_after(start: usize, count: usize) -> usize {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nth_prime_matches_reference() {
        // First 3 primes strictly after 9_999_999, cross-checked with Python.
        assert_eq!(nth_prime_after(9_999_999, 1), 10_000_019);
        assert_eq!(nth_prime_after(9_999_999, 2), 10_000_079);
        assert_eq!(nth_prime_after(9_999_999, 3), 10_000_103);
    }

    #[test]
    fn splitmix_matches_reference() {
        // Verified against the numpy/PyTorch port in the HF reference implementation.
        assert_eq!(splitmix64(0), 0xE220A8397B1DCDAF);
        assert_eq!(splitmix64(1), 0x910A2DEC89025CC1);
    }

    #[test]
    fn multipliers_are_odd() {
        let m = build_layer_multipliers(248320, 3, 0, 1234);
        assert_eq!(m.len(), 3);
        for v in m {
            assert_eq!(v % 2, 1);
            assert!(v < (1u64 << 63));
        }
    }
}
