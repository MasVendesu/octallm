//! `tiny-model` — writes a tiny, randomly initialised HF checkpoint with the
//! same tensor names / shape formulas as `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`
//! (`Qwen4MoeForConditionalGeneration`, `qwen4_moe`).
//!
//! Usage:
//!     tiny-model --out /root/octallm/models/tiny --seed 1234 [--ref-dir /tmp/modelref]
//!
//! Outputs (all inside `--out`):
//!   model.safetensors      hand-written safetensors, tensors in BF16 except the
//!                          1-D integer n-gram buffers which are I64
//!   config.json            full multimodal tiny config
//!   tokenizer.json, tokenizer_config.json, chat_template.jinja,
//!   generation_config.json copied verbatim from `--ref-dir`
//!
//! The PRNG stream and the tensor generation order are fixed, so the emitted
//! checkpoint is byte-for-byte reproducible for a given `--seed`.

// The config is built with a single large `json!` literal.
#![recursion_limit = "512"]

mod rng;
mod safetensors;

use std::fs;
use std::path::{Path, PathBuf};

use half::bf16;
use rng::{build_layer_multipliers, ngram_spec, NGramSpec, SplitMix64};
use safetensors::{DType, Safetensors, Tensor};
use serde_json::json;

// ---------------------------------------------------------------------------
// Tiny-model dimensions (must stay consistent with config.json below).
// ---------------------------------------------------------------------------
const VOCAB: usize = 248_320;
const H: usize = 64;
const HC: usize = 4;
const HCH: usize = H * HC; // 256
const HC_LOWRANK: usize = 8;
const NUM_LAYERS: usize = 4;
const NUM_Q_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
// GatedDeltaNet (linear attention)
const LIN_KEY_HEADS: usize = 2;
const LIN_KEY_HEAD_DIM: usize = 16;
const LIN_VAL_HEADS: usize = 4;
const LIN_VAL_HEAD_DIM: usize = 16;
const LIN_KEY_DIM: usize = LIN_KEY_HEADS * LIN_KEY_HEAD_DIM; // 32
const LIN_VAL_DIM: usize = LIN_VAL_HEADS * LIN_VAL_HEAD_DIM; // 64
const CONV_DIM: usize = LIN_KEY_DIM * 2 + LIN_VAL_DIM; // 128
const LIN_CONV_KERNEL: usize = 4;
// MoE
const NUM_EXPERTS: usize = 8;
const MOE_INTER: usize = 32;
const SHARED_INTER: usize = 32;
// QSA indexer
const IDX_N_HEADS: usize = 2;
const IDX_KV_HEADS: usize = 1;
const IDX_HEAD_DIM: usize = 32;
// PLE
const PLE_EMBED_DIM: usize = 64;
const PLE_CONV_KERNEL: usize = 4;
const NGRAM_SIZE: usize = 3;
const HEADS_PER_NGRAM: usize = 8;
const NGRAM_VOCAB_BASE: u64 = 1000;
const NGRAM_VOCAB_DIVISOR: u64 = 128;
const SPLIT_NGRAM_PARTS: u64 = 8;
const SEED_IN_CONFIG: u64 = 1234;
const PLE_LAYER_IDS: [usize; 1] = [2]; // one-based, like the HF config
// Vision tower
const V_HIDDEN: usize = 32;
const V_INTERMEDIATE: usize = 64;
const V_DEPTH: usize = 2;
const V_NUM_HEADS: usize = 2;
const V_PATCH: usize = 16;
const V_TEMPORAL_PATCH: usize = 2;
const V_IN_CHANNELS: usize = 3;
const V_OUT_HIDDEN: usize = 64;
const V_NUM_POS_EMBED: usize = 16;
const V_MERGE_HIDDEN: usize = V_HIDDEN * 4; // spatial_merge_size^2 * hidden = 128

const REF_FILES: [&str; 4] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
];

const INIT_STD: f64 = 0.02;

// ---------------------------------------------------------------------------
// Tensor builder
// ---------------------------------------------------------------------------
struct Builder {
    rng: SplitMix64,
    store: Safetensors,
}

impl Builder {
    fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            store: Safetensors::new(),
        }
    }

    /// Add a BF16 tensor whose values are produced by `value`, element by element
    /// (row-major order). Consumes one PRNG draw per produced value.
    fn add_bf16<F>(&mut self, name: String, shape: Vec<usize>, mut value: F)
    where
        F: FnMut(&mut SplitMix64) -> f32,
    {
        let numel: usize = shape.iter().product();
        let mut data = Vec::with_capacity(numel * 2);
        for _ in 0..numel {
            let v = value(&mut self.rng);
            data.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        self.store.push(Tensor::new(name, DType::Bf16, shape, data));
    }

    /// N(0, 0.02) weights.
    fn normal(&mut self, name: impl Into<String>, shape: Vec<usize>) {
        let std = INIT_STD;
        self.add_bf16(name.into(), shape, |rng| (rng.normal() * std) as f32);
    }

    fn zeros(&mut self, name: impl Into<String>, shape: Vec<usize>) {
        self.add_bf16(name.into(), shape, |_| 0.0);
    }

    fn ones(&mut self, name: impl Into<String>, shape: Vec<usize>) {
        self.add_bf16(name.into(), shape, |_| 1.0);
    }

    /// `log(uniform(0.01, 16))` elementwise (GatedDeltaNet `A_log`).
    fn log_uniform_a(&mut self, name: impl Into<String>, shape: Vec<usize>) {
        self.add_bf16(name.into(), shape, |rng| rng.uniform(0.01, 16.0).ln() as f32);
    }

    fn i64_tensor(&mut self, name: impl Into<String>, values: &[i64]) {
        let mut data = Vec::with_capacity(values.len() * 8);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.store
            .push(Tensor::new(name, DType::I64, vec![values.len()], data));
    }
}

// ---------------------------------------------------------------------------
// Language model tensors
// ---------------------------------------------------------------------------
fn build_language_model(b: &mut Builder, seed: u64) -> (NGramSpec, Vec<i64>) {
    // ---- top level -------------------------------------------------------
    b.normal("model.language_model.embed_tokens.weight", vec![VOCAB, H]);
    b.zeros(
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        vec![HCH],
    );
    b.normal(
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        vec![HC_LOWRANK, HCH],
    );
    b.normal(
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        vec![HCH, HC_LOWRANK],
    );
    b.normal("lm_head.weight", vec![VOCAB, H]);

    let mut ple_spec: Option<NGramSpec> = None;
    let mut ple_multipliers: Option<Vec<i64>> = None;

    // ---- decoder layers --------------------------------------------------
    for layer in 0..NUM_LAYERS {
        let base = format!("model.language_model.layers.{layer}");
        // config.text_config.layer_types: 3x linear_attention then indexed_attention.
        let is_linear = layer < 3;

        // Both hyper-connections: normalised stream -> low-rank mixer -> residual
        // injection; same structure for the attention and MLP blocks.
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            b.zeros(format!("{base}.{hc}.hc_norm.weight"), vec![HCH]);
            b.normal(
                format!("{base}.{hc}.block_inject_weight.weight"),
                vec![HC, HCH],
            );
            b.normal(
                format!("{base}.{hc}.input_mix_weight_down.weight"),
                vec![HC_LOWRANK, HCH],
            );
            b.normal(
                format!("{base}.{hc}.input_mix_weight_up.weight"),
                vec![HCH, HC_LOWRANK],
            );
        }

        // Sparse MoE block (experts stored fused, exactly like the real checkpoint).
        b.normal(format!("{base}.mlp.gate.weight"), vec![NUM_EXPERTS, H]);
        b.normal(
            format!("{base}.mlp.experts.gate_up_proj"),
            vec![NUM_EXPERTS, 2 * MOE_INTER, H],
        );
        b.normal(
            format!("{base}.mlp.experts.down_proj"),
            vec![NUM_EXPERTS, H, MOE_INTER],
        );
        b.normal(
            format!("{base}.mlp.shared_expert.gate_proj.weight"),
            vec![SHARED_INTER, H],
        );
        b.normal(
            format!("{base}.mlp.shared_expert.up_proj.weight"),
            vec![SHARED_INTER, H],
        );
        b.normal(
            format!("{base}.mlp.shared_expert.down_proj.weight"),
            vec![H, SHARED_INTER],
        );
        b.normal(format!("{base}.mlp.shared_expert_gate.weight"), vec![1, H]);

        if is_linear {
            // GatedDeltaNet linear-attention block.
            b.normal(
                format!("{base}.linear_attn.in_proj_qkv.weight"),
                vec![CONV_DIM, H],
            );
            b.normal(
                format!("{base}.linear_attn.in_proj_z.weight"),
                vec![LIN_VAL_DIM, H],
            );
            b.normal(
                format!("{base}.linear_attn.in_proj_b.weight"),
                vec![LIN_VAL_HEADS, H],
            );
            b.normal(
                format!("{base}.linear_attn.in_proj_a.weight"),
                vec![LIN_VAL_HEADS, H],
            );
            b.normal(
                format!("{base}.linear_attn.conv1d.weight"),
                vec![CONV_DIM, 1, LIN_CONV_KERNEL],
            );
            b.log_uniform_a(format!("{base}.linear_attn.A_log"), vec![LIN_VAL_HEADS]);
            b.ones(format!("{base}.linear_attn.dt_bias"), vec![LIN_VAL_HEADS]);
            // NOTE: `linear_attn.norm` is an RMSNormGated whose weight is used
            // directly (not `1 + w`) and whose HF init is ones.
            b.ones(
                format!("{base}.linear_attn.norm.weight"),
                vec![LIN_VAL_HEAD_DIM],
            );
            b.normal(
                format!("{base}.linear_attn.out_proj.weight"),
                vec![LIN_VAL_DIM, H],
            );

            // Per-Layer Embedding (PLE) hook on the configured layer only.
            if PLE_LAYER_IDS.contains(&(layer + 1)) {
                let ple_layer_index =
                    PLE_LAYER_IDS.iter().position(|&id| id == layer + 1).unwrap() as u64;
                let ple = format!("{base}.ple");
                let ngram_heads = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;
                let head_dim_per_ngram = PLE_EMBED_DIM / ngram_heads;
                let spec = ngram_spec(
                    NGRAM_VOCAB_BASE,
                    NGRAM_SIZE,
                    HEADS_PER_NGRAM,
                    ple_layer_index,
                    NGRAM_VOCAB_DIVISOR,
                    SPLIT_NGRAM_PARTS,
                );
                let multipliers = build_layer_multipliers(
                    VOCAB as u64,
                    NGRAM_SIZE,
                    ple_layer_index,
                    SEED_IN_CONFIG,
                );

                b.normal(format!("{ple}.key_proj.weight"), vec![HCH, PLE_EMBED_DIM]);
                b.normal(format!("{ple}.value_proj.weight"), vec![H, PLE_EMBED_DIM]);
                b.zeros(format!("{ple}.norm_key.weight"), vec![HCH]);
                b.zeros(format!("{ple}.norm_query.weight"), vec![HCH]);
                b.zeros(format!("{ple}.norm_conv.weight"), vec![HCH]);
                // Depthwise (grouped) convolution; HF initialises it to zeros.
                b.zeros(
                    format!("{ple}.conv1d.weight"),
                    vec![HCH, 1, PLE_CONV_KERNEL],
                );

                let emb = format!("{ple}.ple_embedding");
                b.i64_tensor(format!("{emb}.layer_multipliers"), &multipliers);
                b.i64_tensor(format!("{emb}.ngram_heads_offsets"), &spec.offsets);
                b.i64_tensor(format!("{emb}.ngram_heads_vocab_sizes"), &spec.vocab_sizes);
                for shard in 0..SPLIT_NGRAM_PARTS {
                    b.normal(
                        format!("{emb}.ngram_embedding.shard_{shard}.weight"),
                        vec![spec.rows_per_shard as usize, head_dim_per_ngram],
                    );
                }

                ple_spec = Some(spec);
                ple_multipliers = Some(multipliers);
            }
        } else {
            // QSA full-attention block.
            b.normal(
                format!("{base}.self_attn.q_proj.weight"),
                vec![NUM_Q_HEADS * HEAD_DIM * 2, H],
            );
            b.normal(format!("{base}.self_attn.k_proj.weight"), vec![HEAD_DIM, H]);
            b.normal(format!("{base}.self_attn.v_proj.weight"), vec![HEAD_DIM, H]);
            b.normal(
                format!("{base}.self_attn.o_proj.weight"),
                vec![NUM_Q_HEADS * HEAD_DIM, H],
            );
            b.zeros(format!("{base}.self_attn.q_norm.weight"), vec![HEAD_DIM]);
            b.zeros(format!("{base}.self_attn.k_norm.weight"), vec![HEAD_DIM]);
            b.normal(
                format!("{base}.self_attn.indexer.index_qk_proj.weight"),
                vec![(IDX_N_HEADS + IDX_KV_HEADS) * IDX_HEAD_DIM, H],
            );
            b.zeros(
                format!("{base}.self_attn.indexer.q_layernorm.weight"),
                vec![IDX_HEAD_DIM],
            );
            b.zeros(
                format!("{base}.self_attn.indexer.k_layernorm.weight"),
                vec![IDX_HEAD_DIM],
            );
        }
    }

    let _ = seed;
    (
        ple_spec.expect("PLE layer spec was not generated"),
        ple_multipliers.expect("PLE multipliers were not generated"),
    )
}

// ---------------------------------------------------------------------------
// Vision tower (not exercised by the text-only reference dump, but part of the
// checkpoint so the multimodal model loads with zero missing keys).
// ---------------------------------------------------------------------------
fn add_vision_tower(b: &mut Builder) {
    let p = "model.visual";
    b.normal(
        format!("{p}.patch_embed.proj.weight"),
        vec![V_HIDDEN, V_IN_CHANNELS, V_TEMPORAL_PATCH, V_PATCH, V_PATCH],
    );
    b.zeros(format!("{p}.patch_embed.proj.bias"), vec![V_HIDDEN]);
    b.normal(
        format!("{p}.pos_embed.weight"),
        vec![V_NUM_POS_EMBED, V_HIDDEN],
    );
    for block in 0..V_DEPTH {
        let blk = format!("{p}.blocks.{block}");
        // nn.LayerNorm: identity is weight=1, bias=0 (HF defaults).
        b.ones(format!("{blk}.norm1.weight"), vec![V_HIDDEN]);
        b.zeros(format!("{blk}.norm1.bias"), vec![V_HIDDEN]);
        b.normal(
            format!("{blk}.attn.qkv.weight"),
            vec![3 * V_HIDDEN, V_HIDDEN],
        );
        b.zeros(format!("{blk}.attn.qkv.bias"), vec![3 * V_HIDDEN]);
        b.normal(
            format!("{blk}.attn.proj.weight"),
            vec![V_HIDDEN, V_HIDDEN],
        );
        b.zeros(format!("{blk}.attn.proj.bias"), vec![V_HIDDEN]);
        b.ones(format!("{blk}.norm2.weight"), vec![V_HIDDEN]);
        b.zeros(format!("{blk}.norm2.bias"), vec![V_HIDDEN]);
        b.normal(
            format!("{blk}.mlp.linear_fc1.weight"),
            vec![V_INTERMEDIATE, V_HIDDEN],
        );
        b.zeros(format!("{blk}.mlp.linear_fc1.bias"), vec![V_INTERMEDIATE]);
        b.normal(
            format!("{blk}.mlp.linear_fc2.weight"),
            vec![V_HIDDEN, V_INTERMEDIATE],
        );
        b.zeros(format!("{blk}.mlp.linear_fc2.bias"), vec![V_HIDDEN]);
    }
    b.ones(format!("{p}.merger.norm.weight"), vec![V_HIDDEN]);
    b.zeros(format!("{p}.merger.norm.bias"), vec![V_HIDDEN]);
    b.normal(
        format!("{p}.merger.linear_fc1.weight"),
        vec![V_MERGE_HIDDEN, V_MERGE_HIDDEN],
    );
    b.zeros(
        format!("{p}.merger.linear_fc1.bias"),
        vec![V_MERGE_HIDDEN],
    );
    b.normal(
        format!("{p}.merger.linear_fc2.weight"),
        vec![V_OUT_HIDDEN, V_MERGE_HIDDEN],
    );
    b.zeros(
        format!("{p}.merger.linear_fc2.bias"),
        vec![V_OUT_HIDDEN],
    );
}

// ---------------------------------------------------------------------------
// config.json
// ---------------------------------------------------------------------------
fn config_json() -> serde_json::Value {
    json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "dtype": "bfloat16",
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": false,
        "transformers_version": "5.27.0.dev0",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": VOCAB,
            "hidden_size": H,
            "num_hidden_layers": NUM_LAYERS,
            "num_attention_heads": NUM_Q_HEADS,
            "num_key_value_heads": 1,
            "head_dim": HEAD_DIM,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 512,
            "tie_word_embeddings": false,
            "attention_bias": false,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
            "linear_conv_kernel_dim": LIN_CONV_KERNEL,
            "linear_key_head_dim": LIN_KEY_HEAD_DIM,
            "linear_value_head_dim": LIN_VAL_HEAD_DIM,
            "linear_num_key_heads": LIN_KEY_HEADS,
            "linear_num_value_heads": LIN_VAL_HEADS,
            "moe_intermediate_size": MOE_INTER,
            "shared_expert_intermediate_size": SHARED_INTER,
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "hc_count": HC,
            "hc_lowrank": HC_LOWRANK,
            "ple_layer_ids": PLE_LAYER_IDS,
            "ple_embed_dim": PLE_EMBED_DIM,
            "ple_conv_kernel_size": PLE_CONV_KERNEL,
            "ngram_size": NGRAM_SIZE,
            "heads_per_ngram": HEADS_PER_NGRAM,
            "ngram_vocab_size_base": NGRAM_VOCAB_BASE,
            "make_ngram_vocab_size_divisible_by": NGRAM_VOCAB_DIVISOR,
            "seed": SEED_IN_CONFIG,
            "split_ngram_parts": SPLIT_NGRAM_PARTS,
            "indexer_n_heads": IDX_N_HEADS,
            "indexer_kv_heads": IDX_KV_HEADS,
            "indexer_head_dim": IDX_HEAD_DIM,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "output_gate_type": "sigmoid",
            "num_mtp_layers": null,
            "eos_token_id": 248044,
            "bos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": true
            }
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": V_DEPTH,
            "hidden_size": V_HIDDEN,
            "hidden_act": "gelu_pytorch_tanh",
            "intermediate_size": V_INTERMEDIATE,
            "num_heads": V_NUM_HEADS,
            "in_channels": V_IN_CHANNELS,
            "patch_size": V_PATCH,
            "spatial_merge_size": 2,
            "temporal_patch_size": V_TEMPORAL_PATCH,
            "out_hidden_size": V_OUT_HIDDEN,
            "num_position_embeddings": V_NUM_POS_EMBED,
            "initializer_range": 0.02,
            "deepstack_visual_indexes": [],
            "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
            "dtype": "bfloat16"
        }
    })
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
struct Args {
    out: PathBuf,
    seed: u64,
    ref_dir: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut out: Option<PathBuf> = None;
    let mut seed: u64 = SEED_IN_CONFIG;
    let mut ref_dir = PathBuf::from("/tmp/modelref");
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--out" => {
                out = Some(PathBuf::from(
                    it.next().ok_or_else(|| "--out requires a value".to_string())?,
                ))
            }
            "--seed" => {
                seed = it
                    .next()
                    .ok_or_else(|| "--seed requires a value".to_string())?
                    .parse()
                    .map_err(|e| format!("invalid --seed: {e}"))?
            }
            "--ref-dir" => {
                ref_dir = PathBuf::from(
                    it.next()
                        .ok_or_else(|| "--ref-dir requires a value".to_string())?,
                )
            }
            "-h" | "--help" => {
                return Err("usage: tiny-model --out DIR [--seed N] [--ref-dir DIR]".to_string())
            }
            other => return Err(format!("unexpected argument `{other}`")),
        }
    }
    let out = out.ok_or_else(|| "missing required --out DIR".to_string())?;
    Ok(Args { out, seed, ref_dir })
}

fn dir_size(path: &Path) -> u64 {
    fs::read_dir(path)
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

fn run(args: &Args) -> Result<(), String> {
    fs::create_dir_all(&args.out)
        .map_err(|e| format!("cannot create output dir {}: {e}", args.out.display()))?;

    let mut builder = Builder::new(args.seed);
    let (spec, multipliers) = build_language_model(&mut builder, args.seed);
    add_vision_tower(&mut builder);
    let store = builder.store;

    // ---- model.safetensors ----------------------------------------------
    let st_path = args.out.join("model.safetensors");
    let st_bytes = store
        .write(&st_path)
        .map_err(|e| format!("cannot write {}: {e}", st_path.display()))?;

    // ---- config.json -----------------------------------------------------
    let config_path = args.out.join("config.json");
    let config_text = serde_json::to_string_pretty(&config_json())
        .map_err(|e| format!("failed to serialise config: {e}"))?;
    fs::write(&config_path, format!("{config_text}\n"))
        .map_err(|e| format!("cannot write {}: {e}", config_path.display()))?;

    // ---- tokenizer / chat template / generation config -------------------
    let mut copied: Vec<(String, u64)> = Vec::new();
    for name in REF_FILES {
        let src = args.ref_dir.join(name);
        let dst = args.out.join(name);
        let len = fs::copy(&src, &dst)
            .map_err(|e| format!("cannot copy {} -> {}: {e}", src.display(), dst.display()))?;
        copied.push((name.to_string(), len));
    }

    // ---- summary ---------------------------------------------------------
    let mut bf16 = 0usize;
    let mut i64n = 0usize;
    for t in &store.tensors {
        match t.dtype {
            DType::Bf16 => bf16 += 1,
            DType::I64 => i64n += 1,
        }
    }
    let config_bytes = fs::metadata(&config_path).map(|m| m.len()).unwrap_or(0);
    let copied_bytes: u64 = copied.iter().map(|(_, b)| b).sum();

    println!("tiny-model: wrote {}", args.out.display());
    println!(
        "  model.safetensors   {st_bytes:>12} bytes  ({} tensors: {bf16} BF16 + {i64n} I64; {} data bytes)",
        store.tensors.len(),
        store.data_bytes(),
    );
    println!("  config.json         {config_bytes:>12} bytes");
    for (name, bytes) in &copied {
        println!("  {name:<19} {bytes:>12} bytes");
    }
    println!("  copied tokenizer files (total) {copied_bytes:>8} bytes");
    println!("  total (dir)         {:>12} bytes", dir_size(&args.out));
    println!("  prng seed           {}", args.seed);
    println!(
        "  ngram total_vocab={} padded={} rows_per_shard={} shards={}",
        spec.total_vocab, spec.padded_vocab, spec.rows_per_shard, SPLIT_NGRAM_PARTS
    );
    println!("  ngram vocab_sizes   {:?}", spec.vocab_sizes);
    println!("  ngram offsets       {:?}", spec.offsets);
    println!("  layer_multipliers   {multipliers:?}");
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("error: {msg}");
            std::process::exit(2);
        }
    };
    if let Err(msg) = run(&args) {
        eprintln!("error: {msg}");
        std::process::exit(1);
    }
}
