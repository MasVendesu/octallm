//! `octallm info` — print the model geometry and cache status.

use crate::util::format_bytes;
use anyhow::{Context, Result};
use clap::Args as ClapArgs;
use octallm_core::config::TextGeometry;
use octallm_engine::cache_dir;
use std::path::PathBuf;

#[derive(Debug, ClapArgs)]
pub struct InfoArgs {
    /// Model directory (HF checkpoint).
    #[arg(long)]
    pub model: PathBuf,
}

pub fn run(args: &InfoArgs) -> Result<()> {
    let dir = &args.model;
    let geom = TextGeometry::from_dir(dir)
        .with_context(|| format!("reading model config from {}", dir.display()))?;

    println!("model:            {}", dir.display());
    if !geom.raw.architectures.is_empty() {
        println!("architecture:     {}", geom.raw.architectures.join(", "));
    }
    if let Some(t) = &geom.raw.model_type {
        println!("model type:       {t}");
    }
    println!(
        "layers:           {} ({} linear-attention, {} indexed-attention)",
        geom.num_layers,
        geom.num_linear_layers(),
        geom.num_indexed_layers()
    );
    println!("hidden size:      {}", geom.hidden_size);
    println!(
        "attention:        {} q heads, {} kv heads, head dim {}, rotary dim {}",
        geom.num_q_heads, geom.num_kv_heads, geom.head_dim, geom.rotary_dim
    );
    println!("rope theta:       {}", geom.rope_theta);
    println!(
        "experts:          {} (top-{} active, norm_topk_prob={})",
        geom.num_experts, geom.num_experts_per_tok, geom.norm_topk_prob
    );
    println!(
        "moe hidden:       {} (shared {})",
        geom.moe_intermediate, geom.shared_intermediate
    );
    println!(
        "hyper connects:   {} streams, lowrank {}, hidden {}",
        geom.hc_count, geom.hc_lowrank, geom.hc_hidden
    );
    println!(
        "vocab:            {} (tokenizer {}, bos {:?})",
        geom.vocab_size,
        geom.vocab_size,
        geom.bos_token_id
    );
    println!("eos token ids:    {:?}", geom.eos_token_ids);
    println!(
        "parameters:       {:.3}B total, ~{:.3}B active/token",
        geom.total_params() as f64 / 1e9,
        geom.approx_active_params() as f64 / 1e9
    );
    println!(
        "ngram (PLE):      {} layers {:?}, {} rows x {} ({} bf16)",
        geom.ple_layers.len(),
        geom.ple_layers,
        geom.ngram_padded_vocab,
        geom.ngram_head_dim,
        format_bytes((geom.ngram_padded_vocab * geom.ngram_head_dim * 2) as u64)
    );
    println!(
        "indexer:          {} heads, head dim {}, budget {}, compress ratio {}",
        geom.indexer_n_heads, geom.indexer_head_dim, geom.indexer_budget, geom.indexer_compress_ratio
    );
    println!(
        "max positions:    {}",
        geom.max_position_embeddings
    );

    // tokenizer path
    let tokenizer = ["tokenizer.json", "tokenizer-compat/tokenizer.json"]
        .iter()
        .map(|p| dir.join(p))
        .find(|p| p.exists());
    match tokenizer {
        Some(p) => println!("tokenizer:        {}", p.display()),
        None => println!("tokenizer:        <not found>"),
    }

    // quantized cache
    let cache = cache_dir(dir);
    println!("cache dir:        {}", cache.display());
    match file_status(&cache.join("weights.octq")) {
        Some(sz) => println!("  weights.octq:   present ({sz})"),
        None => println!("  weights.octq:   not found (weights are quantized on the fly when loading)"),
    }
    if !geom.ple_layers.is_empty() {
        match file_status(&cache.join("ple.octq")) {
            Some(sz) => println!("  ple.octq:       present ({sz})"),
            None => println!("  ple.octq:       not found (PLE table is mmapped from the checkpoint)"),
        }
    }
    let meta_path = cache.join("meta.json");
    if meta_path.exists() {
        println!("  meta.json:      present ({})", meta_path.display());
        match std::fs::read_to_string(&meta_path) {
            Ok(text) => match serde_json::from_str::<serde_json::Value>(&text) {
                Ok(v) => {
                    let pretty = serde_json::to_string_pretty(&v).unwrap_or(text);
                    for line in pretty.lines() {
                        println!("    {line}");
                    }
                }
                Err(_) => println!("    {text}"),
            },
            Err(e) => println!("    <unreadable: {e}>"),
        }
    } else {
        println!("  meta.json:      not found");
    }

    Ok(())
}

fn file_status(path: &std::path::Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    Some(format_bytes(meta.len()))
}
