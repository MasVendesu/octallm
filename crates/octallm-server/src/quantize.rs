//! `octallm quantize` — build `<model_dir>/octallm-cache/` from a checkpoint.

use crate::util::{format_bytes, parse_quant};
use anyhow::{Context, Result};
use clap::Args as ClapArgs;
use octallm_engine::cache_dir;
use octallm_engine::load::{quantize_model_dir, QuantizeOptions};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, ClapArgs)]
pub struct QuantizeArgs {
    /// Model directory (HF checkpoint).
    #[arg(long)]
    pub model: PathBuf,
    /// Quantization for the dense weights: q4, q8, bf16, f32, q4g64, q8g64.
    #[arg(long, default_value = "q4")]
    pub quant: String,
    /// Quantization for the n-gram (PLE) table (defaults to `--quant`).
    #[arg(long)]
    pub ple_quant: Option<String>,
}

pub fn run(args: &QuantizeArgs, verbose: bool) -> Result<()> {
    let quant = parse_quant(&args.quant)?;
    let ple_quant = match args.ple_quant.as_deref() {
        Some(tag) => parse_quant(tag)?,
        None => quant,
    };
    let out = cache_dir(&args.model);
    println!("model:      {}", args.model.display());
    println!("cache:      {}", out.display());
    println!("quant:      {} (ple: {})", quant.tag(), ple_quant.tag());
    println!("building quantized cache (this reads the full checkpoint once)...");

    let t0 = Instant::now();
    quantize_model_dir(&QuantizeOptions {
        model_dir: args.model.clone(),
        quant,
        ple_quant,
        verbose,
    })
    .with_context(|| format!("quantizing {}", args.model.display()))?;
    let elapsed = t0.elapsed().as_secs_f64();

    println!("done in {elapsed:.1}s. wrote:");
    for name in ["weights.octq", "ple.octq", "meta.json"] {
        let path = out.join(name);
        match std::fs::metadata(&path) {
            Ok(m) if m.is_file() => {
                println!("  {name:<14} {:>10}  {}", format_bytes(m.len()), path.display())
            }
            _ => println!("  {name:<14} {:>10}  <not written>", "-"),
        }
    }
    Ok(())
}
