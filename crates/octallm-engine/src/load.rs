//! Model assembly: backend selection, cache layout, weight + PLE loading.

use crate::backend::*;
use crate::cpu::CpuBackend;
use crate::loader::{Loader, LoadOptions};
use crate::model::Model;
use anyhow::{bail, Context, Result};
use octallm_core::config::TextGeometry;
use octallm_core::quant::Quant;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(usize),
}

impl Device {
    /// Returns Ok(()) when a usable CUDA device is present (used to skip GPU tests).
    pub fn open_probe() -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            crate::cuda::probe()?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            bail!("built without the cuda feature");
        }
        Ok(())
    }
}

impl std::str::FromStr for Device {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "cpu" => Device::Cpu,
            "cuda" | "gpu" => Device::Cuda(0),
            other => {
                if let Some(rest) = other.strip_prefix("cuda:") {
                    Device::Cuda(rest.parse().context("cuda device index")?)
                } else {
                    bail!("unknown device {other} (use cpu, cuda, cuda:N)")
                }
            }
        })
    }
}

/// Where the (10-40 GiB) n-gram table lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleDevice {
    /// memory-mapped on the host, sparse gathers pushed per step (works with <=32 GB GPUs)
    Host,
    /// resident in device memory (best TPS; needs the quantized cache, 96 GB GPUs)
    Device,
    /// pick automatically from the free VRAM once the other weights are loaded
    Auto,
}

impl std::str::FromStr for PleDevice {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "auto" => PleDevice::Auto,
            "host" | "cpu" => PleDevice::Host,
            "device" | "cuda" | "gpu" => PleDevice::Device,
            other => bail!("unknown ple device {other} (use host or device)"),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ModelLoadOptions {
    pub load: LoadOptions,
    pub device: Device,
    pub ple_device: PleDevice,
}

impl Default for ModelLoadOptions {
    fn default() -> Self {
        ModelLoadOptions {
            load: LoadOptions::default(),
            device: Device::Cpu,
            ple_device: PleDevice::Auto,
        }
    }
}

impl ModelDims {
    pub fn from_geom(g: &TextGeometry) -> Self {
        Self::from_geom_with(g, 2048, 32768)
    }

    pub fn from_geom_with(g: &TextGeometry, nmax: usize, max_seq_len: usize) -> Self {
        ModelDims {
            nmax,
            max_seq_len,
            vocab_size: g.vocab_size,
            hidden_size: g.hidden_size,
            num_layers: g.num_layers,
            num_q_heads: g.num_q_heads,
            num_kv_heads: g.num_kv_heads,
            head_dim: g.head_dim,
            rotary_dim: g.rotary_dim,
            inv_freq: g.inv_freq.clone(),
            rms_eps: g.rms_norm_eps,
            hc_count: g.hc_count,
            hc_hidden: g.hc_hidden,
            hc_lowrank: g.hc_lowrank,
            num_experts: g.num_experts,
            top_k: g.num_experts_per_tok,
            moe_intermediate: g.moe_intermediate,
            shared_intermediate: g.shared_intermediate,
            norm_topk_prob: g.norm_topk_prob,
            la_num_k_heads: g.la_num_k_heads,
            la_num_v_heads: g.la_num_v_heads,
            la_key_head_dim: g.la_key_head_dim,
            la_value_head_dim: g.la_value_head_dim,
            la_conv_dim: g.la_conv_dim,
            conv_kernel_dim: g.conv_kernel_dim,
            la_gate_sigmoid: g.la_output_gate_sigmoid,
            ple_short_conv_state_len: g.ple_short_conv_state_len,
            ngram_context_len: g.ngram_size.saturating_sub(1),
            ple_embed_dim: g.ple_embed_dim,
            ngram_heads: g.ngram_heads,
            ngram_head_dim: g.ngram_head_dim,
            indexer_n_heads: g.indexer_n_heads,
            indexer_kv_heads: g.indexer_kv_heads,
            indexer_head_dim: g.indexer_head_dim,
            indexer_compress_ratio: g.indexer_compress_ratio,
            indexer_budget: g.indexer_budget,
            indexer_groups_max: max_seq_len / g.indexer_compress_ratio + 2,
        }
    }
}

pub fn cache_layout(g: &TextGeometry, opts: &LoadOptions) -> CacheLayout {
    let layers: Vec<CacheLayerLayout> = g
        .layer_kinds
        .iter()
        .map(|k| match k {
            octallm_core::config::LayerKind::Linear => CacheLayerLayout::Linear,
            octallm_core::config::LayerKind::Indexed => CacheLayerLayout::Indexed,
        })
        .collect();
    CacheLayout {
        num_slots: opts.num_slots,
        block_size: opts.kv_block_size,
        num_blocks: opts.num_blocks,
        max_seq_len: opts.max_seq_len,
        layers,
        hidden_size: g.hidden_size,
        num_q_heads: g.num_q_heads,
        num_kv_heads: g.num_kv_heads,
        head_dim: g.head_dim,
        rotary_dim: g.rotary_dim,
        inv_freq: g.inv_freq.clone(),
        la_num_v_heads: g.la_num_v_heads,
        la_num_k_heads: g.la_num_k_heads,
        la_key_head_dim: g.la_key_head_dim,
        la_value_head_dim: g.la_value_head_dim,
        la_conv_dim: g.la_conv_dim,
        conv_kernel_dim: g.conv_kernel_dim,
        la_gate_sigmoid: g.la_output_gate_sigmoid,
        hc_count: g.hc_count,
        hc_hidden: g.hc_hidden,
        ple_short_conv_state_len: g.ple_short_conv_state_len,
        ngram_context_len: g.ngram_size.saturating_sub(1),
        indexer_n_heads: g.indexer_n_heads,
        indexer_kv_heads: g.indexer_kv_heads,
        indexer_head_dim: g.indexer_head_dim,
        indexer_compress_ratio: g.indexer_compress_ratio,
        indexer_groups_max: opts.max_seq_len / g.indexer_compress_ratio + 2,
        dtype: DType::F32,
        kv_dtype: DType::F32,
        state_dtype: DType::F32,
        kv_quant: match opts.kv_bits {
            4 => Quant::Int4 { gs: 128 },
            8 => Quant::Int8 { gs: 128 },
            _ => Quant::Bf16,
        },
        kv_i8: opts.kv_bits == 8,
        kv_i4: opts.kv_bits == 4,
        idx_bits: opts.kv_bits,
        kv_in_ram: opts.kv_in_ram,
    }
}

/// Location of a quantized cache directory produced by `octallm quantize`.
pub fn cache_dir(model_dir: &Path) -> PathBuf {
    model_dir.join("octallm-cache")
}

/// Sizes the KV page pool from whatever VRAM is free after the weights are loaded.
///
/// `--num-blocks 0` (the default) means "use the card": reserve ~1.5 GiB for
/// activations/scratch, then fill up to 96 % of the remaining budget with pages.
pub fn auto_num_blocks(layout: &CacheLayout, backend: &dyn Backend, num_slots: usize) -> usize {
    const RESERVE: u64 = 1536 << 20;
    let free = if layout.kv_in_ram {
        host_available_bytes().saturating_sub(24 << 30) // leave room for the OS/page cache
    } else {
        backend.free_memory()
    };
    let max_blocks = (layout.max_seq_len.div_ceil(layout.block_size) * num_slots).max(1);
    if free == 0 {
        // Unknown (CPU backend): keep a conservative default.
        return 4096.min(max_blocks);
    }
    let usable = free.saturating_sub(RESERVE);
    let usable = (usable as f64 * 0.96) as u64;
    let kv_row = layout.kv_row_len() as u64;
    let elem = if layout.kv_i8 { 1 } else { 2 };
    let per_block = layout.num_indexed() as u64 * layout.block_size as u64 * kv_row * elem * 2
        + layout.num_indexed() as u64 * layout.block_size as u64 * layout.num_kv_heads as u64 * 4 * 2;
    let blocks = (usable / per_block.max(1)) as usize;
    let blocks = blocks.clamp(64, max_blocks);
    tracing::info!(
        "kv pool: {:.1} GiB free, {:.0} KiB per page -> {} pages ({} tokens of context)",
        free as f64 / (1u64 << 30) as f64,
        per_block as f64 / 1024.0,
        blocks,
        blocks * layout.block_size
    );
    blocks
}

/// Free host RAM (Linux `/proc/meminfo`).
pub fn host_available_bytes() -> u64 {
    let txt = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().trim_end_matches("kB").trim().parse().unwrap_or(0);
            return kb * 1024;
        }
    }
    0
}

pub fn load_model(opts: &ModelLoadOptions) -> Result<(Model, TextGeometry)> {
    let dir = &opts.load.model_dir;
    let loader = Loader::open(dir, opts.load.clone())?;
    let geom = loader.geom.clone();
    if opts.load.verbose {
        tracing::info!(
            "model: {} layers ({} linear, {} indexed), hidden {}, experts {} top-{}, hc {}",
            geom.num_layers,
            geom.num_linear_layers(),
            geom.num_indexed_layers(),
            geom.hidden_size,
            geom.num_experts,
            geom.num_experts_per_tok,
            geom.hc_count
        );
        tracing::info!(
            "params: {:.2}B total, ~{:.2}B active/token",
            geom.total_params() as f64 / 1e9,
            geom.approx_active_params() as f64 / 1e9
        );
        tracing::info!(
            "ngram table: {} rows x {} ({} GiB bf16)",
            geom.ngram_padded_vocab,
            geom.ngram_head_dim,
            (geom.ngram_padded_vocab * geom.ngram_head_dim * 2) as f64 / (1u64 << 30) as f64
        );
        tracing::info!("quant: {}", opts.load.quant.tag());
    }

    let mut backend: Box<dyn Backend> = match opts.device {
        Device::Cpu => Box::new(CpuBackend::new()),
        Device::Cuda(idx) => {
            #[cfg(feature = "cuda")]
            {
                Box::new(crate::cuda::CudaBackend::new_with(
                    idx,
                    !opts.load.disable_tc,
                    opts.load.tc_min_tokens,
                )?)
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = idx;
                bail!("this binary was built without the `cuda` feature; rebuild with --features cuda or use --device cpu");
            }
        }
    };

    let mut layout = cache_layout(&geom, &opts.load);
    let dims = ModelDims::from_geom_with(&geom, opts.load.max_batch_tokens, opts.load.max_seq_len);
    layout.dtype = backend.dtype();
    layout.kv_dtype = backend.dtype();
    layout.state_dtype = DType::F32;
    // The CPU reference always keeps an exact f32 KV cache.
    let on_gpu = matches!(opts.device, Device::Cuda(_));
    layout.kv_i8 = opts.load.kv_bits == 8 && on_gpu;
    layout.kv_i4 = opts.load.kv_bits == 4 && on_gpu;
    layout.idx_bits = if layout.kv_i8 || layout.kv_i4 { opts.load.kv_bits } else { 0 };
    layout.kv_in_ram = opts.load.kv_in_ram && on_gpu;

    // ---- weights ----
    let weights = if let Some(cache) = find_weights_cache(dir) {
        if opts.load.verbose {
            tracing::info!("loading quantized weights from {}", cache.display());
        }
        let meta = crate::loader::OctqMeta::read(&cache)?;
        if meta.fingerprint != crate::loader::OctqMeta::fingerprint(&geom) {
            bail!(
                "quantized cache {} was built for a different model; re-run `octallm quantize`",
                cache.display()
            );
        }
        let bytes = octallm_core::TableBytes::from_file(&cache)?;
        let keys = crate::loader::OctqKeyMap::new(&meta);
        crate::loader::read_octq_weights(backend.as_mut(), &geom, &meta, &bytes, &keys)?
    } else {
        if opts.load.verbose {
            tracing::info!("no quantized cache found: quantizing {} weights on the fly", opts.load.quant.tag());
        }
        loader.load_weights(backend.as_mut())?
    };

    // ---- n-gram (PLE) table ----
    let (ple, ple_weight) = if geom.ple_layers.is_empty() {
        (None, None)
    } else {
        let ple_layer = geom.ple_layers[0];
        let ple_cache = opts
            .load
            .ple_cache
            .clone()
            .or_else(|| find_ple_cache(dir));
        // Resolve `auto` from the currently free VRAM (the other weights are loaded
        // by now, so this is the real remaining budget).
        let ple_device = match opts.ple_device {
            PleDevice::Auto => {
                let free = backend.free_memory();
                let need = ple_cache
                    .as_ref()
                    .and_then(|p| std::fs::metadata(p).ok())
                    .map(|m| m.len() as u64)
                    .unwrap_or(0);
                let reserve: u64 = 4 << 30; // activations + KV headroom
                // Device-resident PLE needs the quantized cache; without it the
                // table would have to be quantized on the fly (40 GB of shards).
                if need > 0 && free > need + reserve {
                    tracing::info!(
                        "ple-device auto: {:.1} GiB free, table needs {:.1} GiB -> device",
                        free as f64 / (1u64 << 30) as f64,
                        need as f64 / (1u64 << 30) as f64
                    );
                    PleDevice::Device
                } else {
                    tracing::info!(
                        "ple-device auto: {:.1} GiB free, table needs {:.1} GiB -> host (mmap)",
                        free as f64 / (1u64 << 30) as f64,
                        need as f64 / (1u64 << 30) as f64
                    );
                    PleDevice::Host
                }
            }
            other => other,
        };
        match (ple_device, ple_cache) {
            (PleDevice::Auto, _) => unreachable!("auto resolved above"),
            (PleDevice::Device, Some(cache)) => {
                let meta = crate::loader::OctqMeta::read(&cache)?;
                let (rows, cols, quant) = match &meta.kind {
                    crate::loader::OctqKind::Table { rows, cols, quant } => (*rows, *cols, *quant),
                    _ => bail!("{} is not a table file", cache.display()),
                };
                if cols != geom.ngram_head_dim {
                    bail!("PLE cache column count {cols} != {}", geom.ngram_head_dim);
                }
                if opts.load.verbose {
                    tracing::info!(
                        "PLE table on device: {} rows x {} {} ({:.2} GiB)",
                        rows,
                        cols,
                        quant.tag(),
                        (quant.blob_len(rows, cols)) as f64 / (1u64 << 30) as f64
                    );
                }
                let id = backend.weight(rows, cols, quant);
                let bytes = octallm_core::TableBytes::from_file(&cache)?;
                backend.weight_upload(id, &bytes[meta.data_off..meta.data_off + quant.blob_len(rows, cols)]);
                (None, Some(id))
            }
            (PleDevice::Device, None) => {
                bail!(
                    "PLE table on the device requires a {} cache; run `octallm quantize --ple-quant q4` first",
                    cache_dir(dir).join("ple.octq").display()
                )
            }
            (PleDevice::Host, Some(cache)) => {
                if opts.load.verbose {
                    tracing::info!("PLE table: mmap {}", cache.display());
                }
                (Some(crate::loader::load_ple_from_octq_public(&cache, geom.ngram_head_dim)?), None)
            }
            (PleDevice::Host, None) => {
                if opts.load.verbose {
                    tracing::info!("PLE table: mmap bf16 shards from checkpoint");
                }
                (Some(loader.load_ple_table(dir, ple_layer)?), None)
            }
        }
    };

    let nmax = opts.load.max_batch_tokens;
    let num_slots = opts.load.num_slots;
    if layout.num_blocks == 0 {
        layout.num_blocks = auto_num_blocks(&layout, backend.as_ref(), num_slots);
    }
    let model = Model::new(geom.clone(), backend, dims, weights, ple, ple_weight, nmax, num_slots, layout)?;
    if opts.load.verbose {
        let total = model.backend.device_memory_used();
        if total > 0 {
            tracing::info!(
                "vram in use by the engine: {:.2} GiB (frontend's own accounting; \
                 weights + activations + KV pool)",
                total as f64 / (1u64 << 30) as f64
            );
        }
    }
    Ok((model, geom))
}

fn find_weights_cache(model_dir: &Path) -> Option<PathBuf> {
    let p = cache_dir(model_dir).join("weights.octq");
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

fn find_ple_cache(model_dir: &Path) -> Option<PathBuf> {
    let p = cache_dir(model_dir).join("ple.octq");
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

#[derive(Debug, Clone)]
pub struct QuantizeOptions {
    pub model_dir: PathBuf,
    pub quant: Quant,
    pub ple_quant: Quant,
    /// optionally copy/inspect only: write the cache next to the checkpoint
    pub verbose: bool,
}

/// Builds `<model_dir>/octallm-cache/{weights.octq,ple.octq,meta.json}`.
///
/// This is a one-time pass over the 112 GiB bf16 checkpoint; afterwards the
/// engine loads the cache with a single pass of aligned copies to the device.
pub fn quantize_model_dir(opts: &QuantizeOptions) -> Result<()> {
    use octallm_core::quant::Quant;
    let dir = &opts.model_dir;
    let geom = TextGeometry::from_dir(dir)?;
    let set = octallm_core::safetensors::SafetensorsSet::open(dir)?;
    let out = cache_dir(dir);
    std::fs::create_dir_all(&out)?;

    let weights_path = out.join("weights.octq");
    let t0 = std::time::Instant::now();
    let count = std::sync::atomic::AtomicUsize::new(0);
    let meta = crate::loader::quantize_checkpoint(
        &set,
        &geom,
        &weights_path,
        opts.quant,
        4 << 20,
        &|name: &str, bytes: usize| {
            let c = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if opts.verbose && c % 100 == 0 {
                tracing::info!("  [{c}] {name} ({:.1} MiB)", bytes as f64 / 1048576.0);
            }
        },
    )?;
    if opts.verbose {
        tracing::info!(
            "weights: {} tensors, {:.2} GiB, {:.1}s -> {}",
            meta.tensors.len(),
            std::fs::metadata(&weights_path)?.len() as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64(),
            weights_path.display()
        );
    }

    if !geom.ple_layers.is_empty() {
        let ple_path = out.join("ple.octq");
        let t0 = std::time::Instant::now();
        let meta = crate::loader::quantize_ple_table(
            &set,
            &geom,
            geom.ple_layers[0],
            opts.ple_quant,
            &ple_path,
            64 << 10,
        )?;
        if opts.verbose {
            tracing::info!(
                "ple table: {} rows, {:.2} GiB, {:.1}s -> {}",
                geom.ngram_padded_vocab,
                std::fs::metadata(&ple_path)?.len() as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64(),
                ple_path.display()
            );
        }
        let _ = meta;
    }

    // metadata for `octallm info`
    let info = serde_json::json!({
        "format": "octallm-quant-v1",
        "model_dir": dir.display().to_string(),
        "fingerprint": crate::loader::OctqMeta::fingerprint(&geom),
        "quant": opts.quant.tag(),
        "ple_quant": if geom.ple_layers.is_empty() { String::new() } else { opts.ple_quant.tag() },
        "quant_code": opts.quant,
        "ple_quant_code": opts.ple_quant,
        "hidden_size": geom.hidden_size,
        "num_layers": geom.num_layers,
        "num_experts": geom.num_experts,
        "num_experts_per_tok": geom.num_experts_per_tok,
        "vocab_size": geom.vocab_size,
        "ngram_padded_vocab": geom.ngram_padded_vocab,
        "total_params": geom.total_params(),
        "active_params": geom.approx_active_params(),
    });
    std::fs::write(out.join("meta.json"), serde_json::to_vec_pretty(&info)?)?;
    let _ = Quant::Bf16;
    Ok(())
}
