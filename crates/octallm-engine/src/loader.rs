//! Weight loading: safetensors (optionally quantized on the fly) and the
//! `octallm` quantized cache format.
//!
//! The 55.9 B-parameter reference checkpoint is 112 GiB of bf16. The engine never
//! needs the vision tower, and the ~41 GiB n-gram (PLE) embedding table is only
//! ever read through sparse gathers, so it is *never* materialised in device
//! memory by default: it is memory-mapped and gathered on the host, which keeps a
//! single-GPU setup viable.

use crate::backend::*;
use anyhow::{anyhow, bail, Context, Result};
use octallm_core::config::{LayerKind, TextGeometry};
use octallm_core::quant::{dequant_row_range, quantize_from_f32, Quant};
use octallm_core::safetensors::SafetensorsSet;
use octallm_core::TableBytes;
use std::path::{Path, PathBuf};

/// One contiguous row range of the n-gram embedding table. A sharded checkpoint
/// gives one part per shard, which lets us gather rows straight out of the mmap.
pub struct HostPart {
    pub bytes: TableBytes,
    pub base_row: usize,
    pub rows: usize,
    /// byte offset of the part's row data
    pub data_off: usize,
}

pub struct HostTable {
    pub quant: Quant,
    pub cols: usize,
    pub rows: usize,
    pub parts: Vec<HostPart>,
}

impl HostTable {
    pub fn gather_bf16(&self, row_ids: &[u32], out: &mut [u16]) {
        let cols = self.cols;
        debug_assert_eq!(out.len(), row_ids.len() * cols);
        for (slot, &rid) in row_ids.iter().enumerate() {
            let dst = &mut out[slot * cols..(slot + 1) * cols];
            let row = rid as usize;
            if row >= self.rows {
                dst.fill(0);
                continue;
            }
            let part = match self.parts.binary_search_by(|p| p.base_row.cmp(&row)) {
                Ok(i) => &self.parts[i],
                Err(0) => &self.parts[0],
                Err(i) => &self.parts[i - 1],
            };
            let local = row - part.base_row;
            gather_one(self.quant, &part.bytes[part.data_off..], part.rows, cols, local, dst);
        }
    }
}

fn gather_one(quant: Quant, b: &[u8], rows: usize, cols: usize, r: usize, dst: &mut [u16]) {
    use octallm_core::quant::f16_bits_to_f32;
    let groups = cols.div_ceil(quant.group().max(1));
    let row_data = match quant {
        Quant::Int4 { .. } => cols.div_ceil(2),
        _ => cols,
    };
    let scale_base = rows * row_data;
    match quant {
        Quant::Bf16 => {
            let src = r * cols * 2;
            for (c, d) in dst.iter_mut().enumerate() {
                *d = u16::from_le_bytes([b[src + c * 2], b[src + c * 2 + 1]]);
            }
        }
        Quant::F32 => {
            let src = r * cols * 4;
            for (c, d) in dst.iter_mut().enumerate() {
                let v = f32::from_le_bytes([
                    b[src + c * 4],
                    b[src + c * 4 + 1],
                    b[src + c * 4 + 2],
                    b[src + c * 4 + 3],
                ]);
                *d = half::bf16::from_f32(v).to_bits();
            }
        }
        Quant::Int4 { gs } => {
            let row = &b[r * row_data..(r + 1) * row_data];
            for (c, d) in dst.iter_mut().enumerate() {
                let gi = r * groups + c / gs;
                let s = f16_bits_to_f32(u16::from_le_bytes([
                    b[scale_base + gi * 2],
                    b[scale_base + gi * 2 + 1],
                ]));
                let byte = row[c / 2];
                let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                *d = half::bf16::from_f32((nib as i32 - 8) as f32 * s).to_bits();
            }
        }
        Quant::Int8 { gs } => {
            let row = &b[r * row_data..(r + 1) * row_data];
            for (c, d) in dst.iter_mut().enumerate() {
                let gi = r * groups + c / gs;
                let s = f16_bits_to_f32(u16::from_le_bytes([
                    b[scale_base + gi * 2],
                    b[scale_base + gi * 2 + 1],
                ]));
                *d = half::bf16::from_f32(row[c] as i8 as f32 * s).to_bits();
            }
        }
    }
}

/// All weight handles of the text tower.
pub struct Weights {
    pub embed: WeightId,
    pub lm_head: WeightId,
    pub mixer_norm: WeightId,
    pub mixer_down: WeightId,
    pub mixer_up: WeightId,
    pub layers: Vec<LayerWeights>,
}

pub struct LayerWeights {
    pub kind: LayerKind,
    // hyper connections
    pub attn_norm: WeightId,
    pub attn_down: WeightId,
    pub attn_up: WeightId,
    pub attn_inject: WeightId,
    pub mlp_norm: WeightId,
    pub mlp_down: WeightId,
    pub mlp_up: WeightId,
    pub mlp_inject: WeightId,
    // MoE (all layers)
    pub router: WeightId,
    pub experts_gate_up: WeightId,
    pub experts_down: WeightId,
    pub shared_gate: WeightId,
    pub shared_up: WeightId,
    pub shared_down: WeightId,
    pub shared_gate_sig: WeightId,
    // linear attention
    pub in_qkv: WeightId,
    pub in_z: WeightId,
    pub in_b: WeightId,
    pub in_a: WeightId,
    pub conv1d: WeightId,
    pub a_log: WeightId,
    pub dt_bias: WeightId,
    pub la_norm: WeightId,
    pub out_proj: WeightId,
    // indexed attention
    pub q_proj: WeightId,
    pub k_proj: WeightId,
    pub v_proj: WeightId,
    pub o_proj: WeightId,
    pub q_norm: WeightId,
    pub k_norm: WeightId,
    pub indexer_qk: WeightId,
    pub indexer_q_norm: WeightId,
    pub indexer_k_norm: WeightId,
    // PLE
    pub ple: Option<PleWeights>,
}

pub struct PleWeights {
    pub key_proj: WeightId,
    pub value_proj: WeightId,
    pub norm_key: WeightId,
    pub norm_query: WeightId,
    pub norm_conv: WeightId,
    pub conv1d: WeightId,
}

/// Sentinel handle for weights that do not exist on a layer.
const NONE: WeightId = WeightId::MAX;

fn placeholder() -> WeightId {
    NONE
}

#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub model_dir: PathBuf,
    /// quantization for the always-active linears (q4 recommended)
    pub quant: Quant,
    /// quantization for the huge n-gram table; `None` keeps the checkpoint dtype
    pub ple_quant: Option<Quant>,
    /// force reading the n-gram table from a separate `.octq` file
    pub ple_cache: Option<PathBuf>,
    pub max_batch_tokens: usize,
    pub num_slots: usize,
    pub max_seq_len: usize,
    pub kv_block_size: usize,
    pub num_blocks: usize,
    /// KV cache + indexer keys precision: 0 = checkpoint dtype (bf16), 8, or 4 bits
    pub kv_bits: u8,
    /// where the KV page pool lives: false = VRAM, true = pinned host RAM
    pub kv_in_ram: bool,
    /// disable the tensor-core prefill GEMM (debug/validation)
    pub disable_tc: bool,
    /// token count from which prefill uses tensor cores instead of the GEMV path
    pub tc_min_tokens: usize,
    pub verbose: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            model_dir: PathBuf::new(),
            quant: Quant::Bf16,
            ple_quant: None,
            ple_cache: None,
            max_batch_tokens: 2048,
            num_slots: 4,
            max_seq_len: 8192,
            kv_block_size: 16,
            num_blocks: 0,
            kv_bits: 8,
            kv_in_ram: false,
            disable_tc: false,
            tc_min_tokens: usize::MAX, // TC GEMM not validated yet: keep the GEMV path
            verbose: true,
        }
    }
}

/// Resolves a checkpoint tensor name from a canonical suffix. Checkpoints may be
/// multimodal (`model.language_model.…`), text-only (`model.…`) or bare.
fn resolve_key<'a>(set: &'a SafetensorsSet, suffix: &str) -> Option<&'a str> {
    let candidates = [
        format!("model.language_model.{suffix}"),
        format!("model.{suffix}"),
        suffix.to_string(),
    ];
    for c in candidates {
        if let Some(k) = set.names().find(|k| k.as_str() == c.as_str()) {
            return Some(k.as_str());
        }
    }
    None
}

fn tensor_shape_2d(name: &str, shape: &[usize]) -> Result<(usize, usize)> {
    match shape.len() {
        1 => Ok((1, shape[0])),
        2 => Ok((shape[0], shape[1])),
        3 => Ok((shape[0] * shape[1], shape[2])),
        n => bail!("tensor {name}: unsupported rank {n}"),
    }
}

pub struct Loader {
    pub set: SafetensorsSet,
    pub geom: TextGeometry,
    pub opts: LoadOptions,
    cached_f32: parking_lot::Mutex<std::collections::HashMap<String, Vec<f32>>>,
}

impl Loader {
    pub fn open(model_dir: &Path, opts: LoadOptions) -> Result<Self> {
        let geom = TextGeometry::from_dir(model_dir)?;
        let set = SafetensorsSet::open(model_dir)
            .with_context(|| format!("opening safetensors in {}", model_dir.display()))?;
        Ok(Loader { set, geom, opts, cached_f32: Default::default() })
    }

    fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        if let Some(v) = self.cached_f32.lock().get(name) {
            return Ok(v.clone());
        }
        let v = self.set.to_f32(name)?;
        if v.len() <= 64 << 20 {
            self.cached_f32.lock().insert(name.to_string(), v.clone());
        }
        Ok(v)
    }

    fn load_matrix(
        &self,
        backend: &mut dyn Backend,
        suffix: &str,
        quant: Quant,
        required: bool,
    ) -> Result<WeightId> {
        let Some(key) = resolve_key(&self.set, suffix) else {
            if required {
                bail!("missing tensor {suffix}");
            }
            return Ok(placeholder());
        };
        let info = self.set.info(key)?;
        let (rows, cols) = tensor_shape_2d(&key.to_string(), &info.shape)?;
        let id = backend.weight(rows, cols, quant);
        // Fast path: bf16 checkpoint to bf16 device copy (no float round-trip).
        if quant == Quant::Bf16 && info.dtype == octallm_core::safetensors::StDtype::BF16 {
            let bytes = self.set.bytes(key)?;
            backend.weight_upload(id, bytes);
            return Ok(id);
        }
        let f32v = self.tensor_f32(key)?;
        let blob = quantize_from_f32(quant, &f32v, rows, cols);
        backend.weight_upload(id, &blob);
        Ok(id)
    }

    fn load_vector(&self, backend: &mut dyn Backend, suffix: &str, required: bool) -> Result<WeightId> {
        self.load_matrix(backend, suffix, Quant::Bf16, required)
    }

    /// Loads the n-gram table: either from a quantized cache file or straight
    /// from the (possibly sharded) bf16 checkpoint via mmap.
    pub fn load_ple_table(
        &self,
        model_dir: &Path,
        ple_layer: usize,
    ) -> Result<HostTable> {
        let cols = self.geom.ngram_head_dim;
        if let Some(cache) = &self.opts.ple_cache {
            return load_ple_from_octq(cache, cols);
        }
        let layer_suffix =
            format!("layers.{ple_layer}.ple.ple_embedding.ngram_embedding");
        let first = format!("{layer_suffix}.shard_0.weight");
        if resolve_key(&self.set, &first).is_some() {
            let nparts = self.geom.ngram_split_parts;
            let mut parts = Vec::with_capacity(nparts);
            let mut base_row = 0usize;
            for i in 0..nparts {
                let suffix = format!("{layer_suffix}.shard_{i}.weight");
                let key = resolve_key(&self.set, &suffix)
                    .ok_or_else(|| anyhow!("missing PLE shard {suffix}"))?;
                let info = self.set.info(key)?;
                let (rows, c) = (info.shape[0], info.shape[1]);
                if c != cols {
                    bail!("PLE shard {i} has {c} columns, expected {cols}");
                }
                let _quant = match info.dtype {
                    octallm_core::safetensors::StDtype::BF16 => Quant::Bf16,
                    octallm_core::safetensors::StDtype::F32 => Quant::F32,
                    d => bail!("PLE shard dtype {d:?} not supported for zero-copy mmap"),
                };
                let (file_idx, abs) = self.set.tensor_abs_offset(key)?;
                parts.push(HostPart {
                    bytes: TableBytes::Mapped(self.set.file_mmap(file_idx)),
                    base_row,
                    rows,
                    data_off: abs,
                });
                base_row += rows;
            }
            return Ok(HostTable { quant: Quant::Bf16, cols, rows: base_row, parts });
        }
        // Single (non-sharded) table
        let suffix = format!("{layer_suffix}.weight");
        let key = resolve_key(&self.set, &suffix)
            .ok_or_else(|| anyhow!("PLE table not found ({suffix})"))?;
        let info = self.set.info(key)?;
        let (rows, c) = (info.shape[0], info.shape[1]);
        if c != cols {
            bail!("PLE table has {c} columns, expected {cols}");
        }
        let dtype = info.dtype;
        let (file_idx, abs) = self.set.tensor_abs_offset(key)?;
        let quant = match dtype {
            octallm_core::safetensors::StDtype::BF16 => Quant::Bf16,
            octallm_core::safetensors::StDtype::F32 => Quant::F32,
            _ => bail!("PLE table dtype {dtype:?} unsupported"),
        };
        let _ = model_dir;
        Ok(HostTable {
            quant,
            cols,
            rows,
            parts: vec![HostPart {
                bytes: TableBytes::Mapped(self.set.file_mmap(file_idx)),
                base_row: 0,
                rows,
                data_off: abs,
            }],
        })
    }

    pub fn load_weights(&self, backend: &mut dyn Backend) -> Result<Weights> {
        let g = &self.geom;
        let quant = self.opts.quant;
        let log = |s: &str| {
            if self.opts.verbose {
                tracing::info!("{s}");
            }
        };
        log("loading embeddings + lm_head");
        let embed = self.load_matrix(backend, "embed_tokens.weight", Quant::Bf16, true)?;
        let lm_head = if g.tie_word_embeddings {
            embed
        } else {
            self.load_matrix(backend, "lm_head.weight", quant, true)?
        };
        let mixer_norm = self.load_vector(backend, "hyper_connection_mixer.hc_norm.weight", true)?;
        let mixer_down =
            self.load_matrix(backend, "hyper_connection_mixer.input_mix_weight_down.weight", quant, true)?;
        let mixer_up =
            self.load_matrix(backend, "hyper_connection_mixer.input_mix_weight_up.weight", quant, true)?;

        let mut layers = Vec::with_capacity(g.num_layers);
        for i in 0..g.num_layers {
            let p = format!("layers.{i}.");
            let kind = g.layer_kinds[i];
            let attn_norm = self.load_vector(backend, &format!("{p}attn_hyper_connection.hc_norm.weight"), true)?;
            let attn_down = self.load_matrix(
                backend,
                &format!("{p}attn_hyper_connection.input_mix_weight_down.weight"),
                quant,
                true,
            )?;
            let attn_up =
                self.load_matrix(backend, &format!("{p}attn_hyper_connection.input_mix_weight_up.weight"), quant, true)?;
            let attn_inject = self.load_matrix(
                backend,
                &format!("{p}attn_hyper_connection.block_inject_weight.weight"),
                Quant::Bf16,
                true,
            )?;
            let mlp_norm = self.load_vector(backend, &format!("{p}mlp_hyper_connection.hc_norm.weight"), true)?;
            let mlp_down = self.load_matrix(
                backend,
                &format!("{p}mlp_hyper_connection.input_mix_weight_down.weight"),
                quant,
                true,
            )?;
            let mlp_up =
                self.load_matrix(backend, &format!("{p}mlp_hyper_connection.input_mix_weight_up.weight"), quant, true)?;
            let mlp_inject = self.load_matrix(
                backend,
                &format!("{p}mlp_hyper_connection.block_inject_weight.weight"),
                Quant::Bf16,
                true,
            )?;
            let router = self.load_matrix(backend, &format!("{p}mlp.gate.weight"), quant, true)?;
            let experts_gate_up = self.load_matrix(backend, &format!("{p}mlp.experts.gate_up_proj"), quant, true)?;
            let experts_down = self.load_matrix(backend, &format!("{p}mlp.experts.down_proj"), quant, true)?;
            let shared_gate = self.load_matrix(backend, &format!("{p}mlp.shared_expert.gate_proj.weight"), quant, true)?;
            let shared_up = self.load_matrix(backend, &format!("{p}mlp.shared_expert.up_proj.weight"), quant, true)?;
            let shared_down =
                self.load_matrix(backend, &format!("{p}mlp.shared_expert.down_proj.weight"), quant, true)?;
            let shared_gate_sig =
                self.load_matrix(backend, &format!("{p}mlp.shared_expert_gate.weight"), Quant::Bf16, true)?;

            let (in_qkv, in_z, in_b, in_a, conv1d, a_log, dt_bias, la_norm, out_proj);
            let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, indexer_qk, indexer_q_norm, indexer_k_norm);
            if kind == LayerKind::Linear {
                in_qkv = self.load_matrix(backend, &format!("{p}linear_attn.in_proj_qkv.weight"), quant, true)?;
                in_z = self.load_matrix(backend, &format!("{p}linear_attn.in_proj_z.weight"), quant, true)?;
                in_b = self.load_matrix(backend, &format!("{p}linear_attn.in_proj_b.weight"), quant, true)?;
                in_a = self.load_matrix(backend, &format!("{p}linear_attn.in_proj_a.weight"), quant, true)?;
                conv1d = self.load_matrix(backend, &format!("{p}linear_attn.conv1d.weight"), Quant::Bf16, true)?;
                a_log = self.load_vector(backend, &format!("{p}linear_attn.A_log"), true)?;
                dt_bias = self.load_vector(backend, &format!("{p}linear_attn.dt_bias"), true)?;
                la_norm = self.load_vector(backend, &format!("{p}linear_attn.norm.weight"), true)?;
                out_proj = self.load_matrix(backend, &format!("{p}linear_attn.out_proj.weight"), quant, true)?;
                q_proj = NONE;
                k_proj = NONE;
                v_proj = NONE;
                o_proj = NONE;
                q_norm = NONE;
                k_norm = NONE;
                indexer_qk = NONE;
                indexer_q_norm = NONE;
                indexer_k_norm = NONE;
            } else {
                in_qkv = NONE;
                in_z = NONE;
                in_b = NONE;
                in_a = NONE;
                conv1d = NONE;
                a_log = NONE;
                dt_bias = NONE;
                la_norm = NONE;
                out_proj = NONE;
                q_proj = self.load_matrix(backend, &format!("{p}self_attn.q_proj.weight"), quant, true)?;
                k_proj = self.load_matrix(backend, &format!("{p}self_attn.k_proj.weight"), quant, true)?;
                v_proj = self.load_matrix(backend, &format!("{p}self_attn.v_proj.weight"), quant, true)?;
                o_proj = self.load_matrix(backend, &format!("{p}self_attn.o_proj.weight"), quant, true)?;
                q_norm = self.load_vector(backend, &format!("{p}self_attn.q_norm.weight"), true)?;
                k_norm = self.load_vector(backend, &format!("{p}self_attn.k_norm.weight"), true)?;
                indexer_qk =
                    self.load_matrix(backend, &format!("{p}self_attn.indexer.index_qk_proj.weight"), quant, true)?;
                indexer_q_norm =
                    self.load_vector(backend, &format!("{p}self_attn.indexer.q_layernorm.weight"), true)?;
                indexer_k_norm =
                    self.load_vector(backend, &format!("{p}self_attn.indexer.k_layernorm.weight"), true)?;
            }

            let ple = if g.ple_layers.contains(&i) {
                Some(PleWeights {
                    key_proj: self.load_matrix(backend, &format!("{p}ple.key_proj.weight"), quant, true)?,
                    value_proj: self.load_matrix(backend, &format!("{p}ple.value_proj.weight"), quant, true)?,
                    norm_key: self.load_vector(backend, &format!("{p}ple.norm_key.weight"), true)?,
                    norm_query: self.load_vector(backend, &format!("{p}ple.norm_query.weight"), true)?,
                    norm_conv: self.load_vector(backend, &format!("{p}ple.norm_conv.weight"), true)?,
                    conv1d: self.load_matrix(backend, &format!("{p}ple.conv1d.weight"), Quant::Bf16, true)?,
                })
            } else {
                None
            };

            log(&format!("loaded layer {i} ({:?})", kind));
            layers.push(LayerWeights {
                kind,
                attn_norm,
                attn_down,
                attn_up,
                attn_inject,
                mlp_norm,
                mlp_down,
                mlp_up,
                mlp_inject,
                router,
                experts_gate_up,
                experts_down,
                shared_gate,
                shared_up,
                shared_down,
                shared_gate_sig,
                in_qkv,
                in_z,
                in_b,
                in_a,
                conv1d,
                a_log,
                dt_bias,
                la_norm,
                out_proj,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm,
                k_norm,
                indexer_qk,
                indexer_q_norm,
                indexer_k_norm,
                ple,
            });
        }
        Ok(Weights { embed, lm_head, mixer_norm, mixer_down, mixer_up, layers })
    }
}

pub fn load_ple_from_octq_public(path: &Path, cols: usize) -> Result<HostTable> {
    load_ple_from_octq(path, cols)
}

fn load_ple_from_octq(path: &Path, cols: usize) -> Result<HostTable> {
    let meta = OctqMeta::read(path)?;
    let bytes = TableBytes::from_file(path)?;
    let (rows, c, quant) = match &meta.kind {
        OctqKind::Table { rows, cols: c, quant } => (*rows, *c, *quant),
        OctqKind::Weights => bail!("{} is not a table file", path.display()),
    };
    if c != cols {
        bail!("PLE cache {} has {c} columns, expected {cols}", path.display());
    }
    Ok(HostTable {
        quant,
        cols,
        rows,
        parts: vec![HostPart { bytes, base_row: 0, rows, data_off: meta.data_off }],
    })
}

// ---------------------------------------------------------------------------
// octallm quantized weight cache (`.octq`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum OctqKind {
    Weights,
    Table { rows: usize, cols: usize, quant: Quant },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OctqMeta {
    pub magic: String,
    pub version: u32,
    pub kind: OctqKind,
    /// geometry fingerprint, to refuse loading a cache built for another model
    pub fingerprint: String,
    pub data_off: usize,
    pub tensors: std::collections::HashMap<String, OctqTensor>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct OctqTensor {
    pub rows: usize,
    pub cols: usize,
    pub quant: Quant,
    pub off: usize,
    pub len: usize,
}

impl OctqMeta {
    pub fn fingerprint(geom: &TextGeometry) -> String {
        format!(
            "v1:{}:{}:{}:{}:{}:{}",
            geom.vocab_size,
            geom.hidden_size,
            geom.num_layers,
            geom.num_experts,
            geom.ngram_padded_vocab,
            geom.ngram_head_dim
        )
    }
    pub fn read(path: &Path) -> Result<OctqMeta> {
        use std::io::Read;
        let mut f = std::fs::File::open(path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic[..6] != b"OCTQ1\0" {
            bail!("{}: bad magic", path.display());
        }
        let mut lenb = [0u8; 8];
        f.read_exact(&mut lenb)?;
        let len = u64::from_le_bytes(lenb) as usize;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        let meta: OctqMeta = serde_json::from_slice(&buf)?;
        Ok(meta)
    }
}

/// Streaming writer for a quantized weight file.
pub struct OctqWriter {
    f: std::io::BufWriter<std::fs::File>,
    meta: OctqMeta,
    pos: u64,
    pub path: PathBuf,
}

impl OctqWriter {
    pub fn create(path: &Path, kind: OctqKind, fingerprint: String, header_len: usize) -> Result<Self> {
        let f = std::fs::File::create(path)?;
        let mut w = OctqWriter {
            f: std::io::BufWriter::with_capacity(8 << 20, f),
            meta: OctqMeta {
                magic: "OCTQ1".into(),
                version: 1,
                kind,
                fingerprint,
                data_off: 0,
                tensors: Default::default(),
            },
            pos: 0,
            path: path.to_path_buf(),
        };
        // reserve header space: 8 magic + 8 len + header_len
        use std::io::Write;
        let total = 16 + header_len;
        w.f.write_all(&vec![0u8; total])?;
        w.pos = total as u64;
        Ok(w)
    }

    pub fn add_tensor(&mut self, name: &str, rows: usize, cols: usize, quant: Quant, blob: &[u8]) -> Result<()> {
        use std::io::Write;
        let pad = (64 - (self.pos % 64) as usize) % 64;
        if pad > 0 {
            self.f.write_all(&vec![0u8; pad])?;
            self.pos += pad as u64;
        }
        self.f.write_all(blob)?;
        self.meta.tensors.insert(
            name.to_string(),
            OctqTensor { rows, cols, quant, off: self.pos as usize, len: blob.len() },
        );
        self.pos += blob.len() as u64;
        Ok(())
    }

    pub fn finish(mut self, header_len: usize) -> Result<OctqMeta> {
        use std::io::{Seek, Write};
        self.meta.data_off = 16 + header_len;
        let json = serde_json::to_vec(&self.meta)?;
        if json.len() > header_len {
            bail!("octq header overflow: {} > {header_len}", json.len());
        }
        self.f.flush()?;
        let mut f = self.f.into_inner().map_err(|e| anyhow!("flush: {e}"))?;
        f.seek(std::io::SeekFrom::Start(0))?;
        f.write_all(b"OCTQ1\0\0\0")?;
        f.write_all(&(json.len() as u64).to_le_bytes())?;
        f.write_all(&json)?;
        f.write_all(&vec![0u8; header_len - json.len()])?;
        f.flush()?;
        Ok(self.meta)
    }
}

/// Quantizes a full `.safetensors` checkpoint into an `.octq` weights file.
/// Returns the (row, col) -> tensor metadata map.
pub fn quantize_checkpoint(
    set: &SafetensorsSet,
    geom: &TextGeometry,
    out: &Path,
    quant: Quant,
    header_len: usize,
    progress: &dyn Fn(&str, usize),
) -> Result<OctqMeta> {
    let mut w = OctqWriter::create(out, OctqKind::Weights, OctqMeta::fingerprint(geom), header_len)?;
    let mut names: Vec<&String> = set.names().collect();
    names.sort();
    for (i, name) in names.iter().enumerate() {
        if name.starts_with("model.visual.")
            || name.starts_with("mtp.")
            || name.contains("ple_embedding.ngram_embedding")
        {
            // vision/MTP are unused; the n-gram table goes to `ple.octq` instead
            continue;
        }
        let info = set.info(name)?;
        let (rows, cols) = match tensor_shape_2d(name, &info.shape) {
            Ok(v) => v,
            Err(_) => continue,
        };
        // Small control tensors (norm weights, conv kernels, inject projections, the
        // expert gate) are stored as bf16: they are read by kernels as bf16 vectors
        // and are tiny. bf16 is also exactly the checkpoint dtype, so this is lossless.
        let q = if info.shape.len() == 1
            || name.contains("block_inject")
            || name.contains("shared_expert_gate")
            || name.contains("conv1d")
            // embeddings and the LM head are the most quantisation-sensitive tensors
            || name.contains("embed_tokens")
            || name.ends_with("lm_head.weight")
            || rows * cols <= 16384
        {
            Quant::Bf16
        } else {
            quant
        };
        let blob = if q == Quant::Bf16 && info.dtype == octallm_core::safetensors::StDtype::BF16 {
            set.bytes(name)?.to_vec()
        } else {
            let f = set.to_f32(name)?;
            quantize_from_f32(q, &f, rows, cols)
        };
        w.add_tensor(name, rows, cols, q, &blob)?;
        progress(name, blob.len());
        let _ = i;
    }
    w.finish(header_len)
}

/// Builds an `.octq` file holding the quantized n-gram table (streamed shard by
/// shard, so peak host RAM stays around one shard).
///
/// Layout: `[all row data][all scales]`, which is exactly what `HostTable` and
/// the device gather expect.
pub fn quantize_ple_table(
    set: &SafetensorsSet,
    geom: &TextGeometry,
    ple_layer: usize,
    quant: Quant,
    out: &Path,
    header_len: usize,
) -> Result<OctqMeta> {
    let cols = geom.ngram_head_dim;
    let rows_total = geom.ngram_padded_vocab;
    let gs = quant.group();
    let groups = cols.div_ceil(gs);
    let row_data = match quant {
        Quant::Int4 { .. } => cols.div_ceil(2),
        _ => cols,
    };
    let mut w = OctqWriter::create(
        out,
        OctqKind::Table { rows: rows_total, cols, quant },
        OctqMeta::fingerprint(geom),
        header_len,
    )?;
    let data_len = rows_total * row_data;
    let scale_len = rows_total * groups * 2;
    let mut data = Vec::with_capacity(data_len);
    let mut scales = Vec::with_capacity(scale_len);
    let layer_suffix = format!("layers.{ple_layer}.ple.ple_embedding.ngram_embedding");
    let mut rows_seen = 0usize;
    for i in 0..geom.ngram_split_parts {
        let suffix = format!("{layer_suffix}.shard_{i}.weight");
        let name = resolve_key(set, &suffix).ok_or_else(|| anyhow!("missing {suffix}"))?;
        let f = set.to_f32(name)?;
        let rows = f.len() / cols;
        let b = quantize_from_f32(quant, &f, rows, cols);
        let part_data = rows * row_data;
        data.extend_from_slice(&b[..part_data]);
        // `quantize_from_f32` pads the blob to ALIGN bytes; keep only the real scales.
        let part_scales = rows * groups * 2;
        scales.extend_from_slice(&b[part_data..part_data + part_scales]);
        rows_seen += rows;
    }
    if rows_seen != rows_total {
        bail!("PLE shards cover {rows_seen} rows, expected {rows_total}");
    }
    if data.len() != data_len || scales.len() != scale_len {
        bail!("PLE table size mismatch: data {} vs {}, scales {} vs {}", data.len(), data_len, scales.len(), scale_len);
    }
    // Write the concatenated table directly (single contiguous blob).
    //
    // NOTE: `OctqWriter::finish` sets `data_off = 16 + header_len`, so the payload
    // must start exactly there — no alignment padding here (a 48-byte pad used to
    // shift the whole table and every read came back as garbage).
    {
        use std::io::Write;
        let data_off = w.pos;
        debug_assert_eq!(data_off, 16 + header_len as u64, "PLE payload must follow the header");
        w.f.write_all(&data)?;
        w.f.write_all(&scales)?;
        w.meta.tensors.insert(
            "ple_table".into(),
            OctqTensor { rows: rows_total, cols, quant, off: data_off as usize, len: data_len + scale_len },
        );
        w.pos += (data_len + scale_len) as u64;
    }
    w.finish(header_len)
}

pub fn read_octq_weights(
    backend: &mut dyn Backend,
    geom: &TextGeometry,
    meta: &OctqMeta,
    bytes: &TableBytes,
    loader_keys: &OctqKeyMap,
) -> Result<Weights> {
    let get = |suffix: &str| -> Option<(usize, usize, Quant, &[u8])> {
        let key = loader_keys.resolve(suffix, meta)?;
        let t = meta.tensors.get(&key)?;
        Some((t.rows, t.cols, t.quant, &bytes[t.off..t.off + t.len]))
    };
    let mk = |backend: &mut dyn Backend, suffix: &str, required: bool| -> Result<WeightId> {
        match get(suffix) {
            Some((rows, cols, quant, blob)) => {
                let id = backend.weight(rows, cols, quant);
                backend.weight_upload(id, blob);
                Ok(id)
            }
            None => {
                if required {
                    bail!("octq cache missing tensor {suffix}");
                }
                Ok(placeholder())
            }
        }
    };
    let embed = mk(backend, "embed_tokens.weight", true)?;
    let lm_head = mk(backend, "lm_head.weight", false)?;
    let lm_head = if lm_head == NONE { embed } else { lm_head };
    let mixer_norm = mk(backend, "hyper_connection_mixer.hc_norm.weight", true)?;
    let mixer_down = mk(backend, "hyper_connection_mixer.input_mix_weight_down.weight", true)?;
    let mixer_up = mk(backend, "hyper_connection_mixer.input_mix_weight_up.weight", true)?;
    let mut layers = Vec::with_capacity(geom.num_layers);
    for i in 0..geom.num_layers {
        let p = format!("layers.{i}.");
        let kind = geom.layer_kinds[i];
        let attn_norm = mk(backend, &format!("{p}attn_hyper_connection.hc_norm.weight"), true)?;
        let attn_down = mk(backend, &format!("{p}attn_hyper_connection.input_mix_weight_down.weight"), true)?;
        let attn_up = mk(backend, &format!("{p}attn_hyper_connection.input_mix_weight_up.weight"), true)?;
        let attn_inject = mk(backend, &format!("{p}attn_hyper_connection.block_inject_weight.weight"), true)?;
        let mlp_norm = mk(backend, &format!("{p}mlp_hyper_connection.hc_norm.weight"), true)?;
        let mlp_down = mk(backend, &format!("{p}mlp_hyper_connection.input_mix_weight_down.weight"), true)?;
        let mlp_up = mk(backend, &format!("{p}mlp_hyper_connection.input_mix_weight_up.weight"), true)?;
        let mlp_inject = mk(backend, &format!("{p}mlp_hyper_connection.block_inject_weight.weight"), true)?;
        let router = mk(backend, &format!("{p}mlp.gate.weight"), true)?;
        let experts_gate_up = mk(backend, &format!("{p}mlp.experts.gate_up_proj"), true)?;
        let experts_down = mk(backend, &format!("{p}mlp.experts.down_proj"), true)?;
        let shared_gate = mk(backend, &format!("{p}mlp.shared_expert.gate_proj.weight"), true)?;
        let shared_up = mk(backend, &format!("{p}mlp.shared_expert.up_proj.weight"), true)?;
        let shared_down = mk(backend, &format!("{p}mlp.shared_expert.down_proj.weight"), true)?;
        let shared_gate_sig = mk(backend, &format!("{p}mlp.shared_expert_gate.weight"), true)?;
        let (in_qkv, in_z, in_b, in_a, conv1d, a_log, dt_bias, la_norm, out_proj);
        let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, indexer_qk, indexer_q_norm, indexer_k_norm);
        if kind == LayerKind::Linear {
            in_qkv = mk(backend, &format!("{p}linear_attn.in_proj_qkv.weight"), true)?;
            in_z = mk(backend, &format!("{p}linear_attn.in_proj_z.weight"), true)?;
            in_b = mk(backend, &format!("{p}linear_attn.in_proj_b.weight"), true)?;
            in_a = mk(backend, &format!("{p}linear_attn.in_proj_a.weight"), true)?;
            conv1d = mk(backend, &format!("{p}linear_attn.conv1d.weight"), true)?;
            a_log = mk(backend, &format!("{p}linear_attn.A_log"), true)?;
            dt_bias = mk(backend, &format!("{p}linear_attn.dt_bias"), true)?;
            la_norm = mk(backend, &format!("{p}linear_attn.norm.weight"), true)?;
            out_proj = mk(backend, &format!("{p}linear_attn.out_proj.weight"), true)?;
            q_proj = NONE; k_proj = NONE; v_proj = NONE; o_proj = NONE;
            q_norm = NONE; k_norm = NONE; indexer_qk = NONE; indexer_q_norm = NONE; indexer_k_norm = NONE;
        } else {
            in_qkv = NONE; in_z = NONE; in_b = NONE; in_a = NONE; conv1d = NONE;
            a_log = NONE; dt_bias = NONE; la_norm = NONE; out_proj = NONE;
            q_proj = mk(backend, &format!("{p}self_attn.q_proj.weight"), true)?;
            k_proj = mk(backend, &format!("{p}self_attn.k_proj.weight"), true)?;
            v_proj = mk(backend, &format!("{p}self_attn.v_proj.weight"), true)?;
            o_proj = mk(backend, &format!("{p}self_attn.o_proj.weight"), true)?;
            q_norm = mk(backend, &format!("{p}self_attn.q_norm.weight"), true)?;
            k_norm = mk(backend, &format!("{p}self_attn.k_norm.weight"), true)?;
            indexer_qk = mk(backend, &format!("{p}self_attn.indexer.index_qk_proj.weight"), true)?;
            indexer_q_norm = mk(backend, &format!("{p}self_attn.indexer.q_layernorm.weight"), true)?;
            indexer_k_norm = mk(backend, &format!("{p}self_attn.indexer.k_layernorm.weight"), true)?;
        }
        let ple = if geom.ple_layers.contains(&i) {
            Some(PleWeights {
                key_proj: mk(backend, &format!("{p}ple.key_proj.weight"), true)?,
                value_proj: mk(backend, &format!("{p}ple.value_proj.weight"), true)?,
                norm_key: mk(backend, &format!("{p}ple.norm_key.weight"), true)?,
                norm_query: mk(backend, &format!("{p}ple.norm_query.weight"), true)?,
                norm_conv: mk(backend, &format!("{p}ple.norm_conv.weight"), true)?,
                conv1d: mk(backend, &format!("{p}ple.conv1d.weight"), true)?,
            })
        } else {
            None
        };
        layers.push(LayerWeights {
            kind, attn_norm, attn_down, attn_up, attn_inject, mlp_norm, mlp_down, mlp_up, mlp_inject,
            router, experts_gate_up, experts_down, shared_gate, shared_up, shared_down, shared_gate_sig,
            in_qkv, in_z, in_b, in_a, conv1d, a_log, dt_bias, la_norm, out_proj,
            q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, indexer_qk, indexer_q_norm, indexer_k_norm, ple,
        });
    }
    Ok(Weights { embed, lm_head, mixer_norm, mixer_down, mixer_up, layers })
}

/// Maps canonical suffixes to the key names stored in an `.octq` weights file
/// (they keep their original checkpoint prefix).
pub struct OctqKeyMap {
    keys: std::collections::HashSet<String>,
}

impl OctqKeyMap {
    pub fn new(meta: &OctqMeta) -> Self {
        OctqKeyMap { keys: meta.tensors.keys().cloned().collect() }
    }
    fn resolve(&self, suffix: &str, _meta: &OctqMeta) -> Option<String> {
        for c in [
            format!("model.language_model.{suffix}"),
            format!("model.{suffix}"),
            suffix.to_string(),
        ] {
            if self.keys.contains(&c) {
                return Some(c);
            }
        }
        None
    }
}

/// Computes the 16 hashed n-gram ids per token (see `Qwen4MoeTextNGramEmbedding`).
///
/// `pairs[t] = (prev2, prev1)` are the two tokens preceding token `t`, already
/// clamped to EOS at sequence/segment starts by the caller.
pub fn compute_ngram_ids(
    geom: &TextGeometry,
    pairs: &[(u32, u32)],
    tokens: &[u32],
    out: &mut Vec<u32>,
) {
    let nh = geom.ngram_heads;
    let hpn = geom.heads_per_ngram;
    let m = &geom.ngram_layer_multipliers;
    out.clear();
    out.reserve(tokens.len() * nh);
    for (t, &tok) in tokens.iter().enumerate() {
        let (prev2, prev1) = pairs.get(t).copied().unwrap_or((geom.ple_eos_token, geom.ple_eos_token));
        let tok = tok as u64;
        let p1 = prev1 as u64;
        let p2 = prev2 as u64;
        // n-gram order 2: (token, prev1)  -- multiplier 0 applies to the newest token
        let mixed = tok.wrapping_mul(m[0]) ^ p1.wrapping_mul(m[1]);
        let mut head = 0usize;
        for _ in 0..hpn {
            let size = geom.ngram_head_vocab_sizes[head] as u64;
            let off = geom.ngram_head_offsets[head] as u32;
            out.push((mixed % size) as u32 + off);
            head += 1;
        }
        // n-gram order 3: (token, prev1, prev2)
        let mixed3 =
            tok.wrapping_mul(m[0]) ^ p1.wrapping_mul(m[1]) ^ p2.wrapping_mul(m[2]);
        for _ in 0..hpn {
            let size = geom.ngram_head_vocab_sizes[head] as u64;
            let off = geom.ngram_head_offsets[head] as u32;
            out.push((mixed3 % size) as u32 + off);
            head += 1;
        }
    }
}

/// Dequantizes an `f32` matrix from a backend weight (debug / tests).
pub fn dequant_weight_reference(blob: &[u8], quant: Quant, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    dequant_row_range(quant, blob, rows, cols, 0, rows, &mut out);
    out
}

#[allow(dead_code)]
fn unused(_: WeightId) {}
