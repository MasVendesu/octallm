//! CUDA backend: the production path.
//!
//! Everything the model graph needs is implemented as a small set of PTX kernels
//! (`kernels/all.cu`). The backend owns:
//!   * immutable quantized weights (int4 / int8 / bf16 / fp32),
//!   * activation buffers allocated once for `max_batch_tokens`,
//!   * per-sequence state: paged KV cache, GatedDeltaNet recurrent state, conv
//!     state, indexer compressed keys + tails, block tables,
//!   * scratch space for the indexer / MoE routing.
//!
//! Decode is bandwidth-bound (each step streams the active weights exactly once),
//! which is why int4 weights are the default and why the MoE path is *grouped* by
//! expert (each expert matrix is read once per step regardless of batch size).

pub mod driver;
pub mod kernels;
pub(crate) mod nvrtc;

use crate::backend::*;
use anyhow::{anyhow, bail, Result};
use driver::{Arg, Device, Module, Stream};
use octallm_core::quant::Quant;

#[derive(Clone, Copy, PartialEq, Eq)]
enum TDType {
    BF16,
    F32,
    U32,
}

struct CTensor {
    ptr: driver::CUdeviceptr,
    #[allow(dead_code)]
    bytes: usize,
    dt: TDType,
    #[allow(dead_code)]
    len: usize,
}

struct CWeight {
    ptr: driver::CUdeviceptr,
    #[allow(dead_code)]
    bytes: usize,
    rows: usize,
    cols: usize,
    quant: Quant,
    row_data: usize,
    groups: usize,
}

struct CSeqState {
    blocks: Vec<u32>,
}

struct CCache {
    layout: CacheLayout,
    kv_k: driver::CUdeviceptr,
    kv_v: driver::CUdeviceptr,
    /// pinned host handles when the KV pool lives in RAM (null otherwise)
    kv_k_host: *mut std::ffi::c_void,
    kv_v_host: *mut std::ffi::c_void,
    /// per-(slot, kv head) int8 scales for K/V (only used when `kv_i8`)
    kv_sk: driver::CUdeviceptr,
    kv_sv: driver::CUdeviceptr,
    delta: driver::CUdeviceptr,
    conv: driver::CUdeviceptr,
    idx_comp: driver::CUdeviceptr,
    /// per-(slot, group) int8 scale for the indexer keys (only when `kv_i8`)
    idx_comp_scale: driver::CUdeviceptr,
    idx_tail_k: driver::CUdeviceptr,
    idx_tail_cos: driver::CUdeviceptr,
    idx_tail_sin: driver::CUdeviceptr,
    idx_tail_len: driver::CUdeviceptr,
    idx_comp_groups: driver::CUdeviceptr,
    block_table: driver::CUdeviceptr,
    meta_seq: driver::CUdeviceptr,
    meta_pos: driver::CUdeviceptr,
    meta_slot: driver::CUdeviceptr,
    meta_kvlen: driver::CUdeviceptr,
    meta_complete: driver::CUdeviceptr,
    seq_offsets: driver::CUdeviceptr,
    counts: driver::CUdeviceptr,
    seqs: Vec<CSeqState>,
    free_blocks: Vec<u32>,
}

struct Scratch {
    // activation-registered scratch buffers (ActIds keep them alive & typed)
    cos: ActId,
    sin: ActId,
    inv_freq: ActId,
    scores: ActId,
    cand_vals: ActId,
    cand_idx: ActId,
    cand_vals2: ActId,
    cand_idx2: ActId,
    moe_offsets: ActId,
    moe_cursor: ActId,
    moe_sorted_tok: ActId,
    moe_sorted_w: ActId,
    moe_sorted_pos: ActId,
    moe_sorted_expert: ActId,
    moe_active: ActId,
    moe_active_count: ActId,
    moe_act: ActId,
    moe_out_part: ActId,
    shared_gate: ActId,
    split_out: ActId,
    score_stride: usize,
    /// number of queries scored per tile (scores buffer = q_tile * score_stride)
    q_tile: usize,
    /// level-0 top-k output capacity per query (n_chunks0 * group_budget)
    cand_cap: usize,
    /// hyper-connection mixer intermediates (down proj f32, activated bf16, up proj)
    hc_low_f32: ActId,
    hc_low_bf16: ActId,
    hc_wv: ActId,
}

/// Cheap availability probe (used by tests to skip gracefully).
fn opts_verbose_zero_skip() -> bool { true }

pub fn probe() -> Result<()> {
    let n = driver::device_count()?;
    if n == 0 {
        bail!("no CUDA devices");
    }
    Ok(())
}

pub struct CudaBackend {
    dims: ModelDims,
    dev: Device,
    module: Module,
    stream: Stream,
    tensors: Vec<Option<CTensor>>,
    weights: Vec<Option<CWeight>>,
    caches: Vec<Option<CCache>>,
    scratch: Option<Scratch>,
    tc: usize,   // bf16 size
    mem_tensors: u64,
    mem_weights: u64,
    mem_cache: u64,
    /// tensor-core prefill GEMM enabled (OCTALLM_DISABLE_TC=1 turns it off)
    tc_enabled: bool,
    /// minimum token count to switch from the bandwidth-optimal GEMV to the TC GEMM
    tc_min_tokens: usize,
    last_kvlen_max: usize,
    last_n: usize,
    /// complete compressed groups per token (host copy, used to size the top-k)
    last_complete: Vec<u32>,
}

impl CudaBackend {
    pub fn new(index: usize) -> Result<Self> {
        Self::new_with(index, true, 64)
    }

    pub fn new_with(index: usize, tc_enabled: bool, tc_min_tokens: usize) -> Result<Self> {
        let dev = Device::open(index)?;
        tracing::info!(
            "cuda:{} {} sm_{}{} {:.1} GiB free",
            index,
            dev.name,
            dev.cc_major,
            dev.cc_minor,
            dev.free_mem()? as f64 / (1u64 << 30) as f64
        );
        let mut image: Vec<u8> = kernels::embedded_ptx(dev.cc_major, dev.cc_minor).to_vec();
        let module = match Module::load(&dev, &image) {
            Ok(m) => m,
            Err(e) => {
                tracing::warn!("embedded PTX failed to load ({e}); trying NVRTC");
                let ptx = kernels::compile_with_nvrtc(dev.cc_major, dev.cc_minor)
                    .map_err(|e2| anyhow!("no usable PTX ({e}) and NVRTC failed ({e2})"))?;
                image = ptx.into_bytes();
                Module::load(&dev, &image)?
            }
        };
        // large dynamic shared-memory requests
        let _ = module.set_smem("k_deltanet", 96 << 10);
        let stream = Stream::new(&dev)?;
        Ok(CudaBackend {
            dims: ModelDims {
                nmax: 8192,
                max_seq_len: 32768,
                vocab_size: 0,
                hidden_size: 0,
                num_layers: 0,
                num_q_heads: 0,
                num_kv_heads: 0,
                head_dim: 0,
                rotary_dim: 0,
                inv_freq: vec![],
                rms_eps: 1e-6,
                hc_count: 1,
                hc_hidden: 0,
                hc_lowrank: 0,
                num_experts: 0,
                top_k: 0,
                moe_intermediate: 0,
                shared_intermediate: 0,
                norm_topk_prob: true,
                la_num_k_heads: 0,
                la_num_v_heads: 0,
                la_key_head_dim: 0,
                la_value_head_dim: 0,
                la_conv_dim: 0,
                conv_kernel_dim: 4,
                la_gate_sigmoid: true,
                ple_short_conv_state_len: 0,
                ngram_context_len: 0,
                ple_embed_dim: 0,
                ngram_heads: 0,
                ngram_head_dim: 0,
                indexer_n_heads: 0,
                indexer_kv_heads: 1,
                indexer_head_dim: 0,
                indexer_compress_ratio: 4,
                indexer_budget: 0,
                indexer_groups_max: 8194,
            },
            dev,
            module,
            stream,
            tensors: Vec::new(),
            weights: Vec::new(),
            caches: Vec::new(),
            scratch: None,
            tc: 2,
            mem_tensors: 0,
            mem_weights: 0,
            mem_cache: 0,
            tc_enabled: tc_enabled && std::env::var("OCTALLM_DISABLE_TC").is_err(),
            tc_min_tokens: std::env::var("OCTALLM_TC_MIN_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(tc_min_tokens),
            last_kvlen_max: 0,
            last_n: 0,
            last_complete: Vec::new(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// Largest number of complete compressed groups among queries `[q0, q0+tile)`.
    fn backend_complete_groups(&self, _h: CacheHandle, q0: usize, tile: usize) -> usize {
        let end = (q0 + tile).min(self.last_complete.len());
        self.last_complete[q0.min(self.last_complete.len())..end]
            .iter()
            .copied()
            .max()
            .unwrap_or(0) as usize
    }

    /// Prefill matmul: tensor cores for many tokens, bandwidth-optimal GEMV for a
    /// handful (decode).
    fn matmul_t(&mut self, w: WeightId, x: ActId, out: ActId, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let use_tc = self.tc_enabled && n >= self.tc_min_tokens;
        if use_tc {
            let (wp, rows, cols, qt, gs, row_data, groups) = {
                let ww = self.w(w);
                (ww.ptr, ww.rows, ww.cols, Self::qtype(ww.quant), ww.quant.group(), ww.row_data, ww.groups)
            };
            let name = match qt {
                4 => Some("k_gemm_tc_q4"),
                8 => Some("k_gemm_tc_q8"),
                0 => Some("k_gemm_tc_bf16"),
                _ => None,
            };
            if let Some(name) = name {
                let grid = (
                    ((rows + 63) / 64) as u32,
                    ((n + 127) / 128) as u32,
                    1,
                );
                return self.launch(
                    name,
                    grid,
                    (256, 1, 1),
                    0,
                    &[
                        Arg::Ptr(wp),
                        Arg::Ptr(self.ptr(x)),
                        Arg::Ptr(self.ptr(out)),
                        Arg::I32(rows as i32),
                        Arg::I32(cols as i32),
                        Arg::I32(n as i32),
                        Arg::I32(gs as i32),
                        Arg::I32(row_data as i32),
                        Arg::I32(groups as i32),
                    ],
                );
            }
        }
        self.gemv_t(w, x, out, n, false)
    }

    fn ensure_scratch(&mut self, n: usize) {
        if self.scratch.is_none() {
            let dims = self.dims.clone();
            self.configure(&dims);
        }
        assert!(n <= self.dims.nmax.max(1), "batch {n} exceeds nmax {}", self.dims.nmax);
    }

    fn alloc_raw(&mut self, bytes: usize, dt: TDType, len: usize) -> ActId {
        let ptr = self.dev.alloc(bytes).expect("cuda out of memory");
        self.mem_tensors += bytes as u64;
        self.tensors.push(Some(CTensor { ptr, bytes, dt, len }));
        (self.tensors.len() - 1) as ActId
    }

    fn t(&self, id: ActId) -> &CTensor {
        self.tensors[id as usize].as_ref().expect("tensor freed")
    }
    fn ptr(&self, id: ActId) -> driver::CUdeviceptr {
        self.t(id).ptr
    }
    fn w(&self, id: WeightId) -> &CWeight {
        self.weights[id as usize].as_ref().expect("weight freed")
    }
    fn cache(&self, h: CacheHandle) -> &CCache {
        self.caches[h as usize].as_ref().expect("cache freed")
    }
    fn cache_mut(&mut self, h: CacheHandle) -> &mut CCache {
        self.caches[h as usize].as_mut().expect("cache freed")
    }
    fn sc(&self) -> &Scratch {
        self.scratch.as_ref().expect("backend not configured")
    }

    fn launch(&self, name: &str, grid: (u32, u32, u32), block: (u32, u32, u32), smem: usize, args: &[Arg]) -> Result<()> {
        self.stream.launch(&self.module, name, grid, block, smem, args)
    }

    fn qtype(q: Quant) -> i32 {
        match q {
            Quant::Bf16 => 0,
            Quant::F32 => 1,
            Quant::Int8 { .. } => 8,
            Quant::Int4 { .. } => 4,
        }
    }

    fn upload_meta(&mut self, h: CacheHandle, meta: &TokenMeta) -> Result<(usize, Vec<u32>)> {
        let n = meta.len();
        // complete_groups[p] = (pos+1)/gs
        let gs = self.dims.indexer_compress_ratio;
        let complete: Vec<u32> = meta.pos_of_token.iter().map(|&p| (p + 1) / gs as u32).collect();
        // per-seq offsets + counts (tokens are sequence-major)
        let nslots = self.cache(h).seqs.len();
        let mut offsets = vec![0u32; nslots.max(1)];
        let mut counts = vec![0u32; nslots.max(1)];
        let mut acc = 0u32;
        let mut cur = usize::MAX;
        for &s in &meta.seq_of_token {
            let s = s as usize;
            if s as usize >= offsets.len() {
                continue;
            }
            if s != cur {
                offsets[s] = acc;
                counts[s] = 0;
                cur = s;
            }
            counts[s] += 1;
            acc += 1;
        }
        self.last_complete = complete.clone();
        let (meta_seq, meta_pos, meta_slot, meta_kvlen, meta_complete, seq_offsets, counts_ptr) = {
            let c = self.cache(h);
            (c.meta_seq, c.meta_pos, c.meta_slot, c.meta_kvlen, c.meta_complete, c.seq_offsets, c.counts)
        };
        self.dev.upload(meta_seq, bytemuck::cast_slice(&meta.seq_of_token))?;
        self.dev.upload(meta_pos, bytemuck::cast_slice(&meta.pos_of_token))?;
        self.dev.upload(meta_slot, bytemuck::cast_slice(&meta.slot_of_token))?;
        self.dev.upload(meta_kvlen, bytemuck::cast_slice(&meta.kv_len_of_token))?;
        self.dev.upload(meta_complete, bytemuck::cast_slice(&complete))?;
        self.dev.upload(seq_offsets, bytemuck::cast_slice(&offsets))?;
        self.dev.upload(counts_ptr, bytemuck::cast_slice(&counts))?;
        // rope angles for this batch
        let half = self.dims.rotary_dim / 2;
        let sc = self.scratch.as_ref().unwrap();
        let cptr = meta_pos;
        let inv = self.ptr(sc.inv_freq);
        let coss = self.ptr(sc.cos);
        let sinn = self.ptr(sc.sin);
        if n > 0 && half > 0 {
            self.launch(
                "k_rope_freqs",
                (n as u32, 1, 1),
                (64, 1, 1),
                0,
                &[
                    Arg::Ptr(cptr),
                    Arg::Ptr(inv),
                    Arg::I32(n as i32),
                    Arg::I32(half as i32),
                    Arg::Ptr(coss),
                    Arg::Ptr(sinn),
                ],
            )?;
        }
        Ok((n, counts))
    }

    fn gemv_t(&mut self, w: WeightId, x: ActId, out: ActId, n: usize, f32out: bool) -> Result<()> {
        let (wp, rows, cols, qt, gs, row_data, groups) = {
            let ww = self.w(w);
            (ww.ptr, ww.rows, ww.cols, Self::qtype(ww.quant), ww.quant.group(), ww.row_data, ww.groups)
        };
        if n == 0 {
            return Ok(());
        }
        let vec_ok = gs % 32 == 0;
        let name = match (qt, f32out) {
            (4, false) if vec_ok => match n {
                0..=1 => "k_gemv_q4_t1",
                2..=8 => "k_gemv_q4_t8",
                9..=16 => "k_gemv_q4_t16",
                _ => "k_gemv_q4_t32",
            },
            (4, true) if vec_ok => match n {
                0..=1 => "k_gemv_q4_t1_f32out",
                2..=8 => "k_gemv_q4_t8_f32out",
                9..=16 => "k_gemv_q4_t16_f32out",
                _ => "k_gemv_q4_t32_f32out",
            }
            (4, false) => "k_gemv_q4",
            (8, false) => "k_gemv_q8",
            (0, false) => "k_gemv_bf16w",
            (1, false) => "k_gemv_f32w",
            (4, true) => "k_gemv_q4_f32out",
            (8, true) => "k_gemv_q8_f32out",
            (0, true) => "k_gemv_bf16w_f32out",
            _ => "k_gemv_f32w_f32out",
        };
        // the specialised q4 kernels tile 1 or 8 tokens per block
        let seq_tile = if name.ends_with("_t32") || name.ends_with("_t32_f32out") {
            32
        } else if name.ends_with("_t16") || name.ends_with("_t16_f32out") {
            16
        } else if name.ends_with("_t1") || name.ends_with("_t1_f32out") {
            1
        } else {
            8
        };
        let grid = (((rows + 7) / 8) as u32, ((n + seq_tile - 1) / seq_tile) as u32, 1);
        self.launch(
            name,
            grid,
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(wp),
                Arg::Ptr(self.ptr(x)),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(rows as i32),
                Arg::I32(cols as i32),
                Arg::I32(n as i32),
                Arg::I32(gs as i32),
                Arg::I32(row_data as i32),
                Arg::I32(groups as i32),
            ],
        )
    }

}

// The kv_len maximum is tracked per forward call to keep the hot path cheap.
impl CudaBackend {}

impl Backend for CudaBackend {
    fn name(&self) -> &'static str {
        "cuda"
    }
    fn dtype(&self) -> DType {
        DType::BF16
    }

    fn configure(&mut self, dims: &ModelDims) {
        self.dims = dims.clone();
        let nmax = dims.nmax.max(1);
        let half = dims.rotary_dim / 2;
        let gbudget = dims.indexer_group_budget().max(1);
        // Groups the indexer has to score for the longest supported context.
        let score_stride = dims.indexer_groups_max.max(1);
        // Query tiling keeps the score buffer bounded (~256 MiB) for very long
        // contexts while still batching many queries per launch for short ones.
        const SCORE_BUDGET_BYTES: usize = 256 << 20;
        let q_tile = (SCORE_BUDGET_BYTES / (score_stride * 4).max(1)).clamp(1, nmax);
        let n_chunks0 = score_stride.div_ceil(4096).max(1);
        let cand_cap = n_chunks0 * gbudget;
        let cand_cap = cand_cap.max(gbudget);
        let ne = dims.num_experts.max(1);
        let topk = dims.top_k.max(1);
        let assignments = nmax * topk;
        let cos = self.alloc_f32(nmax * half + 8);
        let sin = self.alloc_f32(nmax * half + 8);
        let inv_freq = self.alloc_f32(half.max(1));
        self.upload_f32(inv_freq, &dims.inv_freq);
        let scores = self.alloc_f32(q_tile * score_stride);
        let cand_vals = self.alloc_f32(cand_cap);
        let cand_idx = self.alloc_u32(cand_cap);
        let cand_vals2 = self.alloc_f32(cand_cap);
        let cand_idx2 = self.alloc_u32(cand_cap);
        let moe_offsets = self.alloc_u32(ne + 1);
        let moe_cursor = self.alloc_u32(ne);
        let moe_sorted_tok = self.alloc_u32(assignments);
        let moe_sorted_w = self.alloc_f32(assignments);
        let moe_sorted_pos = self.alloc_u32(assignments);
        let moe_sorted_expert = self.alloc_raw(self.dims.nmax * self.dims.top_k * 4, TDType::U32, self.dims.nmax * self.dims.top_k);
        let moe_active = self.alloc_u32(self.dims.num_experts);
        let moe_active_count = self.alloc_u32(1);
        let moe_act = self.alloc(Shape::new(assignments, dims.moe_intermediate.max(1)));
        let moe_out_part = self.alloc(Shape::new(assignments, dims.hidden_size.max(1)));
        let shared_gate = self.alloc_f32(nmax);
        let split_out = self.alloc(Shape::new(nmax, 2 * dims.moe_intermediate.max(1)));
        let hc_low_f32 = self.alloc_raw(self.dims.nmax * self.dims.hc_lowrank.max(1) * 4, TDType::F32, self.dims.nmax * self.dims.hc_lowrank.max(1));
        let hc_low_bf16 = self.alloc_raw(self.dims.nmax * self.dims.hc_lowrank.max(1) * 2, TDType::BF16, self.dims.nmax * self.dims.hc_lowrank.max(1));
        let hc_wv = self.alloc_raw(self.dims.nmax * self.dims.hc_count * self.dims.hidden_size * 2, TDType::BF16, self.dims.nmax * self.dims.hc_count * self.dims.hidden_size);
        self.scratch = Some(Scratch {
            cos,
            sin,
            inv_freq,
            scores,
            cand_vals,
            cand_idx,
            cand_vals2,
            cand_idx2,
            moe_offsets,
            moe_cursor,
            moe_sorted_tok,
            moe_sorted_w,
            moe_sorted_pos,
            moe_sorted_expert,
            moe_active,
            moe_active_count,
            moe_act,
            moe_out_part,
            shared_gate,
            split_out,
            score_stride,
            q_tile,
            cand_cap,
            hc_low_f32,
            hc_low_bf16,
            hc_wv,
        });
    }

    fn dims(&self) -> &ModelDims {
        &self.dims
    }

    fn alloc(&mut self, shape: Shape) -> ActId {
        let bytes = shape.len() * self.tc;
        self.alloc_raw(bytes, TDType::BF16, shape.len())
    }
    fn alloc_u32(&mut self, len: usize) -> ActId {
        self.alloc_raw(len * 4, TDType::U32, len)
    }
    fn alloc_f32(&mut self, len: usize) -> ActId {
        self.alloc_raw(len * 4, TDType::F32, len)
    }
    fn upload_f32(&mut self, id: ActId, data: &[f32]) {
        let ptr = self.ptr(id);
        if self.t(id).dt == TDType::BF16 {
            let bf: Vec<u16> = data.iter().map(|v| half::bf16::from_f32(*v).to_bits()).collect();
            self.dev.upload(ptr, bytemuck::cast_slice(&bf)).expect("upload");
        } else {
            self.dev.upload(ptr, bytemuck::cast_slice(data)).expect("upload");
        }
    }
    fn upload_bf16(&mut self, id: ActId, data: &[u16]) {
        let ptr = self.ptr(id);
        self.dev.upload(ptr, bytemuck::cast_slice(data)).expect("upload");
    }
    fn upload_u32(&mut self, id: ActId, data: &[u32]) {
        let ptr = self.ptr(id);
        self.dev.upload(ptr, bytemuck::cast_slice(data)).expect("upload");
    }
    fn download_f32(&self, id: ActId, len: usize) -> Vec<f32> {
        self.stream.sync().expect("sync");
        let t = self.t(id);
        match t.dt {
            TDType::F32 => {
                let mut out = vec![0f32; len];
                self.dev.download(t.ptr, bytemuck::cast_slice_mut(&mut out)).expect("download");
                out
            }
            _ => {
                let mut raw = vec![0u16; len];
                self.dev.download(t.ptr, bytemuck::cast_slice_mut(&mut raw)).expect("download");
                raw.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect()
            }
        }
    }
    fn download_u32(&self, id: ActId, len: usize) -> Vec<u32> {
        self.stream.sync().expect("sync");
        let mut out = vec![0u32; len];
        self.dev.download(self.ptr(id), bytemuck::cast_slice_mut(&mut out)).expect("download");
        out
    }

    fn weight(&mut self, rows: usize, cols: usize, quant: Quant) -> WeightId {
        let bytes = quant.blob_len(rows, cols);
        let ptr = self.dev.alloc(bytes).expect("cuda OOM");
        self.mem_weights += bytes as u64;
        let row_data = match quant {
            Quant::Int4 { .. } => cols.div_ceil(2),
            Quant::Int8 { .. } => cols,
            Quant::Bf16 => cols * 2,
            Quant::F32 => cols * 4,
        };
        let groups = cols.div_ceil(quant.group().max(1));
        self.weights.push(Some(CWeight {
            ptr,
            bytes,
            rows,
            cols,
            quant,
            row_data,
            groups,
        }));
        (self.weights.len() - 1) as WeightId
    }
    fn weight_upload(&mut self, id: WeightId, blob: &[u8]) {
        let w = self.weights[id as usize].as_ref().unwrap();
        let ptr = w.ptr;
        let cap = w.quant.blob_len(w.rows, w.cols);
        let n = blob.len().min(cap);
        self.dev.upload(ptr, &blob[..n]).expect("weight upload");
    }
    fn weight_upload_range(&mut self, id: WeightId, byte_off: usize, data: &[u8]) {
        let ptr = self.weights[id as usize].as_ref().unwrap().ptr;
        self.dev.upload_at(ptr, byte_off, data).expect("weight upload range");
    }

    fn create_cache(&mut self, layout: &CacheLayout) -> CacheHandle {
        let l = layout.clone();
        let n_slots = l.num_slots;
        let n_idx = l.num_indexed();
        let n_lin = l.layers.iter().filter(|x| **x == CacheLayerLayout::Linear).count();
        let kv_row = l.kv_row_len();
        let tokens_total = l.num_blocks * l.block_size;
        let kv_i8 = l.kv_i8;
        let kv_elems = n_idx * tokens_total * kv_row;
        let elem = if l.kv_i4 { 1 } else if kv_i8 { 1 } else { 2 };
        let kv_row_bits = if l.kv_i4 { l.kv_row_len().div_ceil(2) } else { l.kv_row_len() };
        let kv_bytes = n_idx * tokens_total * kv_row_bits * elem;
        let (kv_k, kv_v, kv_k_host, kv_v_host) = if l.kv_in_ram {
            // "the shortfall comes from RAM": page-locked host memory mapped into
            // the device address space, kernels read/write it over PCIe.
            let (k, kh) = self.dev.alloc_host(kv_bytes).expect("host KV allocation failed (lower --num-blocks or RAM)");
            let (v, vh) = self.dev.alloc_host(kv_bytes).expect("host KV allocation failed");
            tracing::info!(
                "kv pool in host RAM: {:.1} GiB x2 (pinned, device-mapped)",
                kv_bytes as f64 / (1u64 << 30) as f64
            );
            (k, v, kh, vh)
        } else {
            let k = self.dev.alloc(kv_bytes).expect("kv OOM");
            let v = self.dev.alloc(kv_bytes).expect("kv OOM");
            self.dev.memset_zero(k, kv_bytes).expect("zero");
            self.dev.memset_zero(v, kv_bytes).expect("zero");
            (k, v, std::ptr::null_mut(), std::ptr::null_mut())
        };
        let kv_scale_bytes = n_idx * tokens_total * l.num_kv_heads * 4;
        let kv_sk = self.dev.alloc(kv_scale_bytes.max(4)).expect("kv scale OOM");
        let kv_sv = self.dev.alloc(kv_scale_bytes.max(4)).expect("kv scale OOM");
        let _ = self.dev.memset_zero(kv_sk, kv_scale_bytes.max(4));
        let _ = self.dev.memset_zero(kv_sv, kv_scale_bytes.max(4));
        let delta_elems = n_slots * n_lin * l.la_num_v_heads * l.la_key_head_dim * l.la_value_head_dim;
        let delta_bytes = delta_elems * 4;
        let delta = self.dev.alloc(delta_bytes).expect("delta OOM");
        self.dev.memset_zero(delta, delta_bytes).expect("zero");
        let conv_per = l.la_conv_dim * (l.conv_kernel_dim - 1) + l.hc_hidden * l.ple_short_conv_state_len;
        let conv_elems = n_slots * n_lin * conv_per;
        let conv_bytes = conv_elems * 2;
        let conv = self.dev.alloc(conv_bytes).expect("conv OOM");
        self.dev.memset_zero(conv, conv_bytes).expect("zero");
        let idx_hd = l.idx_hd();
        let comp_elems = n_slots * n_idx * l.indexer_groups_max * idx_hd;
        let idx_bytes = match l.idx_bits {
            4 => comp_elems.div_ceil(2),
            8 => comp_elems,
            _ => comp_elems * 2,
        };
        let comp_bytes = idx_bytes;
        let idx_comp = self.dev.alloc(comp_bytes).expect("idx OOM");
        self.dev.memset_zero(idx_comp, comp_bytes).expect("zero");
        let comp_scale_bytes = n_slots * n_idx * l.indexer_groups_max * 4;
        let idx_comp_scale = self.dev.alloc(comp_scale_bytes.max(4)).expect("idx scale OOM");
        let _ = self.dev.memset_zero(idx_comp_scale, comp_scale_bytes.max(4));
        let tail_elems = n_slots * n_idx * l.indexer_compress_ratio * idx_hd;
        let tail_bytes = tail_elems * 2;
        let idx_tail_k = self.dev.alloc(tail_bytes).expect("tail OOM");
        let half = l.rotary_dim / 2;
        let tailcs_elems = n_slots * n_idx * l.indexer_compress_ratio * half;
        let tailcs_bytes = tailcs_elems * 4;
        let idx_tail_cos = self.dev.alloc(tailcs_bytes).expect("tail cos OOM");
        let idx_tail_sin = self.dev.alloc(tailcs_bytes).expect("tail sin OOM");
        let idx_tail_len = self.dev.alloc(n_slots * n_idx * 4).expect("tail len OOM");
        self.dev.memset_zero(idx_tail_len, n_slots * n_idx * 4).expect("zero");
        let idx_comp_groups = self.dev.alloc(n_slots * n_idx * 4).expect("groups OOM");
        self.dev.memset_zero(idx_comp_groups, n_slots * n_idx * 4).expect("zero");
        let max_blocks = l.max_seq_len.div_ceil(l.block_size).max(1);
        let bt_bytes = n_slots * max_blocks * 4;
        let block_table = self.dev.alloc(bt_bytes).expect("bt OOM");
        self.dev.memset_zero(block_table, bt_bytes).expect("zero");
        let nmax = self.dims.nmax.max(1);
        let meta_bytes = nmax * 4;
        let alloc = || self.dev.alloc(meta_bytes).expect("meta OOM");
        let meta_seq = alloc();
        let meta_pos = alloc();
        let meta_slot = alloc();
        let meta_kvlen = alloc();
        let meta_complete = alloc();
        let seq_offsets = self.dev.alloc(n_slots * 4).expect("offsets OOM");
        let counts = self.dev.alloc(n_slots * 4).expect("counts OOM");
        let free_blocks: Vec<u32> = (0..l.num_blocks as u32).rev().collect();

        self.mem_cache += (kv_bytes * 2
            + kv_scale_bytes * 2
            + delta_bytes
            + conv_bytes
            + comp_bytes
            + comp_scale_bytes
            + tail_bytes
            + tailcs_bytes * 2
            + (n_slots * n_idx * 4)
            + (n_slots * n_idx * 4)
            + bt_bytes
            + meta_bytes * 5
            + nmax * 0
            + n_slots * 8) as u64;
        self.caches.push(Some(CCache {
            layout: l,
            kv_k,
            kv_v,
            kv_k_host,
            kv_v_host,
            kv_sk,
            kv_sv,
            delta,
            conv,
            idx_comp,
            idx_comp_scale,
            idx_tail_k,
            idx_tail_cos,
            idx_tail_sin,
            idx_tail_len,
            idx_comp_groups,
            block_table,
            meta_seq,
            meta_pos,
            meta_slot,
            meta_kvlen,
            meta_complete,
            seq_offsets,
            counts,
            seqs: (0..n_slots).map(|_| CSeqState { blocks: Vec::new() }).collect(),
            free_blocks,
        }));
        (self.caches.len() - 1) as CacheHandle
    }

    fn cache_reset(&mut self, h: CacheHandle) {
        let n_blocks;
        let layout;
        {
            let c = self.cache(h);
            n_blocks = c.layout.num_blocks as u32;
            layout = c.layout.clone();
        }
        {
            let c = self.cache_mut(h);
            for s in c.seqs.iter_mut() {
                s.blocks.clear();
            }
            c.free_blocks = (0..n_blocks).rev().collect();
        }
        let n_idx = layout.num_indexed();
        let n_lin = layout.layers.iter().filter(|x| **x == CacheLayerLayout::Linear).count();
        let n_slots = layout.num_slots;
        let idx_hd = layout.idx_hd();
        let half = layout.rotary_dim / 2;
        let delta_bytes = n_slots * n_lin * layout.la_num_v_heads * layout.la_key_head_dim
            * layout.la_value_head_dim * 4;
        let conv_per = layout.la_conv_dim * (layout.conv_kernel_dim - 1)
            + layout.hc_hidden * layout.ple_short_conv_state_len;
        let conv_bytes = n_slots * n_lin * conv_per * 2;
        let idx_bytes = match layout.idx_bits {
            4 => (n_slots * n_idx * layout.indexer_groups_max * idx_hd).div_ceil(2),
            8 => n_slots * n_idx * layout.indexer_groups_max * idx_hd,
            _ => n_slots * n_idx * layout.indexer_groups_max * idx_hd * 2,
        };
        let comp_bytes = idx_bytes;
        let comp_scale_bytes = n_slots * n_idx * layout.indexer_groups_max * 4;
        let tail_bytes = n_slots * n_idx * layout.indexer_compress_ratio * idx_hd * 2;
        let tailcs = n_slots * n_idx * layout.indexer_compress_ratio * half * 4;
        let max_blocks = layout.max_seq_len.div_ceil(layout.block_size).max(1);
        let (delta, conv, idx_comp, idx_scale, idx_tail_k, idx_tail_cos, idx_tail_sin, idx_tail_len, idx_groups, bt) = {
            let c = self.cache(h);
            (c.delta, c.conv, c.idx_comp, c.idx_comp_scale, c.idx_tail_k, c.idx_tail_cos,
             c.idx_tail_sin, c.idx_tail_len, c.idx_comp_groups, c.block_table)
        };
        let _ = self.dev.memset_zero(delta, delta_bytes);
        let _ = self.dev.memset_zero(conv, conv_bytes);
        let _ = self.dev.memset_zero(idx_comp, comp_bytes);
        let _ = self.dev.memset_zero(idx_scale, comp_scale_bytes);
        let _ = self.dev.memset_zero(idx_tail_k, tail_bytes);
        let _ = self.dev.memset_zero(idx_tail_cos, tailcs);
        let _ = self.dev.memset_zero(idx_tail_sin, tailcs);
        let _ = self.dev.memset_zero(idx_tail_len, n_slots * n_idx * 4);
        let _ = self.dev.memset_zero(idx_groups, n_slots * n_idx * 4);
        let _ = self.dev.memset_zero(bt, n_slots * max_blocks * 4);
        if layout.kv_in_ram && opts_verbose_zero_skip() {
            tracing::debug!("kv in RAM: skipping KV zeroing on reset (pages are written before read)");
        }
    }

    fn cache_reserve(&mut self, h: CacheHandle, slot: usize, n_tokens: usize) {
        let block_size = self.cache(h).layout.block_size;
        let need = n_tokens.div_ceil(block_size);
        let mut new_blocks = Vec::new();
        {
            let c = self.cache(h);
            if c.seqs[slot].blocks.len() >= need {
                return;
            }
        }
        {
            let c = self.cache_mut(h);
            let have = c.seqs[slot].blocks.len();
            for _ in have..need {
                match c.free_blocks.pop() {
                    Some(b) => {
                        c.seqs[slot].blocks.push(b);
                        new_blocks.push(b);
                    }
                    None => break,
                }
            }
        }
        // update only the *new* block-table entries (this is called once per page,
        // so uploading the whole row would waste a lot of PCIe for long contexts)
        let max_blocks = self.cache(h).layout.max_seq_len.div_ceil(block_size).max(1);
        let bt = self.cache(h).block_table;
        let first_new = {
            let c = self.cache(h);
            c.seqs[slot].blocks.len() - new_blocks.len()
        };
        for (k, b) in new_blocks.iter().enumerate() {
            let idx = first_new + k;
            if idx >= max_blocks {
                break;
            }
            let off = (slot * max_blocks + idx) * 4;
            let _ = self.dev.upload_at(bt, off, bytemuck::cast_slice(std::slice::from_ref(b)));
        }
    }

    fn cache_release(&mut self, h: CacheHandle, slot: usize) {
        let layout = self.cache(h).layout.clone();
        let n_idx = layout.num_indexed();
        let n_lin = layout.layers.iter().filter(|x| **x == CacheLayerLayout::Linear).count();
        let idx_hd = layout.idx_hd();
        let delta_elems = n_lin * layout.la_num_v_heads * layout.la_key_head_dim * layout.la_value_head_dim;
        let conv_per = layout.la_conv_dim * (layout.conv_kernel_dim - 1)
            + layout.hc_hidden * layout.ple_short_conv_state_len;
        let max_blocks = layout.max_seq_len.div_ceil(layout.block_size).max(1);
        let mut blocks = {
            let c = self.cache_mut(h);
            std::mem::take(&mut c.seqs[slot].blocks)
        };
        {
            let c = self.cache_mut(h);
            for b in blocks.drain(..) {
                c.free_blocks.push(b);
            }
        }
        let (delta, conv, idx_comp, idx_scale, idx_tail_k, idx_tail_len, idx_groups, bt) = {
            let c = self.cache(h);
            (c.delta, c.conv, c.idx_comp, c.idx_comp_scale, c.idx_tail_k, c.idx_tail_len,
             c.idx_comp_groups, c.block_table)
        };
        let _ = self.dev.memset_zero(delta + (slot * delta_elems * 4) as u64, delta_elems * 4);
        let _ = self.dev.memset_zero(conv + (slot * n_lin * conv_per * 2) as u64, n_lin * conv_per * 2);
        let comp_slot = match layout.idx_bits {
            4 => (n_idx * layout.indexer_groups_max * idx_hd).div_ceil(2),
            8 => n_idx * layout.indexer_groups_max * idx_hd,
            _ => n_idx * layout.indexer_groups_max * idx_hd * 2,
        };
        let _ = self.dev.memset_zero(idx_comp + (slot * comp_slot) as u64, comp_slot);
        let _ = self.dev.memset_zero(idx_scale + (slot * n_idx * layout.indexer_groups_max * 4) as u64, n_idx * layout.indexer_groups_max * 4);
        let tail_slot = n_idx * layout.indexer_compress_ratio * idx_hd * 2;
        let _ = self.dev.memset_zero(idx_tail_k + (slot * tail_slot) as u64, tail_slot);
        let _ = self.dev.memset_zero(idx_tail_len + (slot * n_idx * 4) as u64, n_idx * 4);
        let _ = self.dev.memset_zero(idx_groups + (slot * n_idx * 4) as u64, n_idx * 4);
        let _ = self.dev.memset_zero(bt + (slot * max_blocks * 4) as u64, max_blocks * 4);
    }

    fn slot_map(&mut self, h: CacheHandle, slot: usize, start_pos: usize, n: usize) -> Result<Vec<u32>> {
        self.cache_reserve(h, slot, start_pos + n);
        let block_size = self.cache(h).layout.block_size;
        let blocks = &self.cache(h).seqs[slot].blocks;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let p = start_pos + i;
            let b = p / block_size;
            let blk = *blocks.get(b).ok_or_else(|| anyhow!("kv cache exhausted (sequence too long)"))?;
            out.push(blk * block_size as u32 + (p % block_size) as u32);
        }
        Ok(out)
    }

    fn blocks_free(&self, h: CacheHandle) -> usize {
        self.cache(h).free_blocks.len()
    }

    fn set_token_meta(&mut self, h: CacheHandle, meta: &TokenMeta) {
        let n = meta.len();
        let maxk = meta.kv_len_of_token.iter().copied().max().unwrap_or(0) as usize;
        self.last_kvlen_max = maxk;
        self.last_n = n;
        let gs = self.dims.indexer_compress_ratio.max(1);
        let score_stride = self.scratch.as_ref().map(|s| s.score_stride).unwrap_or(8192);
        if maxk / gs > score_stride {
            panic!(
                "context of {maxk} tokens exceeds the QSA selection window ({} groups = {} tokens);                  lower --max-seq-len to {} or less",
                score_stride,
                score_stride * gs,
                score_stride * gs
            );
        }
        // ensure scratch exists for this batch size
        self.ensure_scratch(n.max(1));
        if let Err(e) = self.upload_meta(h, meta) {
            panic!("upload meta: {e}");
        }
    }

    fn embed_gather(&mut self, table: WeightId, ids: ActId, out: ActId, n: usize) {
        let (ptr, rows, cols, qt, gs) = {
            let w = self.w(table);
            (w.ptr, w.rows, w.cols, Self::qtype(w.quant), w.quant.group())
        };
        let _ = self.launch(
            "k_embed_gather",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(ptr),
                Arg::I32(rows as i32),
                Arg::I32(cols as i32),
                Arg::I32(qt),
                Arg::I32(gs as i32),
                Arg::Ptr(self.ptr(ids)),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(n as i32),
            ],
        );
    }

    fn ngram_gather(&mut self, table: WeightId, ids: ActId, out: ActId, n: usize) {
        let (ptr, rows, hd, qt, gs) = {
            let w = self.w(table);
            (w.ptr, w.rows, w.cols, Self::qtype(w.quant), w.quant.group())
        };
        let nh = self.dims.ngram_heads;
        let _ = self.launch(
            "k_ngram_gather",
            ((n * nh) as u32, 1, 1),
            ((hd.min(256)) as u32, 1, 1),
            0,
            &[
                Arg::Ptr(ptr),
                Arg::I32(rows as i32),
                Arg::I32(hd as i32),
                Arg::I32(nh as i32),
                Arg::I32(qt),
                Arg::I32(gs as i32),
                Arg::Ptr(self.ptr(ids)),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(n as i32),
            ],
        );
    }

    fn gather_rows(&mut self, x: ActId, rows: ActId, out: ActId, n_out: usize, cols: usize) {
        let _ = self.launch(
            "k_gather_rows",
            (n_out as u32, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(x)),
                Arg::Ptr(self.ptr(rows)),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(n_out as i32),
                Arg::I32(cols as i32),
            ],
        );
    }

    fn linear(&mut self, w: WeightId, x: ActId, out: ActId, n: usize) {
        let _ = self.matmul_t(w, x, out, n);
    }

    fn linear_f32(&mut self, w: WeightId, x: ActId, out: ActId, n: usize) {
        let _ = self.gemv_t(w, x, out, n, true);
    }

    fn linear_silu_mul(&mut self, w: WeightId, x: ActId, out: ActId, n: usize) {
        let inter = self.w(w).rows / 2;
        let split = self.sc().split_out;
        let split_p = self.ptr(split);
        let _ = self.gemv_t(w, x, split, n, false);
        let _ = self.launch(
            "k_silu_mul_split",
            (((n * inter) as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(split_p),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(n as i32),
                Arg::I32(inter as i32),
            ],
        );
    }

    fn linear_add(&mut self, w: WeightId, x: ActId, res: ActId, out: ActId, n: usize) {
        let _ = self.gemv_t(w, x, out, n, false);
        let rows = self.w(w).rows;
        let _ = self.launch(
            "k_add",
            (((n * rows) as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.ptr(out)), Arg::Ptr(self.ptr(res)), Arg::Ptr(self.ptr(out)), Arg::I32((n * rows) as i32)],
        );
    }

    fn copy(&mut self, x: ActId, out: ActId, n: usize, cols: usize) {
        let t = self.t(x);
        let bytes = n * cols * if t.dt == TDType::F32 { 4 } else { 2 };
        let (src, dst) = (t.ptr, self.ptr(out));
        let _ = self.dev.copy_d2d(src, dst, bytes);
    }

    fn silu(&mut self, x: ActId, out: ActId, n_elems: usize) {
        let _ = self.launch("k_silu", ((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &[Arg::Ptr(self.ptr(x)), Arg::Ptr(self.ptr(out)), Arg::I32(n_elems as i32)]);
    }
    fn sigmoid(&mut self, x: ActId, out: ActId, n_elems: usize) {
        let _ = self.launch("k_sigmoid", ((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &[Arg::Ptr(self.ptr(x)), Arg::Ptr(self.ptr(out)), Arg::I32(n_elems as i32)]);
    }
    fn mul(&mut self, a: ActId, b: ActId, out: ActId, n_elems: usize) {
        let _ = self.launch("k_mul", ((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &[Arg::Ptr(self.ptr(a)), Arg::Ptr(self.ptr(b)), Arg::Ptr(self.ptr(out)), Arg::I32(n_elems as i32)]);
    }
    fn add(&mut self, a: ActId, b: ActId, out: ActId, n_elems: usize) {
        let _ = self.launch("k_add", ((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &[Arg::Ptr(self.ptr(a)), Arg::Ptr(self.ptr(b)), Arg::Ptr(self.ptr(out)), Arg::I32(n_elems as i32)]);
    }
    fn add_scaled(&mut self, out: ActId, a: ActId, scale: f32, n_elems: usize) {
        let _ = self.launch("k_add_scaled", ((n_elems as u32).div_ceil(256), 1, 1), (256, 1, 1), 0, &[Arg::Ptr(self.ptr(out)), Arg::Ptr(self.ptr(a)), Arg::F32(scale), Arg::I32(n_elems as i32)]);
    }

    fn rmsnorm(&mut self, x: ActId, w: WeightId, out: ActId, n: usize, group_size: usize, eps: f32, unit_offset: bool) {
        let cols = self.w(w).cols;
        let _ = self.launch(
            "k_rmsnorm_grouped",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(x)),
                Arg::Ptr(self.w(w).ptr),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(n as i32),
                Arg::I32(cols as i32),
                Arg::I32(group_size as i32),
                Arg::F32(eps),
                Arg::I32(unit_offset as i32),
            ],
        );
    }

    fn rmsnorm_rows(&mut self, x: ActId, w: WeightId, out: ActId, n_rows: usize, d: usize, eps: f32) {
        let _ = self.launch(
            "k_rmsnorm_rows",
            (n_rows as u32, 1, 1),
            (d.min(256) as u32, 1, 1),
            0,
            &[Arg::Ptr(self.ptr(x)), Arg::Ptr(self.w(w).ptr), Arg::Ptr(self.ptr(out)), Arg::I32(n_rows as i32), Arg::I32(d as i32), Arg::F32(eps)],
        );
    }

    fn rmsnorm_gated(&mut self, x: ActId, z: ActId, w: WeightId, out: ActId, n_rows: usize, d: usize, eps: f32, gate_sigmoid: bool) {
        let _ = self.launch(
            "k_rmsnorm_gated",
            (n_rows as u32, 1, 1),
            (d.min(256) as u32, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(x)),
                Arg::Ptr(self.ptr(z)),
                Arg::Ptr(self.w(w).ptr),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(n_rows as i32),
                Arg::I32(d as i32),
                Arg::F32(eps),
                Arg::I32(gate_sigmoid as i32),
            ],
        );
    }

    fn gate_broadcast_mul(&mut self, gate: ActId, value: ActId, out: ActId, n: usize, hc: usize, h: usize) {
        let _ = self.launch(
            "k_gate_broadcast_mul",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.ptr(gate)), Arg::Ptr(self.ptr(value)), Arg::Ptr(self.ptr(out)), Arg::I32(n as i32), Arg::I32(hc as i32), Arg::I32(h as i32)],
        );
    }

    fn gate_dot(&mut self, a: ActId, b: ActId, out: ActId, n: usize, hc: usize, h: usize) {
        let _ = self.launch(
            "k_gate_dot",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.ptr(a)), Arg::Ptr(self.ptr(b)), Arg::Ptr(self.ptr(out)), Arg::I32(n as i32), Arg::I32(hc as i32), Arg::I32(h as i32)],
        );
    }

    fn hc_mix(&mut self, normed: ActId, down: WeightId, up: WeightId, out: ActId, n: usize) {
        // Two bandwidth-optimal GEMVs instead of one block-per-token fused kernel:
        // the fused version ran on a single SM per token (~1.8 ms per call) and
        // had a broken warp/lane reduction in the down-projection.
        let low = self.w(down).rows;
        let hch = self.w(up).rows;
        let hc = self.dims.hc_count;
        let h = self.dims.hidden_size;
        let (low_f, low_b) = (self.sc().hc_low_f32, self.sc().hc_low_bf16);
        let wv = self.sc().hc_wv;
        if self.gemv_t(down, normed, low_f, n, true).is_err() {
            return;
        }
        let _ = self.launch(
            "k_hc_low_act",
            (((n * low + 255) / 256) as u32, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(low_f)),
                Arg::Ptr(self.ptr(low_b)),
                Arg::I32((n * low) as i32),
                Arg::I32(hc as i32),
            ],
        );
        if self.gemv_t(up, low_b, wv, n, false).is_err() {
            return;
        }
        let _ = self.launch(
            "k_hc_combine",
            (((h + 255) / 256) as u32, n as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(wv)),
                Arg::Ptr(self.ptr(normed)),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(n as i32),
                Arg::I32(h as i32),
                Arg::I32(hc as i32),
            ],
        );
    }

    fn hc_inject_weights(&mut self, normed: ActId, w: WeightId, out: ActId, n: usize) {
        let hc = self.w(w).rows;
        let hch = self.w(w).cols;
        let _ = self.launch(
            "k_hc_inject_weights",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.w(w).ptr), Arg::Ptr(self.ptr(normed)), Arg::Ptr(self.ptr(out)), Arg::I32(n as i32), Arg::I32(hc as i32), Arg::I32(hch as i32)],
        );
    }

    fn hc_inject(&mut self, hyper: ActId, val: ActId, inj: ActId, n: usize) {
        let hc = self.dims.hc_count;
        let h = self.dims.hidden_size;
        let _ = self.launch(
            "k_hc_inject",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.ptr(hyper)), Arg::Ptr(self.ptr(val)), Arg::Ptr(self.ptr(inj)), Arg::I32(n as i32), Arg::I32(hc as i32), Arg::I32(h as i32)],
        );
    }

    fn hc_broadcast(&mut self, x: ActId, hyper: ActId, n: usize) {
        let hc = self.dims.hc_count;
        let h = self.dims.hidden_size;
        let _ = self.launch(
            "k_hc_broadcast",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.ptr(x)), Arg::Ptr(self.ptr(hyper)), Arg::I32(n as i32), Arg::I32(hc as i32), Arg::I32(h as i32)],
        );
    }

    fn conv1d_silu(&mut self, h: CacheHandle, layer: usize, state_idx: usize, x: ActId, w: WeightId, out: ActId, n: usize, channels: usize, dilation: usize) {
        let layout = self.cache(h).layout.clone();
        let lin = layout.linear_ordinal(layer).expect("linear ordinal");
        let k = self.w(w).cols;
        let per = layout.la_conv_dim * (layout.conv_kernel_dim - 1) + layout.hc_hidden * layout.ple_short_conv_state_len;
        let off = if state_idx == 0 {
            0
        } else {
            layout.la_conv_dim * (layout.conv_kernel_dim - 1)
        };
        let state_base = self.cache(h).conv + (lin * per * 2) as u64;
        let seq_off = self.cache(h).seq_offsets;
        let counts = self.cache(h).counts;
        let nseq = layout.num_slots;
        let _ = n;
        let _ = self.launch(
            "k_conv1d_silu",
            (((channels + 255) / 256) as u32, nseq as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(x)),
                Arg::Ptr(self.w(w).ptr),
                Arg::I32(channels as i32),
                Arg::I32(k as i32),
                Arg::I32(dilation as i32),
                Arg::Ptr(seq_off),
                Arg::Ptr(counts),
                Arg::Ptr(state_base + off as u64 * 2),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(nseq as i32),
                Arg::I32(0),
                Arg::I32(per as i32),
            ],
        );
    }

    fn deltanet(&mut self, h: CacheHandle, layer: usize, qkv: ActId, b: ActId, a: ActId, a_log: WeightId, dt_bias: WeightId, out: ActId, n: usize) {
        let layout = self.cache(h).layout.clone();
        let lin = layout.linear_ordinal(layer).expect("linear ordinal");
        let nv = layout.la_num_v_heads;
        let nk = layout.la_num_k_heads;
        let kd = layout.la_key_head_dim;
        let vd = layout.la_value_head_dim;
        let state_stride = nv * kd * vd;
        let state_base = self.cache(h).delta + (lin * state_stride * 4) as u64;
        let smem = kd * vd * 4;
        let seq_off = self.cache(h).seq_offsets;
        let counts = self.cache(h).counts;
        let nseq = layout.num_slots;
        let _ = n;
        let _ = self.module.set_smem("k_deltanet", smem.max(1024));
        let _ = self.launch(
            "k_deltanet",
            (nseq as u32, nv as u32, 1),
            (128, 1, 1),
            smem.max(1024),
            &[
                Arg::Ptr(self.ptr(qkv)),
                Arg::Ptr(self.ptr(b)),
                Arg::Ptr(self.ptr(a)),
                Arg::Ptr(self.w(a_log).ptr),
                Arg::Ptr(self.w(dt_bias).ptr),
                Arg::Ptr(state_base),
                Arg::Ptr(seq_off),
                Arg::Ptr(counts),
                Arg::Ptr(self.ptr(out)),
                Arg::I32(nseq as i32),
                Arg::I32(nv as i32),
                Arg::I32(nk as i32),
                Arg::I32(kd as i32),
                Arg::I32(vd as i32),
                Arg::I32(state_stride as i32),
                Arg::F32(1e-6),
            ],
        );
    }

    fn qkv_norm_rope(&mut self, h: CacheHandle, _layer: usize, qproj: ActId, kproj: ActId, vproj: ActId, qn_w: WeightId, kn_w: WeightId, q_out: ActId, gate_out: ActId, k_out: ActId, v_out: ActId, n: usize) {
        let dims = self.dims.clone();
        let sc = self.sc();
        let _ = self.launch(
            "k_qkv_norm_rope",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(qproj)),
                Arg::Ptr(self.ptr(kproj)),
                Arg::Ptr(self.ptr(vproj)),
                Arg::Ptr(self.w(qn_w).ptr),
                Arg::Ptr(self.w(kn_w).ptr),
                Arg::Ptr(self.ptr(sc.cos)),
                Arg::Ptr(self.ptr(sc.sin)),
                Arg::I32(dims.num_q_heads as i32),
                Arg::I32(dims.num_kv_heads as i32),
                Arg::I32(dims.head_dim as i32),
                Arg::I32(dims.rotary_dim as i32),
                Arg::F32(dims.rms_eps),
                Arg::Ptr(self.ptr(q_out)),
                Arg::Ptr(self.ptr(gate_out)),
                Arg::Ptr(self.ptr(k_out)),
                Arg::Ptr(self.ptr(v_out)),
            ],
        );
        let _ = h;
    }

    fn kv_append(&mut self, h: CacheHandle, layer: usize, k: ActId, v: ActId, n: usize) {
        let layout = self.cache(h).layout.clone();
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let kv_row = layout.kv_row_len();
        let nkv = layout.num_kv_heads;
        let hd = layout.head_dim;
        let tokens_total = layout.num_blocks * layout.block_size;
        let row_bytes = if layout.kv_i4 { kv_row.div_ceil(2) } else if layout.kv_i8 { kv_row } else { kv_row * 2 };
        let layer_off = (idx * tokens_total * row_bytes) as u64;
        let scale_off = (idx * tokens_total * nkv * 4) as u64;
        let c = self.cache(h);
        let (kv_k, kv_v, slots) = (c.kv_k + layer_off, c.kv_v + layer_off, c.meta_slot);
        if layout.kv_i4 {
            let (sk, sv) = (c.kv_sk + scale_off, c.kv_sv + scale_off);
            let _ = self.launch(
                "k_kv_append_i4",
                (n as u32, nkv as u32, 1),
                (hd.min(256) as u32, 1, 1),
                0,
                &[
                    Arg::Ptr(self.ptr(k)),
                    Arg::Ptr(self.ptr(v)),
                    Arg::Ptr(slots),
                    Arg::I32(nkv as i32),
                    Arg::I32(hd as i32),
                    Arg::Ptr(kv_k),
                    Arg::Ptr(kv_v),
                    Arg::Ptr(sk),
                    Arg::Ptr(sv),
                    Arg::I32(n as i32),
                ],
            );
        } else if layout.kv_i8 {
            let (sk, sv) = (c.kv_sk + scale_off, c.kv_sv + scale_off);
            let _ = self.launch(
                "k_kv_append_i8",
                (n as u32, nkv as u32, 1),
                (hd.min(256) as u32, 1, 1),
                0,
                &[
                    Arg::Ptr(self.ptr(k)),
                    Arg::Ptr(self.ptr(v)),
                    Arg::Ptr(slots),
                    Arg::I32(nkv as i32),
                    Arg::I32(hd as i32),
                    Arg::Ptr(kv_k),
                    Arg::Ptr(kv_v),
                    Arg::Ptr(sk),
                    Arg::Ptr(sv),
                    Arg::I32(n as i32),
                ],
            );
        } else {
            let _ = self.launch(
                "k_kv_append",
                (n as u32, 1, 1),
                (256, 1, 1),
                0,
                &[Arg::Ptr(self.ptr(k)), Arg::Ptr(self.ptr(v)), Arg::Ptr(slots), Arg::I32(kv_row as i32), Arg::Ptr(kv_k), Arg::Ptr(kv_v), Arg::I32(n as i32)],
            );
        }
    }

    fn indexer_update(&mut self, h: CacheHandle, layer: usize, x_in: ActId, qk_w: WeightId, q_norm_w: WeightId, k_norm_w: WeightId, q_idx: ActId, n: usize) {
        let dims = self.dims.clone();
        let layout = self.cache(h).layout.clone();
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        // 1) qk projection into scratch (reuse split_out at its start)
        let _total = (dims.indexer_n_heads + dims.indexer_kv_heads) * dims.indexer_head_dim;
        let split = self.sc().split_out;
        let split_p = self.ptr(split);
        let _ = self.matmul_t(qk_w, x_in, split, n);
        // 2) q norm+rope, raw keys (moe_act scratch is always larger than n*ihd)
        let sc = self.sc();
        let raw_k = sc.moe_act;
        let raw_k_p = self.ptr(raw_k);
        let (cos_p, sin_p) = (self.ptr(sc.cos), self.ptr(sc.sin));
        let _ = self.launch(
            "k_indexer_q",
            (n as u32, 1, 1),
            (128, 1, 1),
            0,
            &[
                Arg::Ptr(split_p),
                Arg::Ptr(self.w(q_norm_w).ptr),
                Arg::Ptr(cos_p),
                Arg::Ptr(sin_p),
                Arg::I32(dims.indexer_n_heads as i32),
                Arg::I32(dims.indexer_kv_heads as i32),
                Arg::I32(dims.indexer_head_dim as i32),
                Arg::I32(dims.rotary_dim as i32),
                Arg::F32(dims.rms_eps),
                Arg::Ptr(self.ptr(q_idx)),
                Arg::Ptr(raw_k_p),
            ],
        );
        // 3) pooling into compressed keys
        let ihd = layout.idx_hd();
        let gs = layout.indexer_compress_ratio;
        let half = layout.rotary_dim / 2;
        let stride_comp = layout.indexer_groups_max * ihd;
        let _ = layout.idx_bits;
        let c = self.cache(h);
        let tail_k = c.idx_tail_k + (idx * gs * ihd * 2) as u64;
        let tail_cos = c.idx_tail_cos + (idx * gs * half * 4) as u64;
        let tail_sin = c.idx_tail_sin + (idx * gs * half * 4) as u64;
        let tail_len = c.idx_tail_len + (idx * 4) as u64;
        let comp = c.idx_comp + (idx * stride_comp * if layout.idx_bits == 4 { 1 } else if layout.idx_bits == 8 { 2 } else { 4 }) as u64 / 2;
        let comp = if layout.idx_bits == 4 { c.idx_comp + (idx * (stride_comp / 2)) as u64 } else if layout.idx_bits == 8 { c.idx_comp + (idx * stride_comp) as u64 } else { c.idx_comp + (idx * stride_comp * 2) as u64 };
        let comp_scale = c.idx_comp_scale + (idx * layout.num_slots * layout.indexer_groups_max * 4) as u64;
        let comp_groups = c.idx_comp_groups + (idx * 4) as u64;
        let (seq_off, counts) = (c.seq_offsets, c.counts);
        let nseq = layout.num_slots;
        let _ = self.launch(
            "k_indexer_pool",
            (nseq as u32, 1, 1),
            (128, 1, 1),
            (ihd * 4) as usize,
            &[
                Arg::Ptr(raw_k_p),
                Arg::Ptr(cos_p),
                Arg::Ptr(sin_p),
                Arg::Ptr(seq_off),
                Arg::Ptr(counts),
                Arg::I32(ihd as i32),
                Arg::I32(gs as i32),
                Arg::I32(half as i32),
                Arg::F32(dims.rms_eps),
                Arg::Ptr(self.w(k_norm_w).ptr),
                Arg::Ptr(tail_k),
                Arg::Ptr(tail_cos),
                Arg::Ptr(tail_sin),
                Arg::Ptr(tail_len),
                Arg::Ptr(comp),
                Arg::Ptr(comp),
                Arg::Ptr(comp_scale),
                Arg::Ptr(comp_groups),
                Arg::I32(layout.idx_bits as i32),
                Arg::I32(layout.indexer_groups_max as i32),
                Arg::I32(stride_comp as i32),
            ],
        );
    }

    fn indexer_select(&mut self, h: CacheHandle, layer: usize, q_idx: ActId, idx_out: ActId, nsets: usize, n: usize) {
        let dims = self.dims.clone();
        let layout = self.cache(h).layout.clone();
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let ihd = layout.idx_hd();
        let _ = layout.idx_bits;
        let stride_comp = layout.indexer_groups_max * ihd;
        let comp = if layout.idx_bits == 4 { self.cache(h).idx_comp + (idx * (stride_comp / 2)) as u64 } else if layout.idx_bits == 8 { self.cache(h).idx_comp + (idx * stride_comp) as u64 } else { self.cache(h).idx_comp + (idx * stride_comp * 2) as u64 };
        let comp_scale = self.cache(h).idx_comp_scale
            + (idx * layout.num_slots * layout.indexer_groups_max * 4) as u64;
        let (meta_complete, meta_seq, meta_pos, bt) = {
            let c = self.cache(h);
            (c.meta_complete, c.meta_seq, c.meta_pos, c.block_table)
        };
        let max_blocks = layout.max_seq_len.div_ceil(layout.block_size).max(1);
        let gbudget = dims.indexer_group_budget().max(1);
        let gs = layout.indexer_compress_ratio.max(1);
        let sc = self.sc();
        let (score_stride, q_tile) = (sc.score_stride, sc.q_tile);
        let n_chunks0 = score_stride.div_ceil(4096).max(1);
        let _ = sc.cand_cap;
        let scores = self.ptr(sc.scores);
        let q_idx_p = self.ptr(q_idx);
        let idx_out_p = self.ptr(idx_out);
        // Per-tile candidate buffers; expand reads them right after each tile.
        let (cand_vals, cand_idx) = (self.ptr(sc.cand_vals), self.ptr(sc.cand_idx));
        let (cand_vals2, cand_idx2) = (self.ptr(sc.cand_vals2), self.ptr(sc.cand_idx2));
        let mut q0 = 0usize;
        while q0 < n {
            let tile = (n - q0).min(q_tile);
            // The largest group count among this tile's queries.
            let complete = self.backend_complete_groups(h, q0, tile);
            let g_count = complete.max(1);
            let n_chunks = g_count.div_ceil(4096).max(1);
            let _ = n_chunks0;
            let _ = self.launch(
                "k_indexer_scores",
                (tile as u32, n_chunks as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::Ptr(q_idx_p + (q0 * dims.indexer_n_heads * ihd * 2) as u64),
                    Arg::Ptr(comp),
                    Arg::Ptr(comp),
                    Arg::Ptr(comp_scale),
                    Arg::Ptr(meta_seq + (q0 * 4) as u64),
                    Arg::I32(stride_comp as i32),
                    Arg::I32(layout.indexer_groups_max as i32),
                    Arg::I32(layout.idx_bits as i32),
                    Arg::Ptr(meta_complete + (q0 * 4) as u64),
                    Arg::I32(dims.indexer_n_heads as i32),
                    Arg::I32(ihd as i32),
                    Arg::I32(tile as i32),
                    Arg::I32(g_count as i32),
                    Arg::Ptr(scores),
                    Arg::I32(score_stride as i32),
                ],
            );
            // Level 0: top-gbudget per 4096-group chunk (one grid.y block per chunk).
            {
                let len = g_count.min(4096);
                let pad = len.next_power_of_two().max(2);
                let _ = self.launch(
                    "k_topk_chunk",
                    (tile as u32, n_chunks as u32, 1),
                    (1024, 1, 1),
                    pad * 8,
                    &[
                        Arg::Ptr(scores),
                        Arg::I32(score_stride as i32),
                        Arg::I32(g_count as i32),
                        Arg::I32(gbudget as i32),
                        Arg::I32(n_chunks as i32),
                        Arg::Ptr(cand_vals),
                        Arg::Ptr(cand_idx),
                    ],
                );
            }
            // Merge levels until a single chunk of gbudget candidates remains.
            let (mut src_v, mut src_i) = (cand_vals, cand_idx);
            let (mut dst_v, mut dst_i) = (cand_vals2, cand_idx2);
            let mut total = n_chunks * gbudget;
            let mut levels = 0;
            while total > gbudget && levels < 12 {
                let n_ch = total.div_ceil(4096).max(1);
                let len = total.min(4096);
                let pad = len.next_power_of_two().max(2);
                let _ = self.launch(
                    "k_topk_chunk",
                    (tile as u32, n_ch as u32, 1),
                    (1024, 1, 1),
                    pad * 8,
                    &[
                        Arg::Ptr(src_v),
                        Arg::I32(total as i32),
                        Arg::I32(total as i32),
                        Arg::I32(gbudget as i32),
                        Arg::I32(n_ch as i32),
                        Arg::Ptr(dst_v),
                        Arg::Ptr(dst_i),
                    ],
                );
                std::mem::swap(&mut src_v, &mut dst_v);
                std::mem::swap(&mut src_i, &mut dst_i);
                total = n_ch * gbudget;
                levels += 1;
            }
            let _ = self.launch(
                "k_indexer_expand",
                (tile as u32, 1, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::Ptr(src_v),
                    Arg::Ptr(src_i),
                    Arg::I32(gbudget as i32),
                    Arg::Ptr(meta_seq),
                    Arg::Ptr(meta_pos),
                    Arg::Ptr(meta_complete),
                    Arg::I32(gs as i32),
                    Arg::I32(layout.block_size as i32),
                    Arg::I32(max_blocks as i32),
                    Arg::Ptr(bt),
                    Arg::I32(nsets as i32),
                    Arg::Ptr(idx_out_p),
                    Arg::I32(q0 as i32),
                ],
            );
            q0 += tile;
        }
    }

    fn attention(&mut self, h: CacheHandle, layer: usize, q: ActId, out: ActId, indices: ActId, use_index: bool, nsets: usize, n: usize) {
        let layout = self.cache(h).layout.clone();
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let kv_row = layout.kv_row_len();
        let nkv = layout.num_kv_heads;
        let tokens_total = layout.num_blocks * layout.block_size;
        let row_bytes = if layout.kv_i4 { kv_row.div_ceil(2) } else if layout.kv_i8 { kv_row } else { kv_row * 2 };
        let layer_off = (idx * tokens_total * row_bytes) as u64;
        let scale_off = (idx * tokens_total * nkv * 4) as u64;
        let c = self.cache(h);
        let (kv_k, kv_v, bt) = (c.kv_k + layer_off, c.kv_v + layer_off, c.block_table);
        let (meta_kvlen, meta_seq, idx_ptr) = (c.meta_kvlen, c.meta_seq, self.ptr(indices));
        let max_blocks = layout.max_seq_len.div_ceil(layout.block_size).max(1);
        let scale = (layout.head_dim as f32).powf(-0.5);
        let dims = self.dims.clone();
        if layout.kv_i4 {
            let (sk, sv) = (c.kv_sk + scale_off, c.kv_sv + scale_off);
            let _ = self.launch(
                "k_attention_i4",
                (n as u32, dims.num_kv_heads as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::Ptr(self.ptr(q)),
                    Arg::Ptr(kv_k),
                    Arg::Ptr(kv_v),
                    Arg::Ptr(sk),
                    Arg::Ptr(sv),
                    Arg::Ptr(idx_ptr),
                    Arg::Ptr(meta_kvlen),
                    Arg::Ptr(meta_seq),
                    Arg::Ptr(bt),
                    Arg::I32(max_blocks as i32),
                    Arg::I32(layout.block_size as i32),
                    Arg::I32(dims.num_q_heads as i32),
                    Arg::I32(dims.num_kv_heads as i32),
                    Arg::I32(dims.head_dim as i32),
                    Arg::I32(use_index as i32),
                    Arg::I32(nsets as i32),
                    Arg::F32(scale),
                    Arg::Ptr(self.ptr(out)),
                ],
            );
        } else if layout.kv_i8 {
            let (sk, sv) = (c.kv_sk + scale_off, c.kv_sv + scale_off);
            let _ = self.launch(
                "k_attention_i8",
                (n as u32, dims.num_kv_heads as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::Ptr(self.ptr(q)),
                    Arg::Ptr(kv_k),
                    Arg::Ptr(kv_v),
                    Arg::Ptr(sk),
                    Arg::Ptr(sv),
                    Arg::Ptr(idx_ptr),
                    Arg::Ptr(meta_kvlen),
                    Arg::Ptr(meta_seq),
                    Arg::Ptr(bt),
                    Arg::I32(max_blocks as i32),
                    Arg::I32(layout.block_size as i32),
                    Arg::I32(dims.num_q_heads as i32),
                    Arg::I32(dims.num_kv_heads as i32),
                    Arg::I32(dims.head_dim as i32),
                    Arg::I32(use_index as i32),
                    Arg::I32(nsets as i32),
                    Arg::F32(scale),
                    Arg::Ptr(self.ptr(out)),
                ],
            );
        } else {
            let _ = self.launch(
                "k_attention",
                (n as u32, dims.num_kv_heads as u32, 1),
                (256, 1, 1),
                0,
                &[
                    Arg::Ptr(self.ptr(q)),
                    Arg::Ptr(kv_k),
                    Arg::Ptr(kv_v),
                    Arg::Ptr(idx_ptr),
                    Arg::Ptr(meta_kvlen),
                    Arg::Ptr(meta_seq),
                    Arg::Ptr(bt),
                    Arg::I32(max_blocks as i32),
                    Arg::I32(layout.block_size as i32),
                    Arg::I32(dims.num_q_heads as i32),
                    Arg::I32(dims.num_kv_heads as i32),
                    Arg::I32(dims.head_dim as i32),
                    Arg::I32(use_index as i32),
                    Arg::I32(nsets as i32),
                    Arg::F32(scale),
                    Arg::Ptr(self.ptr(out)),
                ],
            );
        }
    }

    fn moe_router(&mut self, gate_w: WeightId, x: ActId, idx_out: ActId, w_out: ActId, n: usize) {
        let dims = self.dims.clone();
        let ne = dims.num_experts;
        let topk = dims.top_k;
        let smem = ne * 4;
        let (gw, gq, gs, grd, grp) = {
            let w = self.w(gate_w);
            (w.ptr, Self::qtype(w.quant), w.quant.group(), w.row_data, w.groups)
        };
        let name = match gq {
            4 => "k_moe_router_q4",
            8 => "k_moe_router_q8",
            0 => "k_moe_router_bf16",
            _ => "k_moe_router_f32",
        };
        let _ = self.launch(
            name,
            (n as u32, 1, 1),
            (256, 1, 1),
            smem,
            &[
                Arg::Ptr(gw),
                Arg::Ptr(self.ptr(x)),
                Arg::I32(n as i32),
                Arg::I32(ne as i32),
                Arg::I32(dims.hidden_size as i32),
                Arg::I32(topk as i32),
                Arg::I32(dims.norm_topk_prob as i32),
                Arg::I32(gs as i32),
                Arg::I32(grd as i32),
                Arg::I32(grp as i32),
                Arg::Ptr(self.ptr(idx_out)),
                Arg::Ptr(self.ptr(w_out)),
            ],
        );
    }

    fn shared_expert(&mut self, gate_w: WeightId, up_w: WeightId, down_w: WeightId, sg_w: WeightId, x: ActId, out: ActId, n: usize) {
        let dims = self.dims.clone();
        let inter = dims.shared_intermediate;
        // gate into split_out[..n*inter], up into split_out[n*inter..]
        let split = self.sc().split_out;
        let split_p = self.ptr(split);
        let _ = self.matmul_t(gate_w, x, split, n);
        // reuse the MoE act scratch for the up projection (n*inter fits)
        let up_buf = self.sc().moe_act;
        let up_p = self.ptr(up_buf);
        let _ = self.matmul_t(up_w, x, up_buf, n);
        let _ = self.launch(
            "k_silu_mul",
            (((n * inter) as u32).div_ceil(256), 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(split_p), Arg::Ptr(up_p), Arg::Ptr(split_p), Arg::I32((n * inter) as i32)],
        );
        let _ = self.matmul_t(down_w, split, out, n);
        let sg = self.sc().shared_gate;
        let sg_p = self.ptr(sg);
        let _ = self.launch(
            "k_shared_gate",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.w(sg_w).ptr), Arg::Ptr(self.ptr(x)), Arg::I32(n as i32), Arg::I32(dims.hidden_size as i32), Arg::Ptr(sg_p)],
        );
        let _ = self.launch(
            "k_scale_rows",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(self.ptr(out)), Arg::Ptr(sg_p), Arg::I32(n as i32), Arg::I32(dims.hidden_size as i32)],
        );
    }

    fn moe_experts(&mut self, gate_up_w: WeightId, down_w: WeightId, x: ActId, idx: ActId, weights: ActId, out: ActId, n: usize) {
        let dims = self.dims.clone();
        let ne = dims.num_experts;
        let topk = dims.top_k;
        let inter = dims.moe_intermediate;
        let h = dims.hidden_size;
        let assignments = n * topk;
        let sc = self.sc();
        let (offsets, cursor, stok, sw, spos, sexp, actv, actc, act, opart) = (
            self.ptr(sc.moe_offsets),
            self.ptr(sc.moe_cursor),
            self.ptr(sc.moe_sorted_tok),
            self.ptr(sc.moe_sorted_w),
            self.ptr(sc.moe_sorted_pos),
            self.ptr(sc.moe_sorted_expert),
            self.ptr(sc.moe_active),
            self.ptr(sc.moe_active_count),
            self.ptr(sc.moe_act),
            self.ptr(sc.moe_out_part),
        );
        let _ = self.launch(
            "k_moe_setup",
            (1, 1, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(self.ptr(idx)),
                Arg::Ptr(self.ptr(weights)),
                Arg::I32(n as i32),
                Arg::I32(topk as i32),
                Arg::I32(ne as i32),
                Arg::Ptr(offsets),
                Arg::Ptr(stok),
                Arg::Ptr(sw),
                Arg::Ptr(spos),
                Arg::Ptr(cursor),
                Arg::Ptr(sexp),
                Arg::Ptr(actv),
                Arg::Ptr(actc),
            ],
        );
        let gu = self.w(gate_up_w);
        let (gu_p, gu_gs, gu_rd) = (gu.ptr, gu.quant.group(), gu.row_data);
        let vec_ok = gu_gs % 32 == 0;
        let gu_name = match gu.quant {
            Quant::Int4 { .. } if vec_ok => "k_moe_gate_up_q4v",
            Quant::Int4 { .. } => "k_moe_gate_up_q4",
            Quant::Int8 { .. } => "k_moe_gate_up_q8",
            _ => "k_moe_gate_up_bf16",
        };
        let _ = self.launch(
            gu_name,
            (((inter + 7) / 8) as u32, ne as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(gu_p),
                Arg::Ptr(self.ptr(x)),
                Arg::I32(ne as i32),
                Arg::Ptr(offsets),
                Arg::Ptr(stok),
                Arg::Ptr(actv),
                Arg::Ptr(actc),
                Arg::I32(inter as i32),
                Arg::I32(h as i32),
                Arg::I32(gu_gs as i32),
                Arg::I32(gu_rd as i32),
                Arg::Ptr(act),
            ],
        );
        let dn = self.w(down_w);
        let (dn_p, dn_gs, dn_rd) = (dn.ptr, dn.quant.group(), dn.row_data);
        let dn_vec_ok = dn_gs % 32 == 0;
        let dn_name = match dn.quant {
            Quant::Int4 { .. } if dn_vec_ok => "k_moe_down_q4v",
            Quant::Int4 { .. } => "k_moe_down_q4",
            Quant::Int8 { .. } => "k_moe_down_q8",
            _ => "k_moe_down_bf16",
        };
        let _ = self.launch(
            dn_name,
            (((h + 7) / 8) as u32, ne as u32, 1),
            (256, 1, 1),
            0,
            &[
                Arg::Ptr(dn_p),
                Arg::Ptr(act),
                Arg::Ptr(sw),
                Arg::I32(ne as i32),
                Arg::Ptr(offsets),
                Arg::Ptr(actv),
                Arg::Ptr(actc),
                Arg::I32(inter as i32),
                Arg::I32(h as i32),
                Arg::I32(dn_gs as i32),
                Arg::I32(dn_rd as i32),
                Arg::Ptr(opart),
            ],
        );
        let _ = self.launch(
            "k_moe_combine",
            (n as u32, 1, 1),
            (256, 1, 1),
            0,
            &[Arg::Ptr(opart), Arg::Ptr(spos), Arg::I32(n as i32), Arg::I32(topk as i32), Arg::I32(h as i32), Arg::Ptr(self.ptr(out))],
        );
    }

    fn topk_logits(&mut self, logits: ActId, vals: ActId, ids: ActId, n: usize, vocab: usize, k: usize) {
        let _ = self.launch(
            "k_topk_logits",
            (n as u32, 1, 1),
            (1024, 1, 1),
            4096 * 8,
            &[
                Arg::Ptr(self.ptr(logits)),
                Arg::I32(n as i32),
                Arg::I32(vocab as i32),
                Arg::I32(k as i32),
                Arg::Ptr(self.ptr(vals)),
                Arg::Ptr(self.ptr(ids)),
            ],
        );
    }

    fn sync(&self) {
        let _ = self.stream.sync();
    }

    fn attach_thread(&self) {
        // SAFETY: the primary context was retained at device open and is valid for
        // the whole process lifetime.
        unsafe {
            let _ = (self.dev.driver.cuCtxSetCurrent)(self.dev.ctx);
        }
    }

    fn check(&self, label: &str) -> anyhow::Result<()> {
        if std::env::var_os("OCTALLM_SYNC_EACH").is_none() {
            return Ok(());
        }
        self.stream
            .sync()
            .map_err(|e| anyhow::anyhow!("checkpoint '{label}': {e:#}"))
    }

    fn free_memory(&self) -> u64 {
        self.dev.free_mem().unwrap_or(0) as u64
    }
}

// SAFETY: the CUDA context is created and used from the thread that owns the
// engine (the server's worker thread); the backend is never accessed concurrently.
unsafe impl Send for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        let _ = self.stream.sync();
        for t in self.tensors.drain(..).flatten() {
            self.dev.free(t.ptr);
        }
        for w in self.weights.drain(..).flatten() {
            self.dev.free(w.ptr);
        }
        for c in self.caches.drain(..).flatten() {
            self.dev.free_host(c.kv_k_host);
            self.dev.free_host(c.kv_v_host);
            for p in [
                c.kv_k, c.kv_v, c.kv_sk, c.kv_sv, c.delta, c.conv, c.idx_comp, c.idx_comp_scale,
                c.idx_tail_k, c.idx_tail_cos,
                c.idx_tail_sin, c.idx_tail_len, c.idx_comp_groups, c.block_table, c.meta_seq,
                c.meta_pos, c.meta_slot, c.meta_kvlen, c.meta_complete, c.seq_offsets, c.counts,
            ] {
                self.dev.free(p);
            }
        }
    }
}
