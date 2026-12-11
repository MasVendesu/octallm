//! Portable CPU backend.
//!
//! This backend is the *numerical reference* for the engine: a direct, readable
//! translation of the HuggingFace `qwen4_moe` reference implementation. It is
//! used to validate the CUDA kernels (`octallm selftest`) and to run tiny models
//! in CI; it also makes the engine usable (slowly) on machines without a GPU.
//!
//! All activations are f32. Weights stay in the shared quantized format and are
//! dequantized on the fly, so memory usage matches the other backends.

use crate::backend::*;
use octallm_core::quant::{dequant_row_range, Quant};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(Clone)]
enum Tensor {
    F32(Vec<f32>),
    U32(Vec<u32>),
}

#[derive(Clone)]
struct Weight {
    rows: usize,
    cols: usize,
    quant: Quant,
    blob: Vec<u8>,
}

#[derive(Clone, Default)]
struct SeqCache {
    cap: usize,
    kv_k: Vec<Vec<f32>>,
    kv_v: Vec<Vec<f32>>,
    delta: Vec<Vec<f32>>,
    conv: Vec<Vec<f32>>,
    idx_comp: Vec<Vec<f32>>,
    idx_groups: Vec<usize>,
    idx_tail: Vec<Vec<f32>>,
    idx_tail_cos: Vec<Vec<f32>>,
    idx_tail_sin: Vec<Vec<f32>>,
    idx_tail_len: Vec<usize>,
}

struct Cache {
    layout: CacheLayout,
    seqs: Vec<SeqCache>,
    meta: TokenMeta,
}

pub struct CpuBackend {
    dims: ModelDims,
    mem_used: u64,
    tensors: Vec<Option<Tensor>>,
    weights: Vec<Option<Weight>>,
    caches: Vec<Option<Cache>>,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl CpuBackend {
    pub fn new() -> Self {
        CpuBackend {
            dims: ModelDims {
                nmax: 4096,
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
            mem_used: 0,
            tensors: Vec::new(),
            weights: Vec::new(),
            caches: Vec::new(),
        }
    }

    fn t(&self, id: ActId) -> &Tensor {
        self.tensors[id as usize].as_ref().expect("tensor freed")
    }
    fn tf(&self, id: ActId) -> &[f32] {
        match self.t(id) {
            Tensor::F32(v) => v,
            Tensor::U32(_) => panic!("expected f32 tensor"),
        }
    }
    fn tu(&self, id: ActId) -> &[u32] {
        match self.t(id) {
            Tensor::U32(v) => v,
            Tensor::F32(_) => panic!("expected u32 tensor"),
        }
    }
    fn tf_mut(&mut self, id: ActId) -> &mut Vec<f32> {
        match self.tensors[id as usize].as_mut().expect("tensor freed") {
            Tensor::F32(v) => v,
            Tensor::U32(_) => panic!("expected f32 tensor"),
        }
    }
    fn tu_mut(&mut self, id: ActId) -> &mut Vec<u32> {
        match self.tensors[id as usize].as_mut().expect("tensor freed") {
            Tensor::U32(v) => v,
            Tensor::F32(_) => panic!("expected u32 tensor"),
        }
    }
    fn w(&self, id: WeightId) -> &Weight {
        self.weights[id as usize].as_ref().expect("weight freed")
    }
    fn cache(&self, h: CacheHandle) -> &Cache {
        self.caches[h as usize].as_ref().expect("cache freed")
    }
    fn cache_mut(&mut self, h: CacheHandle) -> &mut Cache {
        self.caches[h as usize].as_mut().expect("cache freed")
    }
    fn layout(&self, h: CacheHandle) -> CacheLayout {
        self.cache(h).layout.clone()
    }

    fn weight_f32(&self, id: WeightId) -> Vec<f32> {
        let w = self.w(id);
        let mut out = vec![0f32; w.rows * w.cols];
        dequant_row_range(w.quant, &w.blob, w.rows, w.cols, 0, w.rows, &mut out);
        out
    }

    /// Dequantize rows `[r0, r1)` of a weight into a fresh buffer (row-major).
    fn weight_rows_f32(&self, id: WeightId, r0: usize, r1: usize) -> Vec<f32> {
        let w = self.w(id);
        let mut out = Vec::with_capacity((r1 - r0) * w.cols);
        for r in r0..r1 {
            let mut row = vec![0f32; w.cols];
            dequant_row_range(w.quant, &w.blob, w.rows, w.cols, r, r + 1, &mut row);
            out.extend_from_slice(&row);
        }
        out
    }

    fn new_seq_cache(layout: &CacheLayout) -> SeqCache {
        let n_idx = layout.num_indexed();
        let n_lin = layout.layers.iter().filter(|l| **l == CacheLayerLayout::Linear).count();
        SeqCache {
            cap: 0,
            kv_k: vec![Vec::new(); n_idx],
            kv_v: vec![Vec::new(); n_idx],
            delta: (0..n_lin)
                .map(|_| vec![0f32; layout.la_num_v_heads * layout.la_key_head_dim * layout.la_value_head_dim])
                .collect(),
            conv: (0..n_lin)
                .map(|_| {
                    vec![
                        0f32;
                        layout.la_conv_dim * (layout.conv_kernel_dim - 1)
                            + layout.hc_hidden * layout.ple_short_conv_state_len
                    ]
                })
                .collect(),
            idx_comp: vec![Vec::new(); n_idx],
            idx_groups: vec![0; n_idx],
            idx_tail: vec![vec![0f32; layout.indexer_compress_ratio * layout.idx_hd()]; n_idx],
            idx_tail_cos: vec![vec![0f32; layout.indexer_compress_ratio * layout.rotary_dim / 2]; n_idx],
            idx_tail_sin: vec![vec![0f32; layout.indexer_compress_ratio * layout.rotary_dim / 2]; n_idx],
            idx_tail_len: vec![0; n_idx],
        }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s = [0f32; 4];
    let mut i = 0;
    while i + 4 <= n {
        s[0] += a[i] * b[i];
        s[1] += a[i + 1] * b[i + 1];
        s[2] += a[i + 2] * b[i + 2];
        s[3] += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < n {
        s[0] += a[i] * b[i];
        i += 1;
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

#[inline]
fn silu_f(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
#[inline]
fn sigmoid_f(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
fn softplus_f(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}
#[inline]
fn rms_scale(row: &[f32], eps: f32) -> f32 {
    let mut ss = 0f32;
    for &v in row {
        ss += v * v;
    }
    1.0 / (ss / row.len() as f32 + eps).sqrt()
}
#[inline]
fn l2_scale(row: &[f32], eps: f32) -> f32 {
    let mut ss = 0f32;
    for &v in row {
        ss += v * v;
    }
    1.0 / (ss + eps).sqrt()
}

fn apply_rope(x: &mut [f32], cos: &[f32], sin: &[f32], rot: usize) {
    let half = rot / 2;
    for i in 0..half {
        let x1 = x[i];
        let x2 = x[i + half];
        x[i] = x1 * cos[i] - x2 * sin[i];
        x[i + half] = x2 * cos[i] + x1 * sin[i];
    }
}

#[derive(PartialEq)]
struct HeapItem(f32, u32);
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // min-heap on the value; ties broken so that smaller index is "greater"
        other.0.total_cmp(&self.0).then_with(|| self.1.cmp(&other.1))
    }
}

impl Backend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu"
    }
    fn dtype(&self) -> DType {
        DType::F32
    }
    fn configure(&mut self, dims: &ModelDims) {
        self.dims = dims.clone();
    }
    fn dims(&self) -> &ModelDims {
        &self.dims
    }

    fn alloc(&mut self, shape: Shape) -> ActId {
        self.tensors.push(Some(Tensor::F32(vec![0f32; shape.len()])));
        (self.tensors.len() - 1) as ActId
    }
    fn alloc_f32(&mut self, len: usize) -> ActId {
        self.tensors.push(Some(Tensor::F32(vec![0f32; len])));
        (self.tensors.len() - 1) as ActId
    }
    fn alloc_u32(&mut self, len: usize) -> ActId {
        self.tensors.push(Some(Tensor::U32(vec![0u32; len])));
        (self.tensors.len() - 1) as ActId
    }
    fn upload_f32(&mut self, id: ActId, data: &[f32]) {
        let dst = self.tf_mut(id);
        dst[..data.len()].copy_from_slice(data);
    }
    fn upload_bf16(&mut self, id: ActId, data: &[u16]) {
        let dst = self.tf_mut(id);
        for (i, &b) in data.iter().enumerate() {
            dst[i] = f32::from_bits((b as u32) << 16);
        }
    }
    fn upload_u32(&mut self, id: ActId, data: &[u32]) {
        let dst = self.tu_mut(id);
        dst[..data.len()].copy_from_slice(data);
    }
    fn download_f32(&self, id: ActId, len: usize) -> Vec<f32> {
        self.tf(id)[..len].to_vec()
    }
    fn download_u32(&self, id: ActId, len: usize) -> Vec<u32> {
        self.tu(id)[..len].to_vec()
    }

    fn weight(&mut self, rows: usize, cols: usize, quant: Quant) -> WeightId {
        self.weights.push(Some(Weight { rows, cols, quant, blob: Vec::new() }));
        (self.weights.len() - 1) as WeightId
    }
    fn weight_upload(&mut self, id: WeightId, blob: &[u8]) {
        let w = self.weights[id as usize].as_mut().expect("weight freed");
        w.blob.clear();
        w.blob.extend_from_slice(blob);
        let expect = w.quant.blob_len(w.rows, w.cols);
        if w.blob.len() < expect {
            w.blob.resize(expect, 0);
        }
    }
    fn weight_upload_range(&mut self, id: WeightId, byte_off: usize, data: &[u8]) {
        let w = self.weights[id as usize].as_mut().expect("weight freed");
        let end = byte_off + data.len();
        if w.blob.len() < end {
            w.blob.resize(end, 0);
        }
        w.blob[byte_off..end].copy_from_slice(data);
    }

    fn create_cache(&mut self, layout: &CacheLayout) -> CacheHandle {
        let seqs = (0..layout.num_slots).map(|_| Self::new_seq_cache(layout)).collect();
        self.caches.push(Some(Cache { layout: layout.clone(), seqs, meta: TokenMeta::default() }));
        (self.caches.len() - 1) as CacheHandle
    }
    fn cache_reset(&mut self, h: CacheHandle) {
        let cache = self.cache_mut(h);
        let layout = cache.layout.clone();
        for s in cache.seqs.iter_mut() {
            *s = Self::new_seq_cache(&layout);
        }
        cache.meta.clear();
    }
    fn cache_reserve(&mut self, h: CacheHandle, slot: usize, n_tokens: usize) {
        let cache = self.cache_mut(h);
        let layout = cache.layout.clone();
        let s = &mut cache.seqs[slot];
        if n_tokens <= s.cap {
            return;
        }
        let new_cap = n_tokens.next_power_of_two().max(256);
        let kv_row = layout.kv_row_len();
        for v in s.kv_k.iter_mut() {
            v.resize(new_cap * kv_row, 0.0);
        }
        for v in s.kv_v.iter_mut() {
            v.resize(new_cap * kv_row, 0.0);
        }
        let idx_hd = layout.idx_hd();
        for v in s.idx_comp.iter_mut() {
            v.resize(layout.indexer_groups_max * idx_hd, 0.0);
        }
        s.cap = new_cap;
    }
    fn cache_release(&mut self, h: CacheHandle, slot: usize) {
        let cache = self.cache_mut(h);
        let layout = cache.layout.clone();
        cache.seqs[slot] = Self::new_seq_cache(&layout);
    }
    fn set_token_meta(&mut self, h: CacheHandle, meta: &TokenMeta) {
        self.cache_mut(h).meta = meta.clone();
    }

    fn embed_gather(&mut self, table: WeightId, ids: ActId, out: ActId, n: usize) {
        let ids = self.tu(ids)[..n].to_vec();
        let w = self.w(table).clone();
        let cols = w.cols;
        let mut outv = vec![0f32; n * cols];
        outv.par_chunks_mut(cols)
            .zip(ids.par_iter())
            .for_each(|(dst, &id)| {
                dequant_row_range(w.quant, &w.blob, w.rows, cols, id as usize, id as usize + 1, dst);
            });
        self.tf_mut(out)[..n * cols].copy_from_slice(&outv);
    }

    fn gather_rows(&mut self, x: ActId, rows: ActId, out: ActId, n_out: usize, cols: usize) {
        let rows = self.tu(rows)[..n_out].to_vec();
        let src = self.tf(x).to_vec();
        let dst = self.tf_mut(out);
        for (i, &r) in rows.iter().enumerate() {
            let r = r as usize;
            dst[i * cols..(i + 1) * cols].copy_from_slice(&src[r * cols..(r + 1) * cols]);
        }
    }

    fn linear(&mut self, w: WeightId, x: ActId, out: ActId, n: usize) {
        let w = self.w(w).clone();
        let xv = self.tf(x).to_vec();
        let mut res = vec![0f32; n * w.rows];
        res.par_chunks_mut(w.rows).enumerate().for_each(|(t, dst)| {
            let xr = &xv[t * w.cols..(t + 1) * w.cols];
            let mut rowbuf = vec![0f32; w.cols];
            for o in 0..w.rows {
                dequant_row_range(w.quant, &w.blob, w.rows, w.cols, o, o + 1, &mut rowbuf);
                dst[o] = dot(&rowbuf, xr);
            }
        });
        self.tf_mut(out)[..n * w.rows].copy_from_slice(&res);
    }

    fn linear_silu_mul(&mut self, w: WeightId, x: ActId, out: ActId, n: usize) {
        let w = self.w(w).clone();
        let xv = self.tf(x).to_vec();
        let inter = w.rows / 2;
        let mut res = vec![0f32; n * inter];
        res.par_chunks_mut(inter).enumerate().for_each(|(t, dst)| {
            let xr = &xv[t * w.cols..(t + 1) * w.cols];
            let mut rowbuf = vec![0f32; w.cols];
            for i in 0..inter {
                dequant_row_range(w.quant, &w.blob, w.rows, w.cols, i, i + 1, &mut rowbuf);
                let g = dot(&rowbuf, xr);
                dequant_row_range(w.quant, &w.blob, w.rows, w.cols, inter + i, inter + i + 1, &mut rowbuf);
                let u = dot(&rowbuf, xr);
                dst[i] = silu_f(g) * u;
            }
        });
        self.tf_mut(out)[..n * inter].copy_from_slice(&res);
    }

    fn linear_add(&mut self, w: WeightId, x: ActId, res: ActId, out: ActId, n: usize) {
        let winfo = self.w(w).clone();
        let rows = winfo.rows;
        self.linear(w, x, out, n);
        let rv = self.tf(res)[..n * rows].to_vec();
        let dst = self.tf_mut(out);
        for i in 0..n * rows {
            dst[i] += rv[i];
        }
    }

    fn copy(&mut self, x: ActId, out: ActId, n: usize, cols: usize) {
        let xv = self.tf(x)[..n * cols].to_vec();
        self.tf_mut(out)[..n * cols].copy_from_slice(&xv);
    }

    fn silu(&mut self, x: ActId, out: ActId, n_elems: usize) {
        let xv = self.tf(x)[..n_elems].to_vec();
        let dst = self.tf_mut(out);
        for i in 0..n_elems {
            dst[i] = silu_f(xv[i]);
        }
    }
    fn sigmoid(&mut self, x: ActId, out: ActId, n_elems: usize) {
        let xv = self.tf(x)[..n_elems].to_vec();
        let dst = self.tf_mut(out);
        for i in 0..n_elems {
            dst[i] = sigmoid_f(xv[i]);
        }
    }
    fn mul(&mut self, a: ActId, b: ActId, out: ActId, n_elems: usize) {
        let av = self.tf(a)[..n_elems].to_vec();
        let bv = self.tf(b)[..n_elems].to_vec();
        let dst = self.tf_mut(out);
        for i in 0..n_elems {
            dst[i] = av[i] * bv[i];
        }
    }
    fn add(&mut self, a: ActId, b: ActId, out: ActId, n_elems: usize) {
        let av = self.tf(a)[..n_elems].to_vec();
        let bv = self.tf(b)[..n_elems].to_vec();
        let dst = self.tf_mut(out);
        for i in 0..n_elems {
            dst[i] = av[i] + bv[i];
        }
    }
    fn add_scaled(&mut self, out: ActId, a: ActId, scale: f32, n_elems: usize) {
        let av = self.tf(a)[..n_elems].to_vec();
        let dst = self.tf_mut(out);
        for i in 0..n_elems {
            dst[i] += av[i] * scale;
        }
    }

    fn rmsnorm(
        &mut self,
        x: ActId,
        w: WeightId,
        out: ActId,
        n: usize,
        group_size: usize,
        eps: f32,
        unit_offset: bool,
    ) {
        let wv = self.weight_f32(w);
        let xv = self.tf(x).to_vec();
        let cols = wv.len();
        let dst = self.tf_mut(out);
        dst[..n * cols].par_chunks_mut(cols).enumerate().for_each(|(t, d)| {
            let src = &xv[t * cols..(t + 1) * cols];
            for g in 0..cols / group_size {
                let base = g * group_size;
                let s = rms_scale(&src[base..base + group_size], eps);
                for c in 0..group_size {
                    let wgt = if unit_offset { 1.0 + wv[base + c] } else { wv[base + c] };
                    d[base + c] = src[base + c] * s * wgt;
                }
            }
        });
    }

    fn rmsnorm_rows(&mut self, x: ActId, w: WeightId, out: ActId, n_rows: usize, d: usize, eps: f32) {
        let wv = self.weight_f32(w);
        let xv = self.tf(x).to_vec();
        let dst = self.tf_mut(out);
        dst[..n_rows * d].par_chunks_mut(d).enumerate().for_each(|(r, dst_r)| {
            let src = &xv[r * d..(r + 1) * d];
            let s = rms_scale(src, eps);
            for c in 0..d {
                dst_r[c] = src[c] * s * (1.0 + wv[c]);
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_gated(
        &mut self,
        x: ActId,
        z: ActId,
        w: WeightId,
        out: ActId,
        n_rows: usize,
        d: usize,
        eps: f32,
        gate_sigmoid: bool,
    ) {
        let wv = self.weight_f32(w);
        let xv = self.tf(x).to_vec();
        let zv = self.tf(z).to_vec();
        let dst = self.tf_mut(out);
        dst[..n_rows * d].par_chunks_mut(d).enumerate().for_each(|(r, dst_r)| {
            let src = &xv[r * d..(r + 1) * d];
            let gate = &zv[r * d..(r + 1) * d];
            let s = rms_scale(src, eps);
            for c in 0..d {
                let g = if gate_sigmoid { sigmoid_f(gate[c]) } else { silu_f(gate[c]) };
                dst_r[c] = src[c] * s * wv[c] * g;
            }
        });
    }

    fn gate_broadcast_mul(&mut self, gate: ActId, value: ActId, out: ActId, n: usize, hc: usize, h: usize) {
        let gv = self.tf(gate)[..n * hc].to_vec();
        let vv = self.tf(value)[..n * h].to_vec();
        let dst = self.tf_mut(out);
        dst[..n * hc * h].par_chunks_mut(hc * h).enumerate().for_each(|(t, d)| {
            for s in 0..hc {
                let g = gv[t * hc + s];
                let g = g.abs().max(1e-6).sqrt() * if g > 0.0 { 1.0 } else if g < 0.0 { -1.0 } else { 0.0 };
                let sg = sigmoid_f(g);
                for c in 0..h {
                    d[s * h + c] = sg * vv[t * h + c];
                }
            }
        });
    }

    fn hc_mix(&mut self, normed: ActId, down: WeightId, up: WeightId, out: ActId, n: usize) {
        let dw = self.w(down).clone();
        let uw = self.w(up).clone();
        let hch = dw.cols;
        let low = dw.rows;
        let hc = self.dims.hc_count;
        let h = hch / hc;
        let nv = self.tf(normed)[..n * hch].to_vec();
        let mut res = vec![0f32; n * h];
        res.par_chunks_mut(h).enumerate().for_each_init(
            || (vec![0f32; hch], vec![0f32; low], vec![0f32; hch]),
            |(rowbuf, lowv, yv), (t, dst)| {
                let norm_row = &nv[t * hch..(t + 1) * hch];
                // low = silu(down @ normed / hc)
                for j in 0..low {
                    dequant_row_range(dw.quant, &dw.blob, dw.rows, dw.cols, j, j + 1, rowbuf);
                    lowv[j] = silu_f(dot(rowbuf, norm_row) / hc as f32);
                }
                // y = up @ low
                for c in 0..hch {
                    dequant_row_range(uw.quant, &uw.blob, uw.rows, uw.cols, c, c + 1, rowbuf);
                    yv[c] = dot(rowbuf, lowv);
                }
                for c in 0..h {
                    let mut acc = 0f32;
                    for st in 0..hc {
                        let idx = st * h + c;
                        acc += sigmoid_f(yv[idx]) * norm_row[idx];
                    }
                    dst[c] = acc / hc as f32;
                }
            },
        );
        self.tf_mut(out)[..n * h].copy_from_slice(&res);
    }

    fn hc_inject_weights(&mut self, normed: ActId, w: WeightId, out: ActId, n: usize) {
        let ww = self.w(w).clone();
        let hc = ww.rows;
        let hch = ww.cols;
        let hc_count = hc.max(1);
        let _ = hc_count;
        let nv = self.tf(normed)[..n * hch].to_vec();
        let hc_dim = self.dims.hc_count;
        let dst = self.tf_mut(out);
        dst[..n * hc].par_chunks_mut(hc).enumerate().for_each(|(t, d)| {
            let mut rowbuf = vec![0f32; hch];
            for j in 0..hc {
                dequant_row_range(ww.quant, &ww.blob, ww.rows, ww.cols, j, j + 1, &mut rowbuf);
                let v = dot(&rowbuf, &nv[t * hch..(t + 1) * hch]);
                d[j] = 2.0 * sigmoid_f(v / hc_dim as f32);
            }
        });
    }

    fn hc_inject(&mut self, hyper: ActId, val: ActId, inj: ActId, n: usize) {
        let hc = self.dims.hc_count;
        let h = self.dims.hidden_size;
        let vv = self.tf(val)[..n * h].to_vec();
        let iv = self.tf(inj)[..n * hc].to_vec();
        let dst = self.tf_mut(hyper);
        for t in 0..n {
            for s in 0..hc {
                let w = iv[t * hc + s];
                let base = t * hc * h + s * h;
                for c in 0..h {
                    dst[base + c] += vv[t * h + c] * w;
                }
            }
        }
    }

    fn hc_broadcast(&mut self, x: ActId, hyper: ActId, n: usize) {
        let hc = self.dims.hc_count;
        let h = self.dims.hidden_size;
        let xv = self.tf(x)[..n * h].to_vec();
        let dst = self.tf_mut(hyper);
        for t in 0..n {
            for s in 0..hc {
                let base = t * hc * h + s * h;
                dst[base..base + h].copy_from_slice(&xv[t * h..(t + 1) * h]);
            }
        }
    }

    fn conv1d_silu(
        &mut self,
        h: CacheHandle,
        layer: usize,
        state_idx: usize,
        x: ActId,
        w: WeightId,
        out: ActId,
        n: usize,
        channels: usize,
        dilation: usize,
    ) {
        let ww = self.w(w).clone();
        let k = ww.cols;
        let wf = self.weight_f32(w);
        let xv = self.tf(x)[..n * channels].to_vec();
        let layout = self.layout(h);
        let lin = layout.linear_ordinal(layer).expect("linear ordinal");
        let meta = self.cache(h).meta.clone();
        let need = (k - 1) * dilation;
        let off_state0 = 0usize;
        let off_state1 = layout.la_conv_dim * (layout.conv_kernel_dim - 1);
        let base = if state_idx == 0 { off_state0 } else { off_state1 };
        let cache = self.cache_mut(h);
        let mut results = vec![0f32; n * channels];
        for t in 0..n {
            let seq = meta.seq_of_token[t] as usize;
            let s = &mut cache.seqs[seq];
            let state = &mut s.conv[lin][base..base + channels * need];
            let xrow = &xv[t * channels..(t + 1) * channels];
            for ch in 0..channels {
                let st = &mut state[ch * need..(ch + 1) * need];
                let mut acc = 0f32;
                for j in 0..k {
                    let idx = j * dilation;
                    let val = if idx < need { st[idx] } else { xrow[ch] };
                    acc += wf[ch * k + j] * val;
                }
                results[t * channels + ch] = silu_f(acc);
                for i in 0..need.saturating_sub(1) {
                    st[i] = st[i + 1];
                }
                if need > 0 {
                    st[need - 1] = xrow[ch];
                }
            }
        }
        self.tf_mut(out)[..n * channels].copy_from_slice(&results);
    }

    fn deltanet(
        &mut self,
        h: CacheHandle,
        layer: usize,
        qkv: ActId,
        b: ActId,
        a: ActId,
        a_log: WeightId,
        dt_bias: WeightId,
        out: ActId,
        n: usize,
    ) {
        let layout = self.layout(h);
        let lin = layout.linear_ordinal(layer).expect("linear ordinal");
        let nv = layout.la_num_v_heads;
        let nk = layout.la_num_k_heads;
        let kd = layout.la_key_head_dim;
        let vd = layout.la_value_head_dim;
        let key_dim = nk * kd;
        let value_dim = nv * vd;
        let group = nv / nk;
        let row_len = key_dim * 2 + value_dim;
        let a_logv = self.weight_f32(a_log);
        let dtv = self.weight_f32(dt_bias);
        let qkvv = self.tf(qkv)[..n * row_len].to_vec();
        let bv = self.tf(b)[..n * nv].to_vec();
        let av = self.tf(a)[..n * nv].to_vec();
        let meta = self.cache(h).meta.clone();
        let cache = self.cache_mut(h);
        let mut results = vec![0f32; n * value_dim];
        let scale = (kd as f32).powf(-0.5);
        let mut kv_mem = vec![0f32; vd];
        let mut delta_v = vec![0f32; vd];
        for t in 0..n {
            let seq = meta.seq_of_token[t] as usize;
            let row = &qkvv[t * row_len..(t + 1) * row_len];
            let q_all = &row[..key_dim];
            let k_all = &row[key_dim..2 * key_dim];
            let v_all = &row[2 * key_dim..];
            let s = &mut cache.seqs[seq];
            let state = &mut s.delta[lin];
            for hv in 0..nv {
                let kh = hv / group;
                let g = -a_logv[hv].exp() * softplus_f(av[t * nv + hv] + dtv[hv]);
                let decay = g.exp();
                let beta = sigmoid_f(bv[t * nv + hv]);
                let krow_ = &k_all[kh * kd..(kh + 1) * kd];
                let ksc = l2_scale(krow_, 1e-6);
                let mut krow_buf = vec![0f32; kd];
                for (i, v) in krow_.iter().enumerate() {
                    krow_buf[i] = v * ksc;
                }
                let krow = &krow_buf[..];
                let qrow = &q_all[kh * kd..(kh + 1) * kd];
                let st = &mut state[hv * kd * vd..(hv + 1) * kd * vd];
                for x in st.iter_mut() {
                    *x *= decay;
                }
                kv_mem.iter_mut().for_each(|v| *v = 0.0);
                for kk in 0..kd {
                    let kv = krow[kk];
                    let row_s = &st[kk * vd..(kk + 1) * vd];
                    for v in 0..vd {
                        kv_mem[v] += row_s[v] * kv;
                    }
                }
                for v in 0..vd {
                    delta_v[v] = (v_all[hv * vd + v] - kv_mem[v]) * beta;
                }
                for kk in 0..kd {
                    let kv = krow[kk];
                    let row_s = &mut st[kk * vd..(kk + 1) * vd];
                    for v in 0..vd {
                        row_s[v] += kv * delta_v[v];
                    }
                }
                let qsc = l2_scale(qrow, 1e-6) * scale;
                for v in 0..vd {
                    let mut acc = 0f32;
                    for kk in 0..kd {
                        acc += st[kk * vd + v] * qrow[kk];
                    }
                    results[t * value_dim + hv * vd + v] = acc * qsc;
                }
            }
        }
        self.tf_mut(out)[..n * value_dim].copy_from_slice(&results);
    }

    fn qkv_norm_rope(
        &mut self,
        h: CacheHandle,
        layer: usize,
        qproj: ActId,
        kproj: ActId,
        vproj: ActId,
        qn_w: WeightId,
        kn_w: WeightId,
        q_out: ActId,
        gate_out: ActId,
        k_out: ActId,
        v_out: ActId,
        n: usize,
    ) {
        let layout = self.layout(h);
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let dims = self.dims.clone();
        let nq = dims.num_q_heads;
        let nkv = dims.num_kv_heads;
        let hd = dims.head_dim;
        let rot = dims.rotary_dim;
        let qn = self.weight_f32(qn_w);
        let kn = self.weight_f32(kn_w);
        let qp = self.tf(qproj)[..n * nq * hd * 2].to_vec();
        let kp = self.tf(kproj)[..n * nkv * hd].to_vec();
        let vp = self.tf(vproj)[..n * nkv * hd].to_vec();
        let meta = self.cache(h).meta.clone();
        let (cosv, sinv): (Vec<Vec<f32>>, Vec<Vec<f32>>) = meta
            .pos_of_token
            .iter()
            .map(|&p| layout.round_cos_sin(p))
            .unzip();
        let mut qo = vec![0f32; n * nq * hd];
        let mut go = vec![0f32; n * nq * hd];
        let mut ko = vec![0f32; n * nkv * hd];
        let mut vo = vec![0f32; n * nkv * hd];
        qo.par_chunks_mut(nq * hd)
            .zip(go.par_chunks_mut(nq * hd))
            .zip(ko.par_chunks_mut(nkv * hd))
            .zip(vo.par_chunks_mut(nkv * hd))
            .enumerate()
            .for_each(|(t, (((qo_t, go_t), ko_t), vo_t))| {
                let cos = &cosv[t];
                let sin = &sinv[t];
                for hh in 0..nq {
                    let block = &qp[t * nq * hd * 2 + hh * hd * 2..t * nq * hd * 2 + (hh + 1) * hd * 2];
                    let q = &block[..hd];
                    let g = &block[hd..];
                    let sc = rms_scale(q, dims.rms_eps);
                    let dst = &mut qo_t[hh * hd..(hh + 1) * hd];
                    for c in 0..hd {
                        dst[c] = q[c] * sc * (1.0 + qn[c]);
                    }
                    apply_rope(dst, cos, sin, rot);
                    let gd = &mut go_t[hh * hd..(hh + 1) * hd];
                    for c in 0..hd {
                        gd[c] = sigmoid_f(g[c]);
                    }
                }
                for hh in 0..nkv {
                    let k = &kp[t * nkv * hd + hh * hd..t * nkv * hd + (hh + 1) * hd];
                    let sc = rms_scale(k, dims.rms_eps);
                    let dst = &mut ko_t[hh * hd..(hh + 1) * hd];
                    for c in 0..hd {
                        dst[c] = k[c] * sc * (1.0 + kn[c]);
                    }
                    apply_rope(dst, cos, sin, rot);
                    vo_t[hh * hd..(hh + 1) * hd]
                        .copy_from_slice(&vp[t * nkv * hd + hh * hd..t * nkv * hd + (hh + 1) * hd]);
                }
            });
        self.tf_mut(q_out)[..n * nq * hd].copy_from_slice(&qo);
        self.tf_mut(gate_out)[..n * nq * hd].copy_from_slice(&go);
        self.tf_mut(k_out)[..n * nkv * hd].copy_from_slice(&ko);
        self.tf_mut(v_out)[..n * nkv * hd].copy_from_slice(&vo);
        let _ = idx;
    }

    fn kv_append(&mut self, h: CacheHandle, layer: usize, k: ActId, v: ActId, n: usize) {
        let layout = self.layout(h);
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let kv_row = layout.kv_row_len();
        let kv = self.tf(k)[..n * kv_row].to_vec();
        let vv = self.tf(v)[..n * kv_row].to_vec();
        let meta = self.cache(h).meta.clone();
        let cache = self.cache_mut(h);
        for t in 0..n {
            let seq = meta.seq_of_token[t] as usize;
            let slot = meta.slot_of_token[t] as usize;
            let s = &mut cache.seqs[seq];
            let need = (slot + 1) * kv_row;
            if s.kv_k[idx].len() < need {
                s.kv_k[idx].resize(need.next_power_of_two(), 0.0);
                s.kv_v[idx].resize(need.next_power_of_two(), 0.0);
            }
            s.kv_k[idx][slot * kv_row..(slot + 1) * kv_row].copy_from_slice(&kv[t * kv_row..(t + 1) * kv_row]);
            s.kv_v[idx][slot * kv_row..(slot + 1) * kv_row].copy_from_slice(&vv[t * kv_row..(t + 1) * kv_row]);
        }
    }

    fn indexer_update(
        &mut self,
        h: CacheHandle,
        layer: usize,
        x_in: ActId,
        qk_w: WeightId,
        q_norm_w: WeightId,
        k_norm_w: WeightId,
        q_idx: ActId,
        n: usize,
    ) {
        let layout = self.layout(h);
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let dims = self.dims.clone();
        let nh = dims.indexer_n_heads;
        let nkv = dims.indexer_kv_heads;
        let ihd = dims.indexer_head_dim;
        let gs = dims.indexer_compress_ratio;
        let rot = dims.rotary_dim;
        let half = rot / 2;
        let qn = self.weight_f32(q_norm_w);
        let kn = self.weight_f32(k_norm_w);
        // qk projection
        let w = self.w(qk_w).clone();
        let xv = self.tf(x_in)[..n * w.cols].to_vec();
        let total = (nh + nkv) * ihd;
        let mut qk = vec![0f32; n * total];
        qk.par_chunks_mut(total).enumerate().for_each(|(t, dst)| {
            let xr = &xv[t * w.cols..(t + 1) * w.cols];
            let mut rowbuf = vec![0f32; w.cols];
            for o in 0..total {
                dequant_row_range(w.quant, &w.blob, w.rows, w.cols, o, o + 1, &mut rowbuf);
                dst[o] = dot(&rowbuf, xr);
            }
        });
        let meta = self.cache(h).meta.clone();
        let mut qo = vec![0f32; n * nh * ihd];
        let cache = self.cache_mut(h);
        for t in 0..n {
            let seq = meta.seq_of_token[t] as usize;
            let (cos, sin) = layout.round_cos_sin(meta.pos_of_token[t]);
            for hh in 0..nh {
                let src = &qk[t * total + hh * ihd..t * total + (hh + 1) * ihd];
                let sc = rms_scale(src, dims.rms_eps);
                let dst = &mut qo[t * nh * ihd + hh * ihd..t * nh * ihd + (hh + 1) * ihd];
                for c in 0..ihd {
                    dst[c] = src[c] * sc * (1.0 + qn[c]);
                }
                apply_rope(dst, &cos, &sin, rot);
            }
            // raw key (no norm, no rope): pooled later
            let raw = &qk[t * total + nh * ihd..t * total + (nh + 1) * ihd * 1];
            let s = &mut cache.seqs[seq];
            let tl = s.idx_tail_len[idx];
            debug_assert!(tl < gs);
            s.idx_tail[idx][tl * ihd..(tl + 1) * ihd].copy_from_slice(raw);
            s.idx_tail_cos[idx][tl * half..(tl + 1) * half].copy_from_slice(&cos[..half]);
            s.idx_tail_sin[idx][tl * half..(tl + 1) * half].copy_from_slice(&sin[..half]);
            s.idx_tail_len[idx] = tl + 1;
            if s.idx_tail_len[idx] == gs {
                // pool: mean over the group, then k-norm, then rope with the group-start cos/sin
                let mut pooled = vec![0f32; ihd];
                for i in 0..gs {
                    for c in 0..ihd {
                        pooled[c] += s.idx_tail[idx][i * ihd + c];
                    }
                }
                for c in 0..ihd {
                    pooled[c] /= gs as f32;
                }
                let sc = rms_scale(&pooled, dims.rms_eps);
                let mut pooled_n = pooled.clone();
                for c in 0..ihd {
                    pooled_n[c] = pooled[c] * sc * (1.0 + kn[c]);
                }
                apply_rope(&mut pooled_n, &s.idx_tail_cos[idx][..half], &s.idx_tail_sin[idx][..half], rot);
                let g = s.idx_groups[idx];
                if g < layout.indexer_groups_max {
                    s.idx_comp[idx][g * ihd..(g + 1) * ihd].copy_from_slice(&pooled_n);
                    s.idx_groups[idx] = g + 1;
                }
                s.idx_tail_len[idx] = 0;
            }
        }
        self.tf_mut(q_idx)[..n * nh * ihd].copy_from_slice(&qo);
    }

    fn indexer_select(
        &mut self,
        h: CacheHandle,
        layer: usize,
        q_idx: ActId,
        idx_out: ActId,
        nsets: usize,
        n: usize,
    ) {
        let layout = self.layout(h);
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let dims = self.dims.clone();
        let nh = dims.indexer_n_heads;
        let ihd = dims.indexer_head_dim;
        let gs = dims.indexer_compress_ratio;
        let gbudget = dims.indexer_group_budget();
        let q = self.tf(q_idx)[..n * nh * ihd].to_vec();
        let meta = self.cache(h).meta.clone();
        let scale = (ihd as f32).powf(-0.5);
        let mut outv = vec![u32::MAX; n * nsets];
        outv.par_chunks_mut(nsets).enumerate().for_each(|(t, dst)| {
            // This closure needs read-only access to the cache; handled below.
            let _ = (t, &dst);
        });
        // Sequential loop (needs borrow of cache); cheap enough for the reference backend.
        for t in 0..n {
            let seq = meta.seq_of_token[t] as usize;
            let pos = meta.pos_of_token[t] as usize;
            let complete_groups = (pos + 1) / gs;
            let avail = complete_groups.min(self.cache(h).seqs[seq].idx_groups[idx]);
            let mut scores = vec![f32::NEG_INFINITY; avail];
            {
                let cache = self.cache(h);
                let comp = &cache.seqs[seq].idx_comp[idx];
                for g in 0..avail {
                    let mut s = 0f32;
                    let kh = &comp[g * ihd..(g + 1) * ihd];
                    for hh in 0..nh {
                        let qh = &q[t * nh * ihd + hh * ihd..t * nh * ihd + (hh + 1) * ihd];
                        let d = dot(qh, kh);
                        s += d.max(0.0);
                    }
                    scores[g] = s * scale;
                }
            }
            let k = gbudget.min(avail);
            let mut order: Vec<u32> = (0..avail as u32).collect();
            order.sort_by(|&a, &b| {
                scores[b as usize]
                    .total_cmp(&scores[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            let mut w = 0usize;
            for &g in order.iter().take(k) {
                let base = g as usize * gs;
                for j in 0..gs {
                    if w < nsets {
                        dst_prepare(&mut outv, t, nsets, w, (base + j) as u32);
                        w += 1;
                    }
                }
            }
            // tail: current incomplete group up to pos
            let tail_start = complete_groups * gs;
            for p in tail_start..=pos {
                if w < nsets {
                    dst_prepare(&mut outv, t, nsets, w, p as u32);
                    w += 1;
                }
            }
        }
        for t in 0..n {
            for w in 0..nsets {
                if outv[t * nsets + w] != u32::MAX {
                    // positions -> physical slots
                    let seq = meta.seq_of_token[t] as usize;
                    let _ = seq;
                }
            }
        }
        self.tu_mut(idx_out)[..n * nsets].copy_from_slice(&outv);
    }

    fn attention(
        &mut self,
        h: CacheHandle,
        layer: usize,
        q: ActId,
        out: ActId,
        indices: ActId,
        use_index: bool,
        nsets: usize,
        n: usize,
    ) {
        let layout = self.layout(h);
        let idx = layout.indexed_ordinal(layer).expect("indexed ordinal");
        let dims = self.dims.clone();
        let nq = dims.num_q_heads;
        let nkv = dims.num_kv_heads;
        let hd = dims.head_dim;
        let group = nq / nkv;
        let kv_row = dims.kv_row_len();
        let scale = (hd as f32).powf(-0.5);
        let qv = self.tf(q)[..n * nq * hd].to_vec();
        let meta = self.cache(h).meta.clone();
        let indices_v = if use_index { self.tu(indices)[..n * nsets].to_vec() } else { Vec::new() };
        let mut res = vec![0f32; n * nq * hd];
        for t in 0..n {
            let seq = meta.seq_of_token[t] as usize;
            let kv_len = meta.kv_len_of_token[t] as usize;
            let cache = self.cache(h);
            let kbuf = &cache.seqs[seq].kv_k[idx];
            let vbuf = &cache.seqs[seq].kv_v[idx];
            let slots: Vec<u32> = if use_index {
                indices_v[t * nsets..(t + 1) * nsets]
                    .iter()
                    .copied()
                    .filter(|&s| s != u32::MAX)
                    .collect()
            } else {
                (0..kv_len as u32).collect()
            };
            for kvh in 0..nkv {
                let mut m = vec![f32::NEG_INFINITY; group];
                let mut l = vec![0f32; group];
                let mut acc = vec![0f32; group * hd];
                for &slot in &slots {
                    let s = slot as usize;
                    let krow = &kbuf[s * kv_row + kvh * hd..s * kv_row + (kvh + 1) * hd];
                    let vrow = &vbuf[s * kv_row + kvh * hd..s * kv_row + (kvh + 1) * hd];
                    for g in 0..group {
                        let qh = kvh * group + g;
                        let qrow = &qv[t * nq * hd + qh * hd..t * nq * hd + (qh + 1) * hd];
                        let sc = dot(qrow, krow) * scale;
                        if sc > m[g] {
                            let corr = (m[g] - sc).exp();
                            l[g] = l[g] * corr + 1.0;
                            for c in 0..hd {
                                acc[g * hd + c] = acc[g * hd + c] * corr + vrow[c];
                            }
                            m[g] = sc;
                        } else {
                            let p = (sc - m[g]).exp();
                            l[g] += p;
                            for c in 0..hd {
                                acc[g * hd + c] += p * vrow[c];
                            }
                        }
                    }
                }
                for g in 0..group {
                    let qh = kvh * group + g;
                    let inv = 1.0 / l[g].max(1e-20);
                    for c in 0..hd {
                        res[t * nq * hd + qh * hd + c] = acc[g * hd + c] * inv;
                    }
                }
            }
        }
        self.tf_mut(out)[..n * nq * hd].copy_from_slice(&res);
    }

    fn moe_router(&mut self, gate_w: WeightId, x: ActId, idx_out: ActId, w_out: ActId, n: usize) {
        let w = self.w(gate_w).clone();
        let e = w.rows;
        let h = w.cols;
        let k = self.dims.top_k;
        let norm = self.dims.norm_topk_prob;
        let xv = self.tf(x)[..n * h].to_vec();
        let mut logits = vec![0f32; n * e];
        logits.par_chunks_mut(e).enumerate().for_each(|(t, dst)| {
            let xr = &xv[t * h..(t + 1) * h];
            let mut rowbuf = vec![0f32; h];
            for o in 0..e {
                dequant_row_range(w.quant, &w.blob, e, h, o, o + 1, &mut rowbuf);
                dst[o] = dot(&rowbuf, xr);
            }
        });
        let mut idxs = vec![0u32; n * k];
        let mut ws = vec![0f32; n * k];
        idxs.par_chunks_mut(k)
            .zip(ws.par_chunks_mut(k))
            .zip(logits.par_chunks(e))
            .for_each(|((idst, wdst), lg)| {
                let mut mx = f32::NEG_INFINITY;
                for &v in lg {
                    mx = mx.max(v);
                }
                let mut sum = 0f32;
                let probs: Vec<f32> = lg.iter().map(|&v| {
                    let p = (v - mx).exp();
                    sum += p;
                    p
                }).collect();
                let inv = 1.0 / sum;
                let mut order: Vec<u32> = (0..e as u32).collect();
                order.sort_by(|&a, &b| {
                    probs[b as usize].total_cmp(&probs[a as usize]).then_with(|| a.cmp(&b))
                });
                let mut tot = 0f32;
                for j in 0..k {
                    idst[j] = order[j];
                    wdst[j] = probs[order[j] as usize] * inv;
                    tot += wdst[j];
                }
                if norm && tot > 0.0 {
                    for j in 0..k {
                        wdst[j] /= tot;
                    }
                }
            });
        self.tu_mut(idx_out)[..n * k].copy_from_slice(&idxs);
        self.tf_mut(w_out)[..n * k].copy_from_slice(&ws);
    }

    fn shared_expert(
        &mut self,
        gate_w: WeightId,
        up_w: WeightId,
        down_w: WeightId,
        sg_w: WeightId,
        x: ActId,
        out: ActId,
        n: usize,
    ) {
        let gw = self.w(gate_w).clone();
        let uw = self.w(up_w).clone();
        let dw = self.w(down_w).clone();
        let sgw = self.w(sg_w).clone();
        let h = gw.cols;
        let inter = gw.rows;
        let xv = self.tf(x)[..n * h].to_vec();
        let mut res = vec![0f32; n * h];
        let sgbuf = self.weight_rows_f32(sg_w, 0, 1);
        res.par_chunks_mut(h).enumerate().for_each(|(t, dst)| {
            let xr = &xv[t * h..(t + 1) * h];
            let mut rowbuf = vec![0f32; h];
            let mut act = vec![0f32; inter];
            for o in 0..inter {
                dequant_row_range(gw.quant, &gw.blob, gw.rows, gw.cols, o, o + 1, &mut rowbuf);
                let g = dot(&rowbuf, xr);
                dequant_row_range(uw.quant, &uw.blob, uw.rows, uw.cols, o, o + 1, &mut rowbuf);
                let u = dot(&rowbuf, xr);
                act[o] = silu_f(g) * u;
            }
            let mut downbuf = vec![0f32; inter];
            for o in 0..h {
                dequant_row_range(dw.quant, &dw.blob, dw.rows, dw.cols, o, o + 1, &mut downbuf);
                dst[o] = dot(&downbuf, &act);
            }
            let gate = sigmoid_f(dot(&sgbuf, xr));
            for o in 0..h {
                dst[o] *= gate;
            }
            let _ = sgw;
        });
        self.tf_mut(out)[..n * h].copy_from_slice(&res);
    }

    fn moe_experts(
        &mut self,
        gate_up_w: WeightId,
        down_w: WeightId,
        x: ActId,
        idx: ActId,
        weights: ActId,
        out: ActId,
        n: usize,
    ) {
        let gu = self.w(gate_up_w).clone();
        let dn = self.w(down_w).clone();
        let dims = self.dims.clone();
        let h = dims.hidden_size;
        let inter = dims.moe_intermediate;
        let k = dims.top_k;
        let ne = dims.num_experts;
        let xv = self.tf(x)[..n * h].to_vec();
        let idv = self.tu(idx)[..n * k].to_vec();
        let wv = self.tf(weights)[..n * k].to_vec();
        let mut res = vec![0f32; n * h];
        res.par_chunks_mut(h).enumerate().for_each(|(t, dst)| {
            let xr = &xv[t * h..(t + 1) * h];
            for j in 0..k {
                let e = idv[t * k + j] as usize;
                debug_assert!(e < ne);
                let wj = wv[t * k + j];
                let mut rowbuf = vec![0f32; h];
                let mut act = vec![0f32; inter];
                for o in 0..inter {
                    let r = e * 2 * inter + o;
                    dequant_row_range(gu.quant, &gu.blob, gu.rows, gu.cols, r, r + 1, &mut rowbuf);
                    let g = dot(&rowbuf, xr);
                    let r2 = e * 2 * inter + inter + o;
                    dequant_row_range(gu.quant, &gu.blob, gu.rows, gu.cols, r2, r2 + 1, &mut rowbuf);
                    let u = dot(&rowbuf, xr);
                    act[o] = silu_f(g) * u;
                }
                let mut downbuf = vec![0f32; inter];
                for o in 0..h {
                    let r = e * h + o;
                    dequant_row_range(dn.quant, &dn.blob, dn.rows, dn.cols, r, r + 1, &mut downbuf);
                    dst[o] += wj * dot(&downbuf, &act);
                }
            }
        });
        self.tf_mut(out)[..n * h].copy_from_slice(&res);
    }

    fn slot_map(&mut self, h: CacheHandle, slot: usize, start_pos: usize, n: usize) -> anyhow::Result<Vec<u32>> {
        // The CPU backend stores KV contiguously, so slot == position.
        self.cache_reserve(h, slot, start_pos + n);
        Ok((start_pos..start_pos + n).map(|p| p as u32).collect())
    }

    fn blocks_free(&self, _h: CacheHandle) -> usize {
        usize::MAX
    }

    fn ngram_gather(&mut self, table: WeightId, ids: ActId, out: ActId, n: usize) {
        let dims = self.dims.clone();
        let nh = dims.ngram_heads;
        let hd = dims.ngram_head_dim;
        let idv = self.tu(ids)[..n * nh].to_vec();
        let w = self.w(table).clone();
        let mut res = vec![0f32; n * nh * hd];
        res.par_chunks_mut(nh * hd).enumerate().for_each(|(t, dst)| {
            let mut rowbuf = vec![0f32; hd];
            for hh in 0..nh {
                let row = idv[t * nh + hh] as usize;
                dequant_row_range(w.quant, &w.blob, w.rows, w.cols, row, row + 1, &mut rowbuf);
                dst[hh * hd..(hh + 1) * hd].copy_from_slice(&rowbuf);
            }
        });
        self.tf_mut(out)[..n * nh * hd].copy_from_slice(&res);
    }

    fn gate_dot(&mut self, a: ActId, b: ActId, out: ActId, n: usize, hc: usize, h: usize) {
        let av = self.tf(a)[..n * hc * h].to_vec();
        let bv = self.tf(b)[..n * hc * h].to_vec();
        let dst = self.tf_mut(out);
        let scale = 1.0 / (h as f32).sqrt();
        dst[..n * hc].par_chunks_mut(hc).enumerate().for_each(|(t, d)| {
            for s in 0..hc {
                let base = t * hc * h + s * h;
                let mut acc = 0f32;
                for c in 0..h {
                    acc += av[base + c] * bv[base + c];
                }
                d[s] = acc * scale;
            }
        });
    }

    fn topk_logits(&mut self, logits: ActId, vals: ActId, ids: ActId, n: usize, vocab: usize, k: usize) {
        let lv = self.tf(logits)[..n * vocab].to_vec();
        let mut vout = vec![0f32; n * k];
        let mut iout = vec![0u32; n * k];
        vout.par_chunks_mut(k)
            .zip(iout.par_chunks_mut(k))
            .zip(lv.par_chunks(vocab))
            .for_each(|((vd, id), row)| {
                let mut heap: BinaryHeap<HeapItem> = BinaryHeap::with_capacity(k + 1);
                for (i, &v) in row.iter().enumerate() {
                    if heap.len() < k {
                        heap.push(HeapItem(v, i as u32));
                    } else if let Some(mut top) = heap.peek_mut() {
                        if v > top.0 || (v == top.0 && (i as u32) < top.1) {
                            *top = HeapItem(v, i as u32);
                        }
                    }
                }
                let mut items: Vec<HeapItem> = heap.into_vec();
                items.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for j in 0..k {
                    if let Some(it) = items.get(j) {
                        vd[j] = it.0;
                        id[j] = it.1;
                    }
                }
            });
        self.tf_mut(vals)[..n * k].copy_from_slice(&vout);
        self.tu_mut(ids)[..n * k].copy_from_slice(&iout);
    }
}

#[inline]
fn dst_prepare(outv: &mut [u32], t: usize, nsets: usize, w: usize, v: u32) {
    outv[t * nsets + w] = v;
}
