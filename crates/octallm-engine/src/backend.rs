//! Backend abstraction: every numerical primitive the Qwen4-MoE graph needs.
//!
//! Design notes
//! ------------
//! * Tensors are opaque handles into a backend-owned arena. The graph code
//!   (`model.rs`) allocates every activation buffer once at load time and re-uses
//!   them for every step, so there are zero allocations on the token path and the
//!   device addresses are stable (a requirement for CUDA-graph capture).
//! * All activations are 2-D `(rows, cols)` where `rows` is the number of tokens
//!   currently in the batch (`n`) and `cols` is the feature dimension. Ops take
//!   `n` explicitly and only touch the first `n` rows.
//! * Per-sequence state (KV pages, GatedDeltaNet recurrent state, conv state,
//!   indexer compressed keys) is owned by the backend and addressed by the
//!   `CacheHandle` plus per-token slot metadata.
//! * Weights are immutable and stored in the quantized [`Quant`] formats of
//!   `octallm-core`, identical for both backends, so a device cache file is
//!   portable between CPU and GPU.

use octallm_core::quant::Quant;
pub use octallm_core::sampling::SampleParams;

pub type ActId = u32;
pub type WeightId = u32;
pub type CacheHandle = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::BF16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
}

impl Shape {
    pub const fn new(rows: usize, cols: usize) -> Self {
        Shape { rows, cols }
    }
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheLayerLayout {
    Linear,
    Indexed,
}

/// Static model dimensions every op needs. Passed to the backend once at load
/// time so individual ops stay short.
#[derive(Debug, Clone)]
pub struct ModelDims {
    pub nmax: usize,
    pub max_seq_len: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub inv_freq: Vec<f32>,
    pub rms_eps: f32,

    pub hc_count: usize,
    pub hc_hidden: usize,
    pub hc_lowrank: usize,

    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub norm_topk_prob: bool,

    pub la_num_k_heads: usize,
    pub la_num_v_heads: usize,
    pub la_key_head_dim: usize,
    pub la_value_head_dim: usize,
    pub la_conv_dim: usize,
    pub conv_kernel_dim: usize,
    /// output gate activation of the gated RMSNorm (`output_gate_type == "sigmoid"`)
    pub la_gate_sigmoid: bool,

    pub ple_short_conv_state_len: usize,
    pub ngram_context_len: usize,
    pub ple_embed_dim: usize,
    pub ngram_heads: usize,
    pub ngram_head_dim: usize,

    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
    /// max compressed groups a single sequence can hold
    pub indexer_groups_max: usize,
}

impl ModelDims {
    pub fn la_key_dim(&self) -> usize {
        self.la_num_k_heads * self.la_key_head_dim
    }
    pub fn la_value_dim(&self) -> usize {
        self.la_num_v_heads * self.la_value_head_dim
    }
    pub fn kv_row_len(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
    pub fn idx_hd(&self) -> usize {
        self.indexer_kv_heads * self.indexer_head_dim
    }
    pub fn indexer_nsets(&self) -> usize {
        self.indexer_budget + self.indexer_compress_ratio - 1
    }
    pub fn indexer_group_budget(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio
    }
    /// Number of tokens that always fit the "select everything" case.
    pub fn dense_attn_limit(&self) -> usize {
        // The QSA indexer path is not numerically validated yet, so by default every
        // context goes through dense attention (still fast up to ~32k tokens).
        // `OCTALLM_DENSE_LIMIT=<tokens>` re-enables the indexer above that length.
        if let Ok(v) = std::env::var("OCTALLM_DENSE_LIMIT") {
            if let Ok(n) = v.parse::<usize>() {
                return n;
            }
        }
        self.max_seq_len.max(self.indexer_group_budget() * self.indexer_compress_ratio)
    }
}

/// Cache geometry, computed from the model config.
#[derive(Debug, Clone)]
pub struct CacheLayout {
    pub num_slots: usize,
    pub block_size: usize,
    pub num_blocks: usize,
    pub max_seq_len: usize,
    pub layers: Vec<CacheLayerLayout>,

    pub hidden_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub inv_freq: Vec<f32>,

    pub la_num_v_heads: usize,
    pub la_num_k_heads: usize,
    pub la_key_head_dim: usize,
    pub la_value_head_dim: usize,
    pub la_conv_dim: usize,
    pub conv_kernel_dim: usize,
    /// output gate activation of the gated RMSNorm (`output_gate_type == "sigmoid"`)
    pub la_gate_sigmoid: bool,

    pub hc_count: usize,
    pub hc_hidden: usize,

    pub ple_short_conv_state_len: usize,
    pub ngram_context_len: usize,

    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    /// max compressed groups a single sequence can hold
    pub indexer_groups_max: usize,

    pub dtype: DType,
    pub kv_dtype: DType,
    pub state_dtype: DType,
    /// KV / indexer-key precision (bf16, int8 or int4)
    pub kv_quant: octallm_core::quant::Quant,
    /// int8/int4 KV cache (derived from `kv_quant`)
    pub kv_i8: bool,
    pub kv_i4: bool,
    /// indexer compressed-key precision: 0 = bf16, 8 = int8, 4 = int4
    pub idx_bits: u8,
    /// keep the KV page pool in pinned host memory (mapped, zero-copy over PCIe)
    pub kv_in_ram: bool,
}

impl CacheLayout {
    pub fn kv_row_len(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
    pub fn idx_hd(&self) -> usize {
        self.indexer_kv_heads * self.indexer_head_dim
    }
    pub fn num_indexed(&self) -> usize {
        self.layers.iter().filter(|l| **l == CacheLayerLayout::Indexed).count()
    }
    pub fn indexed_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers
            .iter()
            .enumerate()
            .filter(|(_, l)| **l == CacheLayerLayout::Indexed)
            .map(|(i, _)| i)
    }
    /// Index of `layer` among the indexed layers.
    pub fn indexed_ordinal(&self, layer: usize) -> Option<usize> {
        let mut k = 0;
        for (i, l) in self.layers.iter().enumerate() {
            if *l == CacheLayerLayout::Indexed {
                if i == layer {
                    return Some(k);
                }
                k += 1;
            }
        }
        None
    }
    pub fn linear_ordinal(&self, layer: usize) -> Option<usize> {
        let mut k = 0;
        for (i, l) in self.layers.iter().enumerate() {
            if *l == CacheLayerLayout::Linear {
                if i == layer {
                    return Some(k);
                }
                k += 1;
            }
        }
        None
    }
    pub fn round_cos_sin(&self, pos: u32) -> (Vec<f32>, Vec<f32>) {
        let half = self.rotary_dim / 2;
        let mut cos = Vec::with_capacity(half);
        let mut sin = Vec::with_capacity(half);
        for &f in self.inv_freq.iter().take(half) {
            let a = pos as f32 * f;
            cos.push(a.cos());
            sin.push(a.sin());
        }
        (cos, sin)
    }
}

/// Per-token routing metadata for one forward call.
///
/// The scheduler keeps tokens grouped by sequence (sequence-major order), so
/// `seq_of_token` is non-decreasing.
#[derive(Debug, Clone, Default)]
pub struct TokenMeta {
    pub seq_of_token: Vec<u32>,
    pub pos_of_token: Vec<u32>,
    /// physical KV slot for this token (block * block_size + offset)
    pub slot_of_token: Vec<u32>,
    /// number of visible KV entries for this token (position + 1)
    pub kv_len_of_token: Vec<u32>,
    /// number of tokens per sequence, in slot order (for kernels that scan)
    pub tokens_per_seq: Vec<u32>,
}

impl TokenMeta {
    pub fn len(&self) -> usize {
        self.seq_of_token.len()
    }
    pub fn is_empty(&self) -> bool {
        self.seq_of_token.is_empty()
    }
    pub fn clear(&mut self) {
        self.seq_of_token.clear();
        self.pos_of_token.clear();
        self.slot_of_token.clear();
        self.kv_len_of_token.clear();
        self.tokens_per_seq.clear();
    }
}

/// Number of logits candidates fetched to the host for the sampler.
pub const TOPK_CANDIDATES: usize = 128;

pub trait Backend: Send {
    fn name(&self) -> &'static str;
    fn dtype(&self) -> DType;
    /// Set model dimensions once, before any weight or op is used.
    fn configure(&mut self, dims: &ModelDims);
    fn dims(&self) -> &ModelDims;

    // ---------------- activations ----------------
    fn alloc(&mut self, shape: Shape) -> ActId;
    fn alloc_u32(&mut self, len: usize) -> ActId;
    /// Allocate an fp32 activation (logits, routing weights, gates).
    fn alloc_f32(&mut self, len: usize) -> ActId;
    fn upload_f32(&mut self, id: ActId, data: &[f32]);
    fn upload_bf16(&mut self, id: ActId, data: &[u16]);
    fn upload_u32(&mut self, id: ActId, data: &[u32]);
    fn download_f32(&self, id: ActId, len: usize) -> Vec<f32>;
    fn download_u32(&self, id: ActId, len: usize) -> Vec<u32>;

    // ---------------- weights ----------------
    fn weight(&mut self, rows: usize, cols: usize, quant: Quant) -> WeightId;
    fn weight_upload(&mut self, id: WeightId, blob: &[u8]);
    /// Write `data` at `byte_off` inside the weight blob (used to assemble the
    /// sharded n-gram table without materialising a second copy).
    fn weight_upload_range(&mut self, id: WeightId, byte_off: usize, data: &[u8]);

    // ---------------- per-sequence cache ----------------
    fn create_cache(&mut self, layout: &CacheLayout) -> CacheHandle;
    fn cache_reset(&mut self, h: CacheHandle);
    /// Make sure sequence `slot` can hold `n_tokens` positions; returns nothing.
    fn cache_reserve(&mut self, h: CacheHandle, slot: usize, n_tokens: usize);
    fn cache_release(&mut self, h: CacheHandle, slot: usize);
    /// Physical KV slots for `positions [start_pos, start_pos+n)` of sequence `slot`,
    /// allocating pages as needed. Errors when the block pool is exhausted.
    fn slot_map(&mut self, h: CacheHandle, slot: usize, start_pos: usize, n: usize) -> anyhow::Result<Vec<u32>>;
    /// Remaining free KV pages.
    fn blocks_free(&self, h: CacheHandle) -> usize;
    fn set_token_meta(&mut self, h: CacheHandle, meta: &TokenMeta);

    // ---------------- gather ----------------
    fn embed_gather(&mut self, table: WeightId, ids: ActId, out: ActId, n: usize);
    fn gather_rows(&mut self, x: ActId, rows: ActId, out: ActId, n_out: usize, cols: usize);
    /// `out[n, ple_embed_dim]` = concatenation over the 16 n-gram heads of
    /// `table[ids[t, head], :]` (device-side gather for the PLE table).
    fn ngram_gather(&mut self, table: WeightId, ids: ActId, out: ActId, n: usize);

    // ---------------- linear algebra ----------------
    fn linear(&mut self, w: WeightId, x: ActId, out: ActId, n: usize);
    /// Like [`Backend::linear`] but writes f32 (the lm_head logits buffer is f32;
    /// writing bf16 into it makes the sampler read garbage).
    fn linear_f32(&mut self, w: WeightId, x: ActId, out: ActId, n: usize) {
        self.linear(w, x, out, n);
    }
    /// `out (n, inter) = silu(gate) * up` where `w` is `(2*inter, in)`.
    fn linear_silu_mul(&mut self, w: WeightId, x: ActId, out: ActId, n: usize);
    /// `out = x @ W^T + res`
    fn linear_add(&mut self, w: WeightId, x: ActId, res: ActId, out: ActId, n: usize);
    fn copy(&mut self, x: ActId, out: ActId, n: usize, cols: usize);

    // ---------------- elementwise ----------------
    fn silu(&mut self, x: ActId, out: ActId, n_elems: usize);
    fn sigmoid(&mut self, x: ActId, out: ActId, n_elems: usize);
    fn mul(&mut self, a: ActId, b: ActId, out: ActId, n_elems: usize);
    fn add(&mut self, a: ActId, b: ActId, out: ActId, n_elems: usize);
    fn add_scaled(&mut self, out: ActId, a: ActId, scale: f32, n_elems: usize);

    // ---------------- normalization ----------------
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm(
        &mut self,
        x: ActId,
        w: WeightId,
        out: ActId,
        n: usize,
        group_size: usize,
        eps: f32,
        unit_offset: bool,
    );
    fn rmsnorm_rows(&mut self, x: ActId, w: WeightId, out: ActId, n_rows: usize, d: usize, eps: f32);
    /// Gated RMSNorm: `norm(x) * w * act(z)` where `act` is sigmoid when
    /// `gate_sigmoid` is set, else SiLU.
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
    );
    /// `gate' = sign(g)*sqrt(|g|)`; `out[n, hc*h][s*h+c] = sigmoid(gate'[n,s]) * value[n,c]`
    fn gate_broadcast_mul(&mut self, gate: ActId, value: ActId, out: ActId, n: usize, hc: usize, h: usize);
    /// `out[n, hc][t,s] = sum_c a[t, s*h+c] * b[t, s*h+c] / sqrt(h)`
    fn gate_dot(&mut self, a: ActId, b: ActId, out: ActId, n: usize, hc: usize, h: usize);

    // ---------------- hyper connections ----------------
    fn hc_mix(&mut self, normed: ActId, down: WeightId, up: WeightId, out: ActId, n: usize);
    fn hc_inject_weights(&mut self, normed: ActId, w: WeightId, out: ActId, n: usize);
    fn hc_inject(&mut self, hyper: ActId, val: ActId, inj: ActId, n: usize);
    fn hc_broadcast(&mut self, x: ActId, hyper: ActId, n: usize);

    // ---------------- convolutions ----------------
    /// Causal depthwise conv1d + SiLU with per-sequence state update.
    /// `state_idx` selects the state buffer inside the layer's cache entry.
    #[allow(clippy::too_many_arguments)]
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
    );

    // ---------------- gated delta net ----------------
    #[allow(clippy::too_many_arguments)]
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
    );

    // ---------------- attention (indexed layers) ----------------
    /// q/k/v projections + per-head RMSNorm + partial RoPE, and it updates the
    /// indexer tail/compressed-key buffers.
    #[allow(clippy::too_many_arguments)]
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
    );
    /// Writes new k/v rows into the paged KV cache using `TokenMeta.slot`.
    fn kv_append(&mut self, h: CacheHandle, layer: usize, k: ActId, v: ActId, n: usize);

    /// Indexer part 1: project, normalise, rope the indexer queries and maintain
    /// the compressed-key stream. Writes `q_idx (n, indexer_n_heads*idx_hd)`.
    #[allow(clippy::too_many_arguments)]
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
    );
    /// Indexer part 2: score compressed groups, top-k select, expand to KV slots.
    /// Writes `(n, nsets)` u32 entries, `u32::MAX` for unused slots.
    fn indexer_select(
        &mut self,
        h: CacheHandle,
        layer: usize,
        q_idx: ActId,
        idx_out: ActId,
        nsets: usize,
        n: usize,
    );

    /// Attention over the paged KV cache. When `use_index` is true the `indices
    /// (n, nsets)` tensor selects the KV slots; otherwise each token attends
    /// causally to positions `0..kv_len`.
    #[allow(clippy::too_many_arguments)]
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
    );

    // ---------------- MoE ----------------
    fn moe_router(&mut self, gate_w: WeightId, x: ActId, idx_out: ActId, w_out: ActId, n: usize);
    #[allow(clippy::too_many_arguments)]
    fn shared_expert(
        &mut self,
        gate_w: WeightId,
        up_w: WeightId,
        down_w: WeightId,
        sg_w: WeightId,
        x: ActId,
        out: ActId,
        n: usize,
    );
    #[allow(clippy::too_many_arguments)]
    fn moe_experts(
        &mut self,
        gate_up_w: WeightId,
        down_w: WeightId,
        x: ActId,
        idx: ActId,
        weights: ActId,
        out: ActId,
        n: usize,
    );

    // ---------------- output ----------------
    fn topk_logits(&mut self, logits: ActId, vals: ActId, ids: ActId, n: usize, vocab: usize, k: usize);

    // ---------------- misc ----------------
    fn sync(&self) {}
    /// Make the device context current on the calling thread (CUDA contexts are
    /// thread-affine; the engine worker runs on its own thread).
    fn attach_thread(&self) {}
    /// Debug checkpoint: with `OCTALLM_SYNC_EACH=1` this synchronises and reports
    /// the failing *phase* (the CUDA error is sticky, so the first checkpoint after
    /// a bad kernel names it).
    fn check(&self, _label: &str) -> anyhow::Result<()> {
        Ok(())
    }
    fn device_memory_used(&self) -> u64 {
        0
    }
    /// Remaining device memory in bytes (0 when unknown, e.g. on CPU).
    fn free_memory(&self) -> u64 {
        0
    }
}
