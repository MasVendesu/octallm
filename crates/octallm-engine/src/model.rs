//! The Qwen4-MoE text-tower graph.
//!
//! This is a 1:1 translation of `Qwen4MoeTextModel.forward` from the HuggingFace
//! reference implementation, expressed with the [`Backend`] primitives so that the
//! exact same graph runs on CPU (reference / tests) and CUDA (production).
//!
//! Layer structure of one decoder layer (per token):
//!
//! ```text
//! hyper (hc streams)  ──(+ PLE on layer 1)──┐
//!   ├── hc_norm → hc_mix ──> block input x ──> [GatedDeltaNet | QSA attention] ──┐
//!   └── hc_inject(weights from x_norm) <─────────────────────────────────────────┘
//!   ├── hc_norm → hc_mix ──> block input x ──> [MoE: router+8 experts+shared] ──┐
//!   └── hc_inject(...) <────────────────────────────────────────────────────────┘
//! ```
//!
//! Every activation buffer is allocated once with room for `nmax` tokens.

use crate::backend::*;
use crate::loader::{HostTable, Weights};
use anyhow::Result;
use octallm_core::config::{LayerKind, TextGeometry};
use octallm_core::quant::Quant;

pub const TOPK_LOGITS: usize = 128;

struct Workspace {
    ids: ActId,
    ngram_ids: ActId,
    x: ActId,
    hyper: ActId,
    normed: ActId,
    mixed: ActId,
    inj: ActId,
    // linear attention
    lin_qkv: ActId,
    lin_z: ActId,
    lin_b: ActId,
    lin_a: ActId,
    la_conv: ActId,
    la_out: ActId,
    la_normed: ActId,
    // indexed attention
    qproj: ActId,
    kproj: ActId,
    vproj: ActId,
    q: ActId,
    qgate: ActId,
    k: ActId,
    v: ActId,
    attn_o: ActId,
    idx_q: ActId,
    idx_sel: ActId,
    // ffn
    shared_y: ActId,
    mlp_out: ActId,
    attn_out: ActId,
    moe_idx: ActId,
    moe_w: ActId,
    // ple
    ple_emb: ActId,
    ple_key: ActId,
    ple_qn: ActId,
    ple_gate: ActId,
    ple_gatev: ActId,
    ple_normed: ActId,
    ple_conv: ActId,
    // output
    x_final: ActId,
    rows_last: ActId,
    hidden_last: ActId,
    logits: ActId,
    topk_v: ActId,
    topk_i: ActId,
}

pub struct Model {
    pub geom: TextGeometry,
    pub dims: ModelDims,
    pub backend: Box<dyn Backend>,
    pub cache: CacheHandle,
    pub w: Weights,
    /// host-side (mmap) n-gram table
    pub ple: Option<HostTable>,
    /// device-resident n-gram table (Q4/Q8 cached builds on big-VRAM GPUs)
    pub ple_weight: Option<WeightId>,
    pub nmax: usize,
    pub num_slots: usize,
    pub nsets: usize,
    ws: Workspace,
    ngram_scratch: Vec<u32>,
    ngram_pairs_scratch: Vec<u32>,
    /// when true, `forward` records the hyper state after every layer
    pub dump_layers: bool,
    pub layer_dumps: Vec<Vec<f32>>,
    pub dump_parts: bool,
    pub parts: Vec<(String, Vec<f32>)>,
    ple_scratch: Vec<u16>,

}

macro_rules! act {
    ($b:expr, $rows:expr, $cols:expr) => {
        $b.alloc(Shape::new($rows, $cols))
    };
}

impl Model {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        geom: TextGeometry,
        mut backend: Box<dyn Backend>,
        dims: ModelDims,
        w: Weights,
        ple: Option<HostTable>,
        ple_weight: Option<WeightId>,
        nmax: usize,
        num_slots: usize,
        cache_layout: CacheLayout,
    ) -> Result<Self> {
        backend.configure(&dims);
        let cache = backend.create_cache(&cache_layout);
        let h = geom.hidden_size;
        let hch = geom.hc_hidden;
        let hc = geom.hc_count;
        let nv = geom.la_num_v_heads;
        let nsets = dims.indexer_nsets();
        let ngram_heads = geom.ngram_heads;
        let ws = Workspace {
            ids: backend.alloc_u32(nmax),
            ngram_ids: backend.alloc_u32(nmax * ngram_heads.max(1)),
            x: act!(backend, nmax, h),
            hyper: act!(backend, nmax, hch),
            normed: act!(backend, nmax, hch),
            mixed: act!(backend, nmax, h),
            inj: backend.alloc_f32(nmax * hc),
            lin_qkv: act!(backend, nmax, geom.la_conv_dim),
            lin_z: act!(backend, nmax, geom.la_value_dim),
            lin_b: act!(backend, nmax, nv),
            lin_a: act!(backend, nmax, nv),
            la_conv: act!(backend, nmax, geom.la_conv_dim),
            la_out: act!(backend, nmax, geom.la_value_dim),
            la_normed: act!(backend, nmax, geom.la_value_dim),
            qproj: act!(backend, nmax, geom.num_q_heads * geom.head_dim * 2),
            kproj: act!(backend, nmax, geom.num_kv_heads * geom.head_dim),
            vproj: act!(backend, nmax, geom.num_kv_heads * geom.head_dim),
            q: act!(backend, nmax, geom.num_q_heads * geom.head_dim),
            qgate: act!(backend, nmax, geom.num_q_heads * geom.head_dim),
            k: act!(backend, nmax, geom.num_kv_heads * geom.head_dim),
            v: act!(backend, nmax, geom.num_kv_heads * geom.head_dim),
            attn_o: act!(backend, nmax, geom.num_q_heads * geom.head_dim),
            idx_q: act!(backend, nmax, geom.indexer_n_heads * geom.indexer_head_dim),
            idx_sel: backend.alloc_u32(nmax * nsets),
            shared_y: act!(backend, nmax, h),
            mlp_out: act!(backend, nmax, h),
            attn_out: act!(backend, nmax, h),
            moe_idx: backend.alloc_u32(nmax * geom.num_experts_per_tok),
            moe_w: backend.alloc_f32(nmax * geom.num_experts_per_tok),
            ple_emb: act!(backend, nmax, geom.ple_embed_dim),
            ple_key: act!(backend, nmax, hch),
            ple_qn: act!(backend, nmax, hch),
            ple_gate: backend.alloc_f32(nmax * hc),
            ple_gatev: act!(backend, nmax, hch),
            ple_normed: act!(backend, nmax, hch),
            ple_conv: act!(backend, nmax, hch),
            x_final: act!(backend, nmax, h),
            rows_last: backend.alloc_u32(num_slots),
            hidden_last: act!(backend, num_slots, h),
            logits: backend.alloc_f32(num_slots * geom.vocab_size),
            topk_v: backend.alloc_f32(num_slots * TOPK_LOGITS),
            topk_i: backend.alloc_u32(num_slots * TOPK_LOGITS),
        };
        Ok(Model {
            geom,
            dims,
            backend,
            cache,
            w,
            ple,
            ple_weight,
            nmax,
            num_slots,
            nsets,
            ws,
            ngram_scratch: Vec::new(),
            ngram_pairs_scratch: Vec::new(),
            dump_layers: std::env::var_os("OCTALLM_DUMP_LAYERS").is_some(),
            layer_dumps: Vec::new(),
            dump_parts: std::env::var_os("OCTALLM_DUMP_PARTS").is_some(),
            parts: Vec::new(),
            ple_scratch: Vec::new(),
        })
    }

    fn dump_stage(&self, name: &str, id: ActId, len: usize) {
        if let Some(dir) = std::env::var_os("OCTALLM_DUMP_PARTS") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            for (name, vals) in self.parts.iter() {
                let mut buf = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                let _ = std::fs::write(dir.join(format!("{name}.f32")), buf);
            }
            tracing::info!("wrote {} part dumps to {}", self.parts.len(), dir.display());
        }
        if let Some(dir) = std::env::var_os("OCTALLM_DUMP_LAYERS") {
            let v = self.backend.download_f32(id, len);
            let mut buf = Vec::with_capacity(v.len() * 4);
            for x in &v {
                buf.extend_from_slice(&x.to_le_bytes());
            }
            let _ = std::fs::write(std::path::PathBuf::from(dir).join(format!("{name}.f32")), buf);
        }
    }

    fn dump(&mut self, name: &str, id: ActId, len: usize) {
        if self.dump_parts {
            let v = self.backend.download_f32(id, len);
            self.parts.push((name.to_string(), v));
        }
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// One forward pass over a batch of tokens (sequence-major order).
    ///
    /// * `tokens`  – token ids, `n = meta.len()`
    /// * `pairs`   – `(prev2, prev1)` for every token, EOS-clamped
    /// * `last_rows` – index of the last token of each sequence inside `tokens`
    pub fn forward(
        &mut self,
        meta: &TokenMeta,
        tokens: &[u32],
        pairs: &[(u32, u32)],
        last_rows: &[u32],
    ) -> Result<()> {
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        assert!(n <= self.nmax, "batch of {n} tokens exceeds nmax {}", self.nmax);
        let nseq = last_rows.len();
        let g = self.geom.clone();
        let h = g.hidden_size;
        let hch = g.hc_hidden;
        let hc = g.hc_count;

        self.backend.set_token_meta(self.cache, meta);
        self.backend.upload_u32(self.ws.ids, tokens);

        // ---- PLE n-gram ids (host-side hashing, then a sparse mmap gather) ----
        let has_ple = !g.ple_layers.is_empty();
        if has_ple {
            let mut ids = std::mem::take(&mut self.ngram_scratch);
            crate::loader::compute_ngram_ids(&g, pairs, tokens, &mut ids);
            if std::env::var_os("OCTALLM_DEBUG_NGRAM").is_some() {
                tracing::info!("ngram ids[0..16]: {:?}", &ids[..16.min(ids.len())]);
            }
            self.backend.upload_u32(self.ws.ngram_ids, &ids);
            self.ngram_pairs_scratch = ids;
        }

        // ---- embeddings + hyper-connection initialisation ----
        self.backend.embed_gather(self.w.embed, self.ws.ids, self.ws.x, n);
        self.dump("emb", self.ws.x, n * h);
        if std::env::var_os("OCTALLM_DEBUG_STATS").is_some() {
            let v = self.backend.download_f32(self.ws.x, n * h);
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / v.len() as f32;
            tracing::info!(
                "embed stats: first8={:?} mean={mean:.5} std={:.5}",
                &v[..8.min(v.len())],
                var.sqrt()
            );
        }
        self.backend.hc_broadcast(self.ws.x, self.ws.hyper, n);

        let use_index = meta
            .kv_len_of_token
            .iter()
            .any(|&l| l as usize > self.dims.dense_attn_limit());

        let layers = std::mem::take(&mut self.w.layers);
        for (layer, lw) in layers.iter().enumerate() {
            // ---------- PLE (only on the configured layer) ----------
            let ple_enabled = std::env::var_os("OCTALLM_NO_PLE").is_none();
            if let (true, Some(plew)) = (ple_enabled, lw.ple.as_ref()) {
                if let Some(table) = self.ple_weight {
                    self.backend.ngram_gather(table, self.ws.ngram_ids, self.ws.ple_emb, n);
                } else if let Some(table) = &self.ple {
                    let mut gathered = std::mem::take(&mut self.ple_scratch);
                    gathered.resize(n * g.ple_embed_dim, 0);
                    table.gather_bf16(&self.ngram_pairs_scratch, &mut gathered);
                    self.backend.upload_bf16(self.ws.ple_emb, &gathered);
                    self.ple_scratch = gathered;
                } else {
                    anyhow::bail!("PLE weights present but no n-gram table loaded");
                }

                if layer == 1 {
                    self.dump("l1.ple_emb", self.ws.ple_emb, n * g.ple_embed_dim);
                }
                self.backend.linear(plew.key_proj, self.ws.ple_emb, self.ws.ple_key, n);
        self.backend.check("ple.key_proj")?;
                if layer == 1 {
                    self.dump("l1.ple_key_proj", self.ws.ple_key, n * hch);
                }
                self.backend.rmsnorm(
                    self.ws.ple_key,
                    plew.norm_key,
                    self.ws.ple_qn,
                    n,
                    h,
                    g.rms_norm_eps,
                    true,
                );
                // query side normalisation is over the *mixed* hyper state
                self.backend.rmsnorm(
                    self.ws.hyper,
                    plew.norm_query,
                    self.ws.ple_gatev,
                    n,
                    h,
                    g.rms_norm_eps,
                    true,
                );
                if layer == 1 {
                    self.dump("l1.ple_norm_key", self.ws.ple_qn, n * hch);
                    self.dump("l1.ple_norm_query", self.ws.ple_gatev, n * hch);
                }
                self.backend.gate_dot(self.ws.ple_qn, self.ws.ple_gatev, self.ws.ple_gate, n, hc, h);
                self.backend.linear(plew.value_proj, self.ws.ple_emb, self.ws.x, n);
        self.backend.check("ple.value_proj")?;
                if layer == 1 {
                    self.dump("l1.ple_value_proj", self.ws.x, n * h);
                }
                self.backend
                    .gate_broadcast_mul(self.ws.ple_gate, self.ws.x, self.ws.ple_gatev, n, hc, h);
                self.backend.rmsnorm(
                    self.ws.ple_gatev,
                    plew.norm_conv,
                    self.ws.ple_normed,
                    n,
                    h,
                    g.rms_norm_eps,
                    true,
                );
                if layer == 1 {
                    self.dump("l1.ple_norm_conv", self.ws.ple_normed, n * hch);
                }
                self.backend.conv1d_silu(
                    self.cache,
                    layer,
                    1,
                    self.ws.ple_normed,
                    plew.conv1d,
                    self.ws.ple_conv,
                    n,
                    hch,
                    g.ngram_size,
                );
                self.backend.add(self.ws.ple_gatev, self.ws.ple_conv, self.ws.ple_conv, n * hch);
                if layer == 1 {
                    self.dump("l1.ple_out", self.ws.ple_conv, n * hch);
                }
                self.backend.add(self.ws.hyper, self.ws.ple_conv, self.ws.hyper, n * hch);
        self.backend.check("ple.block_end")?;
            }

            // ---------- attention branch ----------
            self.backend
                .rmsnorm(self.ws.hyper, lw.attn_norm, self.ws.normed, n, h, g.rms_norm_eps, true);
            self.backend.hc_mix(self.ws.normed, lw.attn_down, lw.attn_up, self.ws.mixed, n);
            self.backend.hc_inject_weights(self.ws.normed, lw.attn_inject, self.ws.inj, n);
        self.backend.check("attn.hc_end")?;
            if layer == 0 {
                self.dump("attn_hc.0", self.ws.mixed, n * h);
                self.dump("attn_hc.1", self.ws.hyper, n * hch);
                self.dump("attn_hc.2", self.ws.inj, n * hc);
            }

            if lw.kind == LayerKind::Linear {
                self.backend.linear(lw.in_qkv, self.ws.mixed, self.ws.lin_qkv, n);
                self.backend.linear(lw.in_z, self.ws.mixed, self.ws.lin_z, n);
                self.backend.linear(lw.in_b, self.ws.mixed, self.ws.lin_b, n);
                self.backend.linear(lw.in_a, self.ws.mixed, self.ws.lin_a, n);
        self.backend.check("la.in_proj_end")?;
                if layer == 0 {
                    self.dump("in_qkv", self.ws.lin_qkv, n * g.la_conv_dim);
                    self.dump("in_z", self.ws.lin_z, n * g.la_value_dim);
                    self.dump("in_b", self.ws.lin_b, n * g.la_num_v_heads);
                    self.dump("in_a", self.ws.lin_a, n * g.la_num_v_heads);
                }
                self.backend.conv1d_silu(
                    self.cache,
                    layer,
                    0,
                    self.ws.lin_qkv,
                    lw.conv1d,
                    self.ws.la_conv,
                    n,
                    g.la_conv_dim,
                    1,
                );
                self.backend.deltanet(
                    self.cache,
                    layer,
                    self.ws.la_conv,
                    self.ws.lin_b,
                    self.ws.lin_a,
                    lw.a_log,
                    lw.dt_bias,
                    self.ws.la_out,
                    n,
                );
                self.backend.rmsnorm_gated(
                    self.ws.la_out,
                    self.ws.lin_z,
                    lw.la_norm,
                    self.ws.la_normed,
                    n * g.la_num_v_heads,
                    g.la_value_head_dim,
                    g.rms_norm_eps,
                    g.la_output_gate_sigmoid,
                );
                if layer == 0 {
                    self.dump("la_out", self.ws.la_out, n * g.la_value_dim);
                    self.dump("la_conv", self.ws.la_conv, n * g.la_conv_dim);
                    self.dump("la_norm", self.ws.la_normed, n * g.la_value_dim);
                }
                self.backend.linear(lw.out_proj, self.ws.la_normed, self.ws.attn_out, n);
        self.backend.check("la.out_proj_end")?;
                if layer == 0 {
                    self.dump("out_proj", self.ws.attn_out, n * h);
                }
            } else {
                self.backend.linear(lw.q_proj, self.ws.mixed, self.ws.qproj, n);
                self.backend.linear(lw.k_proj, self.ws.mixed, self.ws.kproj, n);
                self.backend.check("attn.k_proj")?;
                self.backend.linear(lw.v_proj, self.ws.mixed, self.ws.vproj, n);
                self.backend.qkv_norm_rope(
                    self.cache,
                    layer,
                    self.ws.qproj,
                    self.ws.kproj,
                    self.ws.vproj,
                    lw.q_norm,
                    lw.k_norm,
                    self.ws.q,
                    self.ws.qgate,
                    self.ws.k,
                    self.ws.v,
                    n,
                );
                self.backend.kv_append(self.cache, layer, self.ws.k, self.ws.v, n);
                self.backend.check("attn.kv_append")?;
                self.backend.indexer_update(
                    self.cache,
                    layer,
                    self.ws.mixed,
                    lw.indexer_qk,
                    lw.indexer_q_norm,
                    lw.indexer_k_norm,
                    self.ws.idx_q,
                    n,
                );
                if use_index {
                    self.backend.indexer_select(
                        self.cache,
                        layer,
                        self.ws.idx_q,
                        self.ws.idx_sel,
                        self.nsets,
                        n,
                    );
                }
                self.backend.attention(
                    self.cache,
                    layer,
                    self.ws.q,
                    self.ws.attn_o,
                    self.ws.idx_sel,
                    use_index,
                    self.nsets,
                    n,
                );
                // gate the attention output, then the output projection
                let nq_hd = g.num_q_heads * g.head_dim;
                self.backend.mul(self.ws.attn_o, self.ws.qgate, self.ws.attn_o, n * nq_hd);
                self.backend.linear(lw.o_proj, self.ws.attn_o, self.ws.attn_out, n);
            }
            self.backend.hc_inject(self.ws.hyper, self.ws.attn_out, self.ws.inj, n);

            // ---------- MoE branch ----------
            self.backend
                .rmsnorm(self.ws.hyper, lw.mlp_norm, self.ws.normed, n, h, g.rms_norm_eps, true);
            self.backend.hc_mix(self.ws.normed, lw.mlp_down, lw.mlp_up, self.ws.mixed, n);
            self.backend.hc_inject_weights(self.ws.normed, lw.mlp_inject, self.ws.inj, n);
            if layer == 0 {
                self.dump("mlp_hc.0", self.ws.mixed, n * h);
                self.dump("mlp_hc.1", self.ws.hyper, n * hch);
                self.dump("mlp_hc.2", self.ws.inj, n * hc);
            }
            self.backend.shared_expert(
                lw.shared_gate,
                lw.shared_up,
                lw.shared_down,
                lw.shared_gate_sig,
                self.ws.mixed,
                self.ws.shared_y,
                n,
            );
            if layer == 0 {
                self.dump("shared", self.ws.shared_y, n * h);
            }
            self.backend
                .moe_router(lw.router, self.ws.mixed, self.ws.moe_idx, self.ws.moe_w, n);
                self.backend.check("moe.router")?;
            self.backend.moe_experts(
                lw.experts_gate_up,
                lw.experts_down,
                self.ws.mixed,
                self.ws.moe_idx,
                self.ws.moe_w,
                self.ws.mlp_out,
                n,
            );
            if layer == 0 {
                self.dump("experts", self.ws.mlp_out, n * h);
            }
            self.backend.add(self.ws.shared_y, self.ws.mlp_out, self.ws.mlp_out, n * h);
            self.backend.check("moe.shared+experts")?;
            if layer == 0 {
                self.dump("moe", self.ws.mlp_out, n * h);
            }
            self.backend.hc_inject(self.ws.hyper, self.ws.mlp_out, self.ws.inj, n);
            self.backend.check("moe.hc_inject")?;
            if self.dump_layers {
                let d = self.backend.download_f32(self.ws.hyper, n * hch);
                self.layer_dumps.push(d);
            }
        }

        self.w.layers = layers;
        // ---------- final mixer + lm_head ----------
        self.backend
            .rmsnorm(self.ws.hyper, self.w.mixer_norm, self.ws.normed, n, h, g.rms_norm_eps, true);
        self.backend
            .hc_mix(self.ws.normed, self.w.mixer_down, self.w.mixer_up, self.ws.x_final, n);
        if self.dump_layers {
            let d = self.backend.download_f32(self.ws.x_final, n * h);
            self.layer_dumps.push(d);
        }
        self.dump("mixer", self.ws.x_final, n * h);
        self.backend.check("final.rmsnorm+hmix")?;
        self.backend.upload_u32(self.ws.rows_last, last_rows);
        self.backend.check("final.upload_rows")?;
        self.backend
            .gather_rows(self.ws.x_final, self.ws.rows_last, self.ws.hidden_last, nseq, h);
        self.backend
            .linear_f32(self.w.lm_head, self.ws.hidden_last, self.ws.logits, nseq);
        self.backend.check("final.gather+lm_head")?;
        self.backend.topk_logits(
            self.ws.logits,
            self.ws.topk_v,
            self.ws.topk_i,
            nseq,
            g.vocab_size,
            TOPK_LOGITS,
        );
        self.backend.check("final.topk_logits")?;
        if let Some(dir) = std::env::var_os("OCTALLM_DUMP_PARTS") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            for (name, vals) in self.parts.iter() {
                let mut buf = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                let _ = std::fs::write(dir.join(format!("{name}.f32")), buf);
            }
            tracing::info!("wrote {} part dumps to {}", self.parts.len(), dir.display());
        }
        if let Some(dir) = std::env::var_os("OCTALLM_DUMP_LAYERS") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            for (i, d) in self.layer_dumps.iter().enumerate() {
                let mut buf = Vec::with_capacity(d.len() * 4);
                for v in d {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                let _ = std::fs::write(dir.join(format!("eng_layer{i}.f32")), buf);
            }
            let lgt = self.backend.download_f32(self.ws.logits, nseq * g.vocab_size);
            let mut buf = Vec::with_capacity(lgt.len() * 4);
            for v in &lgt {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(dir.join("eng_logits.f32"), buf);
            tracing::info!("wrote {} layer dumps to {}", self.layer_dumps.len(), dir.display());
        }
        if std::env::var_os("OCTALLM_DEBUG_STATS").is_some() {
            let lg = self.backend.download_f32(self.ws.logits, nseq * g.vocab_size);
            let row = &lg[(nseq - 1) * g.vocab_size..];
            let mut idx: Vec<usize> = (0..row.len()).collect();
            idx.sort_unstable_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap());
            let top: Vec<(u32, f32)> = idx[..5].iter().map(|&i| (i as u32, row[i])).collect();
            tracing::info!("logits stats: top5={top:?} mean={:.4}", row.iter().sum::<f32>() / row.len() as f32);
        }
        Ok(())
    }

    /// Full logits of the rows passed as `last_rows` in the last forward.
    pub fn read_logits(&self, nseq: usize) -> Vec<f32> {
        self.backend.download_f32(self.ws.logits, nseq * self.geom.vocab_size)
    }

    /// Reads the top-k logits produced by the last forward (host copy).
    pub fn read_topk(&self, nseq: usize) -> (Vec<f32>, Vec<u32>) {
        (
            self.backend.download_f32(self.ws.topk_v, nseq * TOPK_LOGITS),
            self.backend.download_u32(self.ws.topk_i, nseq * TOPK_LOGITS),
        )
    }

    pub fn reset_cache(&mut self) {
        self.backend.cache_reset(self.cache);
    }

    pub fn reserve(&mut self, slot: usize, n_tokens: usize) {
        self.backend.cache_reserve(self.cache, slot, n_tokens);
    }

    pub fn release(&mut self, slot: usize) {
        self.backend.cache_release(self.cache, slot);
    }

    /// Debug helper: run one forward and return the top-k logits for the last row.
    pub fn debug_logits(&mut self, meta: &TokenMeta, tokens: &[u32], pairs: &[(u32, u32)], last_rows: &[u32]) -> Result<Vec<f32>> {
        self.forward(meta, tokens, pairs, last_rows)?;
        let (v, _) = self.read_topk(last_rows.len());
        Ok(v)
    }
}

pub fn quant_for_model(default: Quant) -> Quant {
    default
}
