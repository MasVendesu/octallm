# Architecture

This document describes how the Qwen4-MoE text tower is mapped onto the engine, and
where the reference implementation lives.

Reference: `transformers` `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`
(`Qwen4MoeTextModel`). The engine is a 1:1 translation of that graph; numerical
parity is enforced by tests (see `docs/VALIDATION.md`).

## Checkpoint geometry (OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)

| | |
|---|---|
| layers | 40 (30 × `linear_attention`, 10 × `indexed_attention`) |
| hidden / heads | 2048 / 16 q heads × 256, 2 KV heads (GQA 8) |
| hyper-connections | 4 residual streams, low-rank mixer 256 |
| Gated DeltaNet | 16 k heads × 128, 32 v heads × 128, conv kernel 4 |
| MoE | 256 experts, top-8, expert FFN 512, shared expert 512 |
| QSA indexer | 4 heads × 128, 1 KV head, budget 2048 tokens, compress ratio 4 |
| PLE n-gram table | 160 003 584 rows × 128 (≈41 GiB bf16), one layer (layer index 1) |
| vocab | 248 320, bf16, RoPE partial 0.25 (64 dims) |
| total / active | 55.96 B / ≈3.1 B per token |

## One decoder layer

```
hyper (4 × 2048)
  ├─ (+ PLE on layer 1: n-gram gather → key/value → gate → dilated conv)
  ├─ hc_norm → hc_mix ────────────▶ x ──▶ [ GatedDeltaNet | QSA attention ] ─┐
  └─ hc_inject(weights)  ◀───────────────────────────────────────────────────┘
  ├─ hc_norm → hc_mix ────────────▶ x ──▶ [ router → 8 experts + shared ] ───┐
  └─ hc_inject(weights)  ◀───────────────────────────────────────────────────┘
```

* **Hyper-connections** (`Qwen4MoeTextGatedResidual`): the residual stream is 4
  copies; a low-rank, sigmoid-gated mixer produces the block input and per-stream
  injection weights (`2·sigmoid(...)`). Implemented as `hc_mix` / `hc_inject_weights`
  / `hc_inject` / `hc_broadcast` in `src/cuda/kernels/all.cu`.
* **Gated DeltaNet**: depthwise causal conv (k=4, SiLU) over the fused q|k|v
  projection, `beta = sigmoid(b)`, `g = -exp(A_log)·softplus(a+dt_bias)`, then the
  recurrent delta rule with an fp32 `(32,128,128)` state per sequence. Decode and
  prefill use the same recurrent kernel (the reference's chunked algorithm is
  mathematically identical; the recurrent form was validated against it to 1e-12).
* **QSA attention**: `q_proj` emits q and a per-head gate interleaved
  (`[head][2·head_dim]`), q/k get per-head RMSNorm + partial RoPE, then a learned
  indexer scores *compressed key blocks* (mean-pooled groups of 4, then k-norm +
  group-start RoPE) and selects the top `budget/4 = 512` groups per query
  (= 2048 tokens) plus the unfinished tail group. Attention then runs over those
  ≤2051 KV slots only, so long-context decode cost is bounded.
* **MoE**: router softmax (fp32) → top-8 → renormalise; assignments are
  counting-sorted by expert on device, then `gate_up` and `down` matvecs run
  grouped per expert; the shared expert is a dense FFN with a sigmoid gate.
* **PLE** (Per-Layer Embedding, on layer 1 only): 16 hashed n-gram heads
  (8 bigram heads + 8 trigram heads, splitmix64/prime hashing identical to the
  reference) gather rows from a 160 M-row table; a gated projection injects the
  result into all 4 hyper streams, followed by a dilated depthwise conv
  (k=4, dilation=3).

## Backends

The model graph (`crates/octallm-engine/src/model.rs`) is written against the
`Backend` trait, so **the identical graph runs on CPU and CUDA**:

* `CpuBackend` — f32, plain Rust + rayon loops, direct translation of the reference.
  Used as the numerical oracle and as a fallback for machines without a GPU.
* `CudaBackend` — bf16 activations, int4/int8/bf16 weights, PTX kernels
  (`crates/octallm-engine/src/cuda/kernels/all.cu`), loaded through the CUDA
  *driver* API (`libcuda.so.1`) which is resolved at runtime. Pre-compiled PTX for
  sm_86 / sm_90 / sm_120 is embedded in the binary; NVRTC is only a fallback.

Activation buffers are allocated once for `max_batch_tokens` and reused for every
step (no allocation on the token path; stable addresses, which is what a future
CUDA-graph capture needs).

## Cache layout

Per sequence slot:

* **KV pages** for the 10 indexed layers:
  `[layer][block][block_size=16][2 kv heads][256]` bf16 → 20 KB per token.
  Pages are allocated from a global pool; `--num-blocks` sizes it.
* **GatedDeltaNet state**: 30 × 32 × 128 × 128 fp32 = 60 MB per sequence.
* **Conv state**: 30 × (8192×3 + 8192×9) bf16.
* **Indexer**: compressed keys (2 MB per layer at 32 K context), a pending group
  tail, and per-layer group counts.
* **Block table** per sequence, used by the attention and indexer-expansion
  kernels.

## Scheduling (continuous batching)

`crates/octallm-engine/src/engine.rs`:

* Each step every active sequence contributes **one contiguous chunk**: one token
  when decoding, up to `--max-prefill-chunk` tokens while prefilling.
* Tokens are laid out sequence-major; the conv/delta-rule/PLE kernels walk each
  sequence's tokens in order, and the indexer pools groups in order.
* Decodes are scheduled first (no starvation), prefills fill the remaining token
  budget; logits are reduced to a top-128 candidate list on device and the host
  finishes sampling.
* Sequences retire on EOS / stop-string / `max_tokens`; KV pages and the slot go
  back to the pool.

## Symbols

| Engine op | Kernel(s) | Reference |
|---|---|---|
| `linear` | `k_gemv_{q4,q8,bf16w,f32w}[_f32out]` | `nn.Linear` |
| `rmsnorm` | `k_rmsnorm_grouped` | `Qwen4MoeTextRMSNorm` (`(1+w)` convention) |
| `rmsnorm_gated` | `k_rmsnorm_gated` | `Qwen4MoeTextRMSNormGated` (`output_gate_type=sigmoid`) |
| `conv1d_silu` | `k_conv1d_silu` | `causal_conv1d_fn` |
| `deltanet` | `k_deltanet` | `torch_recurrent_gated_delta_rule` |
| `qkv_norm_rope` | `k_qkv_norm_rope` | q/k norms + `apply_rotary_pos_emb` |
| `indexer_update/select` | `k_indexer_q`, `k_indexer_pool`, `k_indexer_scores`, `k_topk_chunk`, `k_indexer_expand` | `Qwen4MoeTextQSAIndexer` |
| `attention` | `k_attention` | `eager_attention_forward` + `build_selection_mask` |
| `moe_router` | `k_moe_router_*` | `Qwen4MoeTextTopKRouter` |
| `moe_experts` | `k_moe_setup`, `k_moe_gate_up_*`, `k_moe_down_*`, `k_moe_combine` | `Qwen4MoeTextExperts` |
| `shared_expert` | gemv + `k_silu_mul` + `k_shared_gate` + `k_scale_rows` | `Qwen4MoeTextSparseMoeBlock` |
| `ngram_gather` / host table | `k_ngram_gather` | `Qwen4MoeTextNGramEmbedding` |
| `hc_*` | `k_hc_mix_*`, `k_hc_inject*` | `Qwen4MoeTextGatedResidual` |

## Regenerating the PTX

The embedded PTX must be regenerated after any change to `all.cu`:

```bash
# needs a libnvrtc (the pip wheel nvidia-cuda-nvrtc-cu12 works)
tools/gen-ptx.sh /path/to/libnvrtc.so.12
```

The script compiles `all.cu` for `compute_86`, `compute_90` and `compute_120` and
installs the `.ptx` files next to the source. PTX is forward-compatible, so
`compute_120` PTX runs on Blackwell and `compute_90` on Hopper.
