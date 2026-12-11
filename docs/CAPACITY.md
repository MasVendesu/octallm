# Capacity & sizing: long context and high concurrency

This page answers "how big / how many / how fast" for the real checkpoint on one
RTX PRO 6000 (96 GB). All numbers assume the text tower and Q4 weights unless noted.

## Per-token memory (the thing that limits concurrency)

| Component | Bytes per context token | Notes |
|---|---|---|
| KV pages (10 `indexed_attention` layers) | **20 KB** | `10 layers × 2 kv heads × 256 head_dim × 2 B (bf16) × 2 (K+V)` |
| Indexer compressed keys | **0.64 KB** | 1 group / 4 tokens × 128 × 2 B × 10 layers |
| **KV total** | **≈ 20.6 KB/token** | |

The 30 GatedDeltaNet layers are **O(1)**: a fixed `32×128×128` fp32 state per layer
= **62.9 MB per sequence**, independent of context length. That is the architectural
win: only the 10 sparse-attention layers grow with context.

Plus, once per model:
* weights: **28 GB** (Q4, incl. 10.2 GB PLE on device) / **56 GB** (Q8)
* activations + scratch: ≈ 1–1.5 GB (scales with `--max-batch-tokens`)
* per sequence slot: 63 MB DeltaNet state (+ `--max-seq-len / 4 × 1.28 KB` of indexer
  keys per layer once the context is actually that long)

## How much context fits

```
max_context_tokens ≈ (VRAM − weights − activations − 63 MB × slots) / 20.6 KB
```

| Scenario | KV+indexer | Weights Q4 | Total | Fits 96 GB? |
|---|---|---|---|---|
| 1 request × 1 M in + 128 K out (1.13 M ctx) | 23.3 GB | 28 GB | ≈ 53 GB | ✅ comfortably |
| 2 requests × 1.13 M ctx | 46.6 GB | 28 GB | ≈ 79 GB | ✅ tight |
| 3 requests × 1.13 M ctx | 70 GB | 28 GB | ≈ 102 GB | ❌ |
| 4 × 700 K ctx | 58 GB | 28 GB | ≈ 90 GB | ✅ tight |
| 16 × 700 K ctx | 232 GB | 28 GB | — | ❌ **needs 4 GPUs** |

So **16 concurrent 700 K-token requests cannot fit on one 96 GB GPU with bf16 KV** —
the KV cache alone is 232 GB. One 96 GB card holds 3–4 such requests at Q4.

### Knobs that raise concurrency

1. **fp8 KV cache** (not yet implemented, roadmap): halves KV to 10.3 KB/token →
   ~9 concurrent 700 K requests or 5 × 1 M contexts. This is the single biggest lever
   for this workload.
2. **Q8 vs Q4**: Q8 costs 28 GB more, i.e. ~1.3 fewer 1 M-context requests.
3. **`--ple-device host`**: frees 10.2 GB of VRAM (table mmap'd from disk), at ~2–3 %
   decode cost. Useful if you need one more long request.
4. **`--num-blocks`** must be ≥ `total context tokens / 16` (16 tokens per page).
   For 2 × 1.13 M: 142 000 blocks (≈ 46 GB). For 1 request: 72 000 blocks.

## Speed for long contexts

### Prefill (compute-bound)

Prefill FLOPs ≈ `2 × 2.6 G MACs × tokens` (lm_head runs only on the last row).

| Chunk size (`--max-prefill-chunk`) | Effective | 1 M-token prefill |
|---|---|---|
| 512 | low (experts re-read per chunk) | slow |
| 2048–4096 | best with the current matvec kernels (~10–20 TFLOPS) | **≈ 4–8 min** |

Prefill is dominated by the int4 dequantise + FMA path. Tensor-core GEMM kernels
(bf16 `mma.sync`, or int4 `dp4a`/`dp2a`) would cut this 2–4× — next on the roadmap.

### Decode at 1.1 M context (batch 1)

| Component | Traffic per token |
|---|---|
| active weights (Q4) | 1.6 GB |
| indexer scoring over all compressed groups (283 K) | 0.73 GB |
| selected attention (2048 slots × 10 layers) | 0.04 GB |
| **total** | **≈ 2.4 GB** |

→ ≈1.3 ms/token theoretical (1.8 TB/s), **≈ 350–500 tok/s** realistic, i.e. a
128 K-token answer in **4–6 minutes**. Decode cost stays flat in context length up to
the indexer scan; it is dominated by weight streaming, not by the 1 M history.

### End-to-end expectation, one request, 1 M in / 128 K out, Q4

| Phase | Time |
|---|---|
| prefill 1 M (chunk 4096) | 4–8 min |
| decode 128 K @ ~400 tok/s | 5–6 min |
| **total** | **≈ 10–15 min** |

## Recommended flags

**Single 1 M-in / 128 K-out request (max context):**

```bash
octallm serve --model <dir> --device cuda --quant q4 --ple-quant q4 --ple-device device \
  --max-num-seqs 1 --max-batch-tokens 8192 --max-prefill-chunk 4096 \
  --max-seq-len 1131072 --num-blocks 72000
```

**High concurrency with long prompts (e.g. 4 × 700 K):**

```bash
octallm serve ... --max-num-seqs 4 --max-batch-tokens 8192 --max-prefill-chunk 2048 \
  --max-seq-len 750000 --num-blocks 180000
```

(`--num-blocks 180000` ≈ 58 GB of KV; drop to 120000 if other allocations are tight.)

**Many medium requests (16 × 32 K, best aggregate TPS):**

```bash
octallm serve ... --max-num-seqs 16 --max-batch-tokens 4096 --max-prefill-chunk 1024 \
  --max-seq-len 32768 --num-blocks 40000
```

## Why 16 × 700 K is a hardware limit, not an engine limit

| Requirement | 16 × 700 K |
|---|---|
| KV cache (bf16) | 232 GB |
| weights Q4 (shared) | 28 GB |
| minimum VRAM | ≈ 262 GB |
| GPUs needed (96 GB each) | **≥ 3, realistically 4** |

Tensor parallelism / multi-GPU is not implemented (single-column design target).
For that scale you would need either multiple cards with tensor-parallel decoding, or
fp8 KV + a much smaller model.
