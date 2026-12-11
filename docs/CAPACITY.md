# Capacity & sizing: long context and high concurrency

This page answers "how big / how many / how fast" for the real checkpoint on one
RTX PRO 6000 (96 GB). All numbers assume the text tower and Q4 weights unless noted.

## Per-token memory (the thing that limits concurrency)

| Component | bf16 KV (`--kv-dtype bf16`) | int8 KV (`--kv-dtype int8`, default) |
|---|---|---|
| KV pages (10 `indexed_attention` layers) | 20 KB/token | **10 KB/token** |
| Indexer compressed keys | 0.64 KB/token | **0.32 KB/token** |
| **KV total** | **≈ 20.6 KB/token** | **≈ 10.3 KB/token** |

int8 KV stores K/V and the indexer keys as one byte per value with a per-row
(per KV head) or per-group scale — the same trade-off vLLM makes with fp8 KV, and
essentially free in quality for attention (softmax washes out 0.2 % element noise).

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

| Scenario | KV+indexer int8 | Weights Q4 | Total | Fits 96 GB? |
|---|---|---|---|---|
| 1 × (1 M in + 128 K out = 1.13 M ctx) | 12.2 GB | 28 GB | ≈ 42 GB | ✅ comfortable |
| 2 × 1.13 M ctx | 24.4 GB | 28 GB | ≈ 54 GB | ✅ |
| 3 × 1.13 M ctx | 36.6 GB | 28 GB | ≈ 67 GB | ✅ |
| 4 × 1.13 M ctx | 48.8 GB | 28 GB | ≈ 79 GB | ✅ tight |
| 5 × 1.13 M ctx | 61 GB | 28 GB | ≈ 91 GB | ⚠ borderline |
| 4 × 700 K ctx | 30 GB | 28 GB | ≈ 60 GB | ✅ |
| 16 × 700 K ctx | 122 GB | 28 GB | — | ❌ still needs ≥2 GPUs |

(For comparison, with bf16 KV: 1 × 1.13 M ≈ 53 GB, 2 ≈ 79 GB, 3 > 96 GB.)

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

Since the tensor-core prefill GEMM landed (`k_gemm_tc_*`, bf16 `mma.sync
m16n8k16`, used automatically for ≥64 tokens), prefill runs through the tensor
cores: quantized weights are dequantised into shared-memory tiles once per
128-token block and reused, dropping the compute cost ~3–4×.

| Chunk | VRAM | Per-step (1 M prompt) | Prefill 1 M | 20 K prompt |
|---|---|---|---|---|
| 2048 | ≈0.7 GB | ≈0.8 s | ≈2.5–3.5 min | ≈2 s |
| 4096 | ≈1.3 GB | ≈1.5 s | ≈2.5–3 min | ≈2 s |
| 8192 | ≈2.6 GB | ≈3 s | ≈2.5 min | ≈2 s |
| 20480 | ≈6.1 GB | ≈7 s | ≈2.5 min | ≈2 s |

Numbers are estimates for one RTX PRO 6000 / RTX 5090 (same 1.8 TB/s HBM); measure
with `octallm bench`. The remaining cost is the per-block int4→bf16 dequantise plus
the sequential GatedDeltaNet/conv scans, not the matmuls.

`OCTALLM_DISABLE_TC=1` forces the old GEMV path (useful for A/B debugging);
`OCTALLM_TC_MIN_TOKENS` changes the switch-over point (default 64).

### Decode at 1.1 M context

| Component | bf16 KV | int8 KV |
|---|---|---|
| active weights (Q4) | 1.6 GB | 1.6 GB |
| indexer scan (283 K groups) | 0.73 GB | 0.37 GB |
| selected attention (2048 slots × 10 layers) | 0.04 GB | 0.02 GB |
| **per token, 1 sequence** | **≈2.4 GB** | **≈2.0 GB** |
| 1 seq: theoretical / realistic | 1.3 ms → 770 / 350–500 tok/s | 1.1 ms → 900 / 450–600 tok/s |
| 4 seqs: theoretical / realistic | 14.9 GB/step → 2.1 k / ~1.2 k tok/s | 11.7 GB/step → **2.7 k / ~1.5–1.8 k tok/s** |

int8 KV is what makes **peak ≈1.5 k tok/s at 1 M context** reachable: it halves the
per-token KV traffic *and* allows 4 concurrent 1 M requests instead of 2.

### End-to-end expectation, one request, 1 M in / 128 K out, Q4

| Phase | Time |
|---|---|
| prefill 1 M (chunk 4096) | 4–8 min |
| decode 128 K @ ~450–600 tok/s (int8 KV) | 4–5 min |
| **total** | **≈ 9–13 min** |

## Recommended flags

**Single 1 M-in / 128 K-out request (max context):**

```bash
octallm serve --model <dir> --device cuda --quant q4 --ple-quant q4 --ple-device device \
  --max-num-seqs 1 --max-batch-tokens 8192 --max-prefill-chunk 4096 \
  --max-seq-len 1131072 --num-blocks 72000 --kv-dtype int8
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
| KV cache (int8) | 122 GB |
| KV cache (bf16) | 232 GB |
| weights Q4 (shared) | 28 GB |
| minimum VRAM (int8) | ≈ 153 GB |
| GPUs needed (96 GB each) | **2 (int8 KV) / 3–4 (bf16)** |

Tensor parallelism / multi-GPU is not implemented (single-column design target).
For that scale you would need either multiple cards with tensor-parallel decoding, or
fp8 KV + a much smaller model.

## Prefill chunk sizing (`--max-batch-tokens` / `--max-prefill-chunk`)

Prefill of a long prompt is split into chunks; the chunk size is a
throughput/latency/memory trade-off.

| Chunk | Activation+scratch VRAM | Per-step time (1 M-token prompt) | Prefill 1 M total | Notes |
|---|---|---|---|---|
| 2048 | ≈0.7 GB | ≈1.8 s | ≈9 min | most responsive for concurrent decodes |
| 4096 | ≈1.3 GB | ≈3.5 s | ≈8 min | previous default |
| 8192 | ≈2.6 GB | ≈6.9 s | ≈7 min | good balance |
| 16384 | ≈5.1 GB | ≈13 s | ≈6.5 min | |
| 20480 | ≈6.1 GB | ≈16 s | ≈6.3 min | near the point of diminishing returns |

Why total time shrinks: dense weights (≈0.9 GB) are re-read once per step, so
`1 M / chunk × 0.9 GB` of redundant HBM traffic disappears as the chunk grows
(122 s at chunk 4096 → 24 s at chunk 20480). The per-token compute (~4–5 min at the
current int4 matvec rate) does not change.

**Latency caveat**: a step is atomic — during a 16 s prefill step the other
requests' decodes wait. Use 4096–8192 when serving interactive traffic, 16 K–20 K
when you only care about throughput.

Example: 1 M-token prompt, one request, fast prefill:

```bash
octallm serve ... --max-num-seqs 1 --max-batch-tokens 20480 --max-prefill-chunk 20480 \
  --max-seq-len 1131072 --num-blocks 72000 --kv-dtype int8
```

A 20 K-token prompt (no chunking needed) prefills in **≈6–8 s** end to end.

## Target: 64 concurrent requests at 1 M context (one 32 GB RTX 5090 + RAM)

This is the extreme end of the design space. The engine now supports it structurally:
`--kv-location ram` puts the KV page pool in **pinned host memory mapped into the
device address space** (kernels read it over PCIe), and `--kv-dtype int4` packs both
the KV pages and the indexer keys at 4 bits.

### Capacity (64 × 1 M context = 64 M context tokens)

| Item | Per token | 64 × 1 M | Where |
|---|---|---|---|
| KV pages, int4 | 5.1 KB | **327 GB** | host RAM (`--kv-location ram`) |
| indexer keys, int4 | 0.16 KB | 10.2 GB | VRAM |
| GatedDeltaNet state | — | 3.8 GB (63 MB × 64) | VRAM |
| weights, Q4 (PLE on host) | — | 17.8 GB | VRAM |
| activations + scratch | — | ≈1 GB | VRAM |
| **VRAM total** | | **≈32.8 GB** | ⚠ just over 32 GB |
| **RAM total** | | **≈327 GB** | ✅ of 472 GB |

So 64 × 1 M **fits** with int4 KV in RAM, but VRAM is at the limit. Practical
recommendations: 56 concurrent (VRAM ≈29 GB) or `--state-bf16`-style savings (roadmap).

### Expected speed (bandwidth-bound)

Per decode step (64 tokens):

| Source | Traffic | Bandwidth | Time |
|---|---|---|---|
| indexer scan (int4, 250 K groups × 64) | 10.2 GB | VRAM 1.8 TB/s | ≈6 ms |
| KV attention (2048 selected × 64, int4, from RAM) | 0.67 GB | PCIe ≈25 GB/s | ≈27 ms |
| DeltaNet state (64 × 120 MB) | 7.7 GB | VRAM | ≈4 ms |
| weights (Q4) | 1.6 GB | VRAM | ≈1 ms |
| **total** | | | **≈38 ms → ≈1.6 k tok/s aggregate** |

i.e. ~25 tok/s per stream; a 128 K-token answer takes ≈1.4 h. That is a *batch*
workload profile, not interactive chat. Numbers assume a Gen4/5 x16 link; worst case
(PCIe 3.0, ~10 GB/s) roughly halves it.

### Recommended command

```bash
octallm serve --model <dir> --device cuda --quant q4 --ple-device host \
  --kv-dtype int4 --kv-location ram \
  --max-num-seqs 56 --max-batch-tokens 2048 --max-prefill-chunk 2048 \
  --max-seq-len 1048576 --num-blocks 0        # 0 = size from free RAM
```

`--num-blocks 0` now sizes the pool from `MemAvailable` when the KV lives in RAM.
Watch the startup log lines:

```
kv pool in host RAM: 310.0 GiB x2 (pinned, device-mapped)
kv pool: 400.0 GiB free, 80 KiB per page -> 5600000 pages (89600000 tokens of context)
```

### Honest caveats

* int4 KV is a quality trade-off (≈3–5 % per-element error). Attention averages over
  2048 selected slots, so degradation is small but not zero — validate on your prompts.
* Pinned host memory of 300+ GB is large; the OS may reserve a lot of it. Start with
  `--num-blocks` sized to your real concurrency (e.g. 32 concurrent → 164 GB).
* At this scale the prefill of 64 × 1 M tokens is ≈64 × 2.5 min of GPU compute; batch
  these asynchronously.
