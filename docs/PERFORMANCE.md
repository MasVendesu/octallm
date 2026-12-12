# Performance model and tuning

Decode is memory-bandwidth bound: one token reads every active weight exactly
once. At Q4 the 3.13 B active parameters are ≈1.6 GB per token.

```
TPS_single ≈ bandwidth_effective / bytes_per_token
```

`bandwidth_effective` is ~55-70 % of peak for a well-tuned matvec stream (RTX PRO
6000: ≈1.0-1.3 TB/s of its 1.8 TB/s peak).

## Knobs that matter (in order)

1. **Quantization** — Q4 halves traffic vs Q8; this is the single biggest lever.
2. **PLE placement** — `--ple-device device` when the table fits (Q4: 10.2 GB).
   `host` mode adds one 4 KB PCIe transfer per token plus a few random reads; it is
   fine (≈2-3 % overhead) but `device` is better.
3. **Batch size / concurrency** — `--max-num-seqs`. Aggregate throughput rises with
   concurrency until all 256 experts are streamed every step (~32 B params at Q4 =
   16 GB/step). Practical sweet spot on one GPU: 16-64 concurrent sequences.
4. **`--max-batch-tokens`** — must be ≥ the largest batch you schedule
   (decode slots + prefill chunk). 4096 is a good default for 64-way serving.
5. **`--max-prefill-chunk`** — larger chunks improve prefill throughput but let one
   long prompt delay decodes; 512-1024 is a good compromise.
6. **`--num-blocks`** — KV pool size (16 tokens/page/layer). Each page costs
   `10 layers × 16 tokens × 2 kv heads × 256 × 2 bytes × 2 (K+V) = 320 KB`.
   8192 blocks ≈ 131 072 tokens of context ≈ 2.6 GB.

## Prefill and tensor cores

Prefill (many tokens per weight read) is compute-bound and uses a bf16 `mma.sync
m16n8k16` GEMM (`k_gemm_tc_*`) with shared-memory weight tiles dequantised from
int4; decode (one token) keeps the bandwidth-optimal GEMV kernels. The switch-over
is `OCTALLM_TC_MIN_TOKENS` (default 64 tokens). Expect prefill ≈3–4× faster than a
CUDA-core FMA path: a 20 K-token prompt in ≈2 s, a 1 M-token prompt in ≈2.5 min
(plus GatedDeltaNet/conv scans).

## Single-stream latency

At Q4 expect ≈1.0-1.5 ms per decode step (≈600-800 tok/s) on an RTX PRO 6000. Every
step launches ≈40 layers × ~12 kernels; they are enqueued asynchronously so the CPU
is not the bottleneck at this size, but a CUDA-graph capture path (planned) would
shave the remaining launch overhead for batch-1.

## Long context

With Qwen Sparse Attention, decode cost is bounded: each token attends to at most
2048 selected tokens (+3 tail) per indexed layer regardless of context length, so
decode TPS is nearly flat from 1 K to 32 K context. Prefill is quadratic-ish but
chunked; 2 K-token prompts prefill in a few hundred ms at Q4.

## Memory budget example (96 GB, Q4)

```
weights (incl. 10.2 GB PLE on device)        28.0 GB
activations (max_batch_tokens=4096)          ~1.0 GB
KV pool 8192 pages                           ~2.6 GB
GatedDeltaNet state (60 MB × 32 slots)       ~1.9 GB
indexer compressed keys (32 K ctx × 32)      ~5.0 GB
--------------------------------------------------
                                             ~38 GB  → comfortable, raise --num-blocks
```

## Measuring

```bash
octallm bench --model <dir> --device cuda --quant q4 --ple-device device \
    --batch 16 --prompt-len 512 --gen-len 128
octallm serve ... ; curl localhost:8000/metrics     # decode_tps, token counters
```

`bench` reports prefill tok/s and pure-decode tok/s (aggregate and per stream).

## Measured on the target hardware (RTX 5090, Q4, int8 KV, 2026-12-12)

Hardware sanity (torch CUDA probe on the same box):
  D2D copy 4 GB  -> 1522 GB/s      read 4 GB -> 1678 GB/s      bf16 4096^3 matmul -> 212 TFLOPS
So the card runs at spec; the engine's kernels are the limit.

| batch | decode tok/s (aggregate) | per stream | ms/step |
|---|---|---|---|
| 1 | 32.1 | 32.1 | 31 ms |
| 8 | 247.1 | 30.9 | 32 ms |
| 16 | 459.7 | 28.7 | 35 ms |

What got us here (in order of impact):
1. MoE expert-parallel with a compact active-expert list — weights read once per
   expert instead of once per assignment (8x redundant at batch 16). 212 -> 460 tok/s.
2. Vectorised int4 GEMV (uint4 = 32 nibbles per lane, one f16 scale per chunk) with
   per-token-tile specialisations (1/8/16/32).
3. Fixing correctness bugs that made earlier numbers meaningless (Arg::F32, f16/bF16
   scales, conv1d state) — a wrong model is fast for the wrong reason.

Remaining known inefficiency (next work, target 1k+):
* MoE still re-dequantises a row for every assignment of that expert; hoisting the
  dequantised chunk into shared memory and reusing it should be ~2x on the MoE.
* The dense GEMV dequantises one element per instruction (~10 instructions/element);
  int8 activations + `dp4a` would cut that to ~0.4/element (3-5x).
* CUDA graph for the decode step (730 launches -> 1 replay).
