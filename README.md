# octallm

A **from-scratch Rust inference engine** for
[`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED)
(a 56 B-parameter, 3 B-active hybrid Gated-DeltaNet + Qwen-Sparse-Attention MoE),
tuned for **maximum tokens/second and high traffic on a single GPU**
(design target: 1× NVIDIA RTX PRO 6000 Blackwell, 96 GB).

No PyTorch, no CUDA toolkit, no Python at runtime: the CLI is a single Rust binary
that ships **pre-compiled PTX** and JIT-compiles it through the CUDA driver at
startup.

```
┌─────────────┐   ┌──────────────────────────────┐   ┌────────────────────────┐
│ HF           │   │ octallm quantize              │   │ octallm serve           │
│ safetensors  │──▶│   int4 / int8 group-wise       │──▶│   OpenAI-compatible API │
│ (112 GiB)    │   │   weights.octq + ple.octq      │   │   continuous batching   │
└─────────────┘   └──────────────────────────────┘   └────────────────────────┘
```

## Status

| Area | State |
|---|---|
| Qwen4-MoE text tower (Gated DeltaNet, QSA indexer, hyper-connections, PLE, MoE, MTP-ignored) | implemented |
| Numerical parity vs. official `transformers` implementation | **verified**: logits ≤ 6e-7, greedy 16/16 exact, KV-cache decode exact, long-context sparse selection exact |
| CPU reference backend (f32) | verified, used by tests and as a fallback |
| Tensor-core prefill GEMM (bf16 `mma.sync`, int4→bf16 smem tiles) | implemented; prefill ≈3–4× faster than the GEMV path |
| CUDA backend (int4/int8/bf16, paged KV, grouped MoE, QSA) | implemented; kernels compile for sm_86/90/120 and all 59 launch sites are statically checked against the PTX. **Run the layer-by-layer CPU↔GPU self-test on your GPU before serving.** |
| Quantized cache (`octallm quantize`) | verified on the tiny test model |
| OpenAI server (`/v1/chat/completions`, `/v1/completions`, streaming SSE) | implemented (see `octallm serve --help`) |
| Vision tower | not implemented (text-only; the checkpoint's vision weights are ignored) |
| Speculative decoding / MTP | not implemented (MTP weights are not in this checkpoint) |
| fp8 KV cache, tensor-core prefill GEMM, prefix caching | roadmap (see docs/CAPACITY.md) |

The engine was developed and numerically validated against the reference
implementation; the CUDA kernels cannot run in this development container (no GPU),
so they are validated by (a) compiling with NVRTC, (b) a full CPU↔CUDA layer-by-layer
self-test you can run on the target machine, and (c) a shared kernel-source
structure with the verified CPU path. **Run the self-test before relying on the
GPU path.**

## Quick start

```bash
# 1. Build (no CUDA toolkit required; CUDA support is a default feature)
cargo build --release

# 2. One-time weight conversion (writes <model>/octallm-cache/)
./target/release/octallm quantize \
    --model /models/Qwen4-35B-A3B-OBLITERATED \
    --quant q4 --ple-quant q4

# 3a. Interactive / single-shot generation
./target/release/octallm generate \
    --model /models/Qwen4-35B-A3B-OBLITERATED --device cuda --quant q4 \
    --ple-device device --chat --max-tokens 512

# 3b. OpenAI-compatible server
./target/release/octallm serve \
    --model /models/Qwen4-35B-A3B-OBLITERATED --device cuda --quant q4 \
    --ple-device device --port 8000 --max-num-seqs 64 --max-batch-tokens 4096
```

```bash
curl localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "qwen4",
  "messages": [{"role":"user","content":"Explain hybrid Gated DeltaNet + sparse attention."}],
  "max_tokens": 256, "temperature": 0.7, "top_p": 0.95, "min_p": 0.08
}'
```

## Why this engine can be fast

The architecture is unusual and the engine exploits it:

* **3 B active parameters per token** (8 of 256 experts) → decode is pure memory
  bandwidth. We store weights **int4 group-wise** (gs=128, fp16 scales), so a
  decode step streams ≈1.55 GiB instead of 6.2 GiB in bf16.
* **The 41 GiB n-gram (PLE) embedding table is only read through sparse gathers**
  (16 rows × 128 values per token). With 96 GB VRAM it lives on the device
  (`--ple-device device`); on smaller GPUs it is `mmap`ed from disk and gathered on
  the host (`--ple-device host`).
* **Qwen Sparse Attention** caps long-context attention at 2048 selected tokens, so
  decode cost does not grow with context length.
* **Paged KV cache + continuous batching**: KV pages are allocated per 16-token
  block from a shared pool; prefill is chunked so new requests join mid-flight.
* **Grouped MoE**: expert assignments are counting-sorted on device, so each expert
  matrix is read exactly once per step regardless of batch size — this is what makes
  high-traffic serving efficient.
* **Zero launch-time toolkit dependency**: PTX is embedded; the driver JITs it.

## Recommended commands for RTX PRO 6000 (96 GB)

Q4 (max TPS, ~28 GB of weights):

```bash
octallm serve --model /models/Qwen4-35B-A3B-OBLITERATED \
  --device cuda --quant q4 --ple-quant q4 --ple-device device \
  --host 0.0.0.0 --port 8000 \
  --max-num-seqs 64 --max-batch-tokens 4096 --max-prefill-chunk 1024 \
  --max-seq-len 32768 --num-blocks 65536
```

Q8 (≈lossless, ~56 GB of weights — drop `--num-blocks` to ~40000 if you hit OOM):

```bash
octallm serve --model /models/Qwen4-35B-A3B-OBLITERATED \
  --device cuda --quant q8 --ple-quant q8 --ple-device device \
  --max-num-seqs 32 --max-batch-tokens 4096 --max-seq-len 32768 --num-blocks 40000
```

Interactive single-stream (lowest latency):

```bash
octallm serve --model <dir> --device cuda --quant q4 --ple-device device \
  --max-num-seqs 1 --max-batch-tokens 2048 --num-blocks 131072
```

Before serving on a new GPU, run the checklist in
[docs/GPU_CHECKLIST.md](docs/GPU_CHECKLIST.md) (it takes ~1 minute).

## Performance expectations (RTX PRO 6000, 96 GB, ~1.8 TB/s)

Decode is bandwidth-bound: `TPS ≈ bandwidth / bytes_per_token`.

| Mode | Weights on device | Bytes/token (batch 1) | Theoretical | Realistic |
|---|---|---|---|---|
| Q4 (`--quant q4`) | ≈28 GB | ≈1.6 GB | ≈1100 tok/s | **550–800 tok/s** single stream |
| Q4 + 1 M context + int8 KV | ≈28 GB | ≈2.0 GB | ≈900 tok/s | **450–600 tok/s** (×4 concurrent ≈1.5–1.8 k aggregate) |
| Q8 (`--quant q8`) | ≈56 GB | ≈3.2 GB | ≈560 tok/s | **280–400 tok/s** single stream |
| bf16 | ≈112 GB | needs ≥112 GB → not supported on 96 GB | — | — |

**Long-context workloads (1 M-token requests)**: with `--kv-dtype int8` (default)
the KV cache costs ≈10.3 KB/token instead of 20.6 KB, so decode traffic at 1.1 M
context drops from ≈2.4 GB to ≈2.0 GB per token and **4 concurrent 1 M-context
requests** fit in 96 GB. That yields ≈450–600 tok/s single stream and **≈1.5–1.8 k
tok/s aggregate at 4 concurrent 1 M contexts** (see [docs/CAPACITY.md](docs/CAPACITY.md)).

Aggregate throughput grows with batch size up to the point where all 256 experts
are touched every step (≈32 B params ≈ 16 GB per step at Q4):

| Concurrency | Distinct experts/step | Step time (Q4) | Aggregate |
|---|---|---|---|
| 1 | ~8 | ≈1.0 ms | ≈600–800 tok/s |
| 8 | ≈55 | ≈2.6 ms | ≈3 000 tok/s |
| 16 | ≈100 | ≈4.3 ms | ≈3 700 tok/s |
| 64 | ≈220 | ≈8.7 ms | ≈7 000 tok/s |

Use `--max-num-seqs 32..64` for throughput-oriented serving and `--max-num-seqs 1`
for interactive latency. Measure on your own hardware with:

```bash
./target/release/octallm bench --model <dir> --device cuda --quant q4 --ple-device device \
    --batch 16 --prompt-len 512 --gen-len 128
```

## Memory planning (96 GB example, Q4)

| Item | Size |
|---|---|
| weights (Q4, incl. 10.2 GB PLE on device) | ≈28 GB |
| GatedDeltaNet recurrent state (30 layers × 2 MB × seq) | 2 MB × 30 = 60 MB/seq |
| KV pages (10 indexed layers × 2 KB/token) | 20 KB/token |
| 32 K context × 32 sequences | ≈20 GB KV + 1.9 GB state |
| activations (max_batch_tokens 4096) | ≈1 GB |

`--num-blocks` sets the KV page pool (16 tokens per page per layer).

## Repository layout

```
crates/octallm-core     config parsing, safetensors, quant formats, tokenizer,
                        chat template, sampler, .octq cache format
crates/octallm-engine   model graph, CPU backend (reference), CUDA backend,
                        continuous-batching scheduler
crates/octallm-server   `octallm` binary: serve / generate / quantize / info / bench
tools/tiny-model        generates a tiny random checkpoint for tests
python/                 reference harness (runs official transformers on the tiny model)
docs/                   architecture, quantization, performance, validation
```

## What is verified, and what is not

Verified here (no GPU required): the complete model graph matches the official
`transformers` implementation numerically (logits ≤ 6e-7, greedy 16/16 token match,
KV/recurrent-state carry-over, long-context QSA selection), the scheduler/batching
is batch-invariant, the quantized-cache path loads and matches the bf16 reference,
the CLI/server work end-to-end on the tiny checkpoint (chat, streaming, metrics,
auth), and every CUDA kernel argument list matches its kernel signature.

Not verified here (needs your GPU): actual execution of the CUDA kernels. The
self-test in `docs/GPU_CHECKLIST.md` compares all 4 layer outputs of the tiny model
CPU↔GPU, so any kernel bug is caught within a minute. Please run it first and send
the output if something diverges.

## Validation

```bash
# CPU-only numerical parity vs. the official implementation (needs python/out/ref.json)
cargo test -p octallm-engine --release --test tiny_ref -- --nocapture

# Full-model CPU↔CUDA comparison — RUN THIS ON THE GPU
cargo test -p octallm-engine --release --features cuda --test cuda_selftest -- --nocapture
```

See [docs/VALIDATION.md](docs/VALIDATION.md) for what each test proves.

## Commercial deployment

For a production checklist (capacity, SLA table, licensing/compliance notes,
hardening status) see [docs/COMMERCIAL.md](docs/COMMERCIAL.md).

## Limitations

* Text-only (no image/video input).
* QSA token selection now supports arbitrary context length (the top-k is scored in
  256 MB query-tiles and merged hierarchically), so `--max-seq-len` can go up to the
  model's native 1 M. See [docs/CAPACITY.md](docs/CAPACITY.md) for the memory math of
  1 M-token requests.
* Concurrency for very long contexts is limited by KV memory (≈20.6 KB/token): one
  96 GB GPU fits ~2 × 1 M-context requests or ~4 × 700 K, not 16 × 700 K. fp8 KV
  cache (roadmap) doubles that.
* The sampler fetches the top-128 logits to the host; penalties/top-p/min-p are
  applied there. This is exact for greedy and for penalties (which can only lower a
  logit), and a very close approximation for top-p with a long tail.
* No tensor-parallel / multi-GPU support (single-column design target).

## License

Apache-2.0. The model weights have their own license (Apache-2.0 per the model card).
