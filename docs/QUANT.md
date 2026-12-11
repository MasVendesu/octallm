# Quantization

## Formats

Weights are stored in one of four formats (`crates/octallm-core/src/quant.rs`):

| Tag | Format | Bytes/param | Notes |
|---|---|---|---|
| `q4` | int4, symmetric, group size 128, fp16 scale | 0.5 + 0.03 | default; best TPS |
| `q8` | int8, symmetric, group size 128, fp16 scale | 1.0 + 0.03 | higher quality, ~half TPS |
| `bf16` | bfloat16 | 2.0 | exact checkpoint format |
| `bf16`-control | bfloat16 | 2.0 | norm weights, conv kernels, inject projections, expert gate (small tensors are stored in the checkpoint dtype) |

Matrix `(out, in)` layout inside a blob: `[row-major packed data][fp16 scales]`
(row-major data, one scale per `gs` elements along `in`). int4 nibbles are packed
two per byte with `value = nibble - 8` (so the range is -8..7 symmetric).

Small control tensors (norm weights, `conv1d` kernels, `block_inject_weight`,
`shared_expert_gate`, anything with ≤16 384 elements) are kept in **bf16** — the
checkpoint dtype, so this is lossless — because the kernels read them as bf16
vectors and they are negligible in size. (`f32` is only used by the CPU reference
backend for its activations.)

## What is quantized

Everything that is streamed per token:

* all attention / GatedDeltaNet projections and output projections,
* the MoE expert matrices (`gate_up` and `down`) — the dominant term,
* the router, the shared expert,
* the hyper-connection down/up mixers,
* `lm_head` (0.5 B parameters read for every sampled token),
* `embed_tokens`,
* the 160 M-row n-gram (PLE) table (quantized separately with `--ple-quant`).

## Quantized cache

`octallm quantize` writes `<model>/octallm-cache/`:

```
weights.octq    all non-PLE tensors, quantized, one aligned blob per tensor
ple.octq        the n-gram table as [all row data][all scales] (mmap-friendly)
meta.json       format version, geometry fingerprint, quant tags, sizes
```

* `weights.octq` is loaded with a single pass of aligned `cudaMemcpy` calls;
  mmap + upload avoids any dequantize-on-host step.
* `ple.octq` is `mmap`ed, so with `--ple-device host` the OS page cache serves the
  16 random row reads per token without ever loading 10-20 GB into RAM.
* If no cache is present, weights are quantized on the fly while streaming to the
  device (slower startup, same steady-state speed). The PLE table falls back to
  zero-copy bf16 gathers from the original safetensors shards.

## Quality

Group-wise int4 with 128-element groups costs little: for this architecture the
experts dominate and each expert row is only 512 values long, so a group of 128
already covers 25 % of the row. Recommended for production use:

* **Q4** for TPS-oriented serving; if you see quality regressions on long
  reasoning chains, switch the *shared* path (everything except experts) to `q8`
  by running `octallm quantize --quant q8` — or simply use Q8 (fits in 96 GB).
* **Q8** is close to lossless and still ~2× faster than bf16.

The test suite compares int4 output against the bf16 reference on the tiny random
checkpoint (`cargo test --test quant_ref`); for real-model quality please evaluate
on your own prompts — a random checkpoint amplifies quantization error far more
than a trained one.
