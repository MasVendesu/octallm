# Validation

The engine is verified in three layers.

## 1. Numerical parity vs. the official implementation (CPU)

`python/ref_dump.py` runs the reference `Qwen4MoeForConditionalGeneration` from a
local `transformers` checkout on a tiny random checkpoint (`tools/tiny-model`) and
dumps reference numbers. `cargo test --test tiny_ref` replays the same computations
through the Rust engine:

| Test | What it proves | Result on the tiny checkpoint |
|---|---|---|
| `tiny_model_matches_parts` | every sub-module of a decoder layer matches | max diff ≤1e-9 on all parts (embed, mixers, delta rule, PLE, MoE) |
| `tiny_model_matches_layer_by_layer` | the whole stack matches layer by layer | ≤4e-9 |
| `tiny_model_matches_hf_reference` | full forward: per-position argmax, last-position logits, incremental decode (KV + recurrent state carry-over), 16-token greedy continuation | logits ≤6e-7, all argmax match, greedy 16/16 exact, decode steps ≤6e-7 |
| `tiny_model_matches_long_context_selection` | QSA indexer: compressed-key pooling, per-query top-k group selection, tail handling (40-token prompt > dense limit) | ≤2e-7, argmax match |
| `delta_rule_matches_captured_inputs` | GatedDeltaNet recurrence against captured reference inputs | ≤4e-12 |
| `engine_greedy_matches_reference` | scheduler + continuous batching + sampling end to end | greedy text identical to reference |
| `engine_batches_two_sequences` | batch invariance (2 concurrent seqs vs. 1) | identical output |
| `quantized_cache_matches_reference` | `octallm quantize` → load `.octq` path | int4 logits within 0.024 of bf16 on the random checkpoint |

Bugs these tests caught during development (all fixed): the sigmoid gate of the
gated RMSNorm, the k-head l2 normalisation of the delta rule, the n-gram multiplier
order in the PLE hash, the hyper-connection up-projection orientation, and the
indexer key-head slicing.

## 2. CUDA kernels

The CUDA kernels cannot execute in the development container (no GPU), so they are
validated by:

* **NVRTC compilation** of `kernels/all.cu` for `compute_86`, `compute_90` and
  `compute_120` (warnings only, no errors), and the generated PTX is embedded in the
  binary (`tools/gen-ptx.sh` regenerates it).
* **On-GPU self-test**: `cargo test -p octallm-engine --release --features cuda --test cuda_selftest -- --nocapture`
  loads the tiny checkpoint on CPU (f32 reference) and on the GPU, and compares the
  output of *every decoder layer*, plus final logits and the greedy argmax. Because
  the same graph and the same weights are used on both backends, a broken kernel
  shows up immediately as a large per-layer divergence, a NaN, or a differing
  argmax.
* **Same-graph design**: the model graph is shared between backends, so structural
  bugs are caught on CPU; the self-test isolates kernel math.

Run the self-test before trusting the GPU path, and re-run it after any change to
`all.cu`:

```bash
cargo test -p octallm-engine --release --features cuda --test cuda_selftest -- --nocapture
```

Expected: all layers finite, logits difference a few 1e-3 (bf16 activations vs f32),
identical argmax. The tiny checkpoint is randomly initialised, so tolerances are
deliberately loose; a structural bug produces differences on the order of the
activation scale.

## 3. Operational checks

`octallm quantize` → `octallm info` (sizes) → `octallm generate` and `octallm serve`
smoke tests (chat completions non-streaming and SSE, `/v1/models`, `/health`,
`/metrics`, auth, invalid input, graceful shutdown) are exercised against the tiny
checkpoint.
