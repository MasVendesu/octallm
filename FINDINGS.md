# Debug findings — real checkpoint on RTX 5090 (2026-12-12)

## Reference (ground truth, HF transformers on the same instance)
Prompt ids [760,6511,314,9338,369] ("The capital of France is"):
HF top-8 = [11751 ("Paris"), 3750, 31586, 1259, 7201, 264, 7172, 29739],
logits [16.5, 16.0, 15.75, 15.625, ...]
Script: /root/hf_ref.py (torch 2.15 cpu + transformers 5.27, 472 GB RAM).

## Fixed this session (all found only on real hardware)
1. PTX image must be NUL-terminated (cuModuleLoadDataEx)
2. cuModuleLoadDataEx numOptions must be 0
3. CUDA context is thread-affine -> Backend::attach_thread()
4. k_topk_logits bitonic index formula -> wrote past shared memory (illegal memory access)
5. k_hc_mix down-projection warp/lane mixup + one-block-per-token (garbage + 8.7 ms/call)
6. block-wide reductions in k_gate_dot / k_hc_inject_weights / k_shared_gate (were 1/8)
7. **quantisation scales are IEEE f16 but every CUDA kernel read them as bf16**
   -> all GPU weights were ~1e-20 too small (embedding std 1e-23); CPU was correct.
   After the fix embedding std = 0.0064 (checkpoint row std 0.0052) and logits are real.

## Still open
Both CPU and CUDA logits differ from HF:
  CPU top-5: [(220, 12.75), (279, 12.04), (32710, 11.03), ...]
  GPU top-5: [(36814, 11.82), (8739, 11.57), (220, 10.86), ...]
  HF top-5:  [(11751, 16.5), (3750, 16.0), (31586, 15.75), ...]
=> shared-code bug in the forward (not weights, not CUDA-only).
Verified matching HF semantics: hyper-connection mixer/inject, PLE gate (signed sqrt + sigmoid),
PLE placement (ple_layer_ids are 1-based -> layer index 1), residual order, final mixer.
Next suspects: GatedDeltaNet state update (30 of 40 layers) or SparseMoeBlock combine.
Next step: dump per-layer hidden states from both sides and find the first diverging layer.

## Speed (bench on the 5090, Q4, ple host)
prefill 345 tok/s, decode 27.8 tok/s (was 12 / 5.7 before the hc_mix + topk fixes).
Decode is launch-bound (~730 kernels/token, 6.4 us host each) -> CUDA graphs is the next big win.
REMOVE OCTALLM_SYNC_EACH/LAUNCH_STATS/TIME_EACH debug hooks from production paths.

## Update: bisect per layer + per stage (HF reference on the same instance)

Reference: `/root/hf_ref.py` (logits) and `/root/hf_layers.py` (41 hidden states, 8192 dims each
= the 4-stream hyper state) using `transformers` 5.27 + torch 2.15 CPU on 472 GB RAM.

Engine dumps: `OCTALLM_DUMP_LAYERS=<dir>` (per-layer hyper state) and
`OCTALLM_DUMP_PARTS=<dir>` (layer-0 intermediates).

### Verified CORRECT against HF (cosine on the real checkpoint)
| stage | cosine |
|---|---|
| initial hyper state | 0.988 |
| hyper-connection mixer (`mixed`) | 0.978 |
| injection weights (`inj`) | 0.998 |
| `in_proj_qkv` / `in_proj_b` / `in_proj_a` | 0.9999 |
| GatedDeltaNet rule (given our inputs vs HF `torch_recurrent_gated_delta_rule`) | **0.999999** |

### The remaining bug
`la_conv` (conv1d+silu output) differs between our CPU and CUDA backends:
  cos(CPU, GPU) = 0.837; token 0 matches (0.9999) but from token 1 on the GPU
  output is ~half the CPU magnitude (e.g. |cpu| token4 = 14.1 vs |gpu| = 7.35).
=> `k_conv1d_silu` state handling (shift/append or the state slice pointer) is wrong,
   while CPU matches the formula exactly (checked: cos(la_norm, formula) = 1.000000 on CPU).
   Consequence: attention branch output ~1.66x off -> layer-0 hyper state wrong -> garbage logits.

### Next concrete step
Unit-test `k_conv1d_silu` against the CPU `conv1d_silu` on synthetic data (channels=8192,
k=4, dilation=1, 5 tokens, zero state), and check the state slice offset for state_idx=0 vs 1.

## 2026-12-12: the breakthrough + the last known bug

### FIXED: `Arg::F32` serialised the float *value* as an integer
```rust
Arg::F32(v) => (*v as u32 as u64)      // 1e-6 as u32 == 0 !!
// fixed:
Arg::F32(v) => (v.to_bits() as u64)
```
Every kernel float argument (attention `scale`, RMSNorm `eps`, deltanet `eps`) arrived as 0.
Consequence: attention output ~0, RMSNorm without eps -> the model emitted random multilingual
tokens. After the fix the same checkpoint produces coherent English, e.g.
  "The capital of France is" -> " the average. For the I've a single:root -"
(not yet "Paris", see below).

### REMAINING: `k_conv1d_silu` state is not persisted
Direct kernel test (tests/cuda_selftest.rs::cuda_conv1d_matches_cpu) on synthetic data,
channels=4, k=4, dilation=1, 5 tokens, zero initial state:

  t0: cpu/ref match, gpu match
  t1: correct 0.0549 | gpu 0.0250  == silu(w3 * x1) exactly
  t2: correct 0.0824 | gpu 0.0227  == silu(w3 * x2)

=> the GPU kernel sees an all-zero state on every token: the state written at the end of the
   iteration is not visible to the next iteration (the current tap `w3*x` is applied correctly).
   Effect on the model: 30 of 40 layers are linear attention, so q/k/v come from a wrong conv
   output -> quality degrades (plausible words, wrong content).
Next: instrument the state pointer (print the first 3 values after each token) or write with a
volatile store to rule out compiler dead-store elimination; check that `state_stride` and the
`off` byte offset address the same region that is read.

## Open issue (2026-12-12): server path degenerate while the CLI path is coherent

`octallm generate --raw-ids 760,6511,314,9338,369` gives coherent text
("its France, 1. 2 France"), but the same prompt through the running server
(`/v1/completions` and `/v1/chat/completions`, temperature 0, max_tokens 10)
returns the degenerate repetition "angularangularangular...".

Both use the same engine and kernels, so the difference must be in the server-side
request/engine configuration (sampling overrides for temperature=0, num_slots=16,
max_batch_tokens=8192) or in the slot/cache setup. First step to debug: run the CLI
with the server's exact flags (max_batch_tokens 8192, num_slots 16, kv int8) and
compare, then log the sampling parameters actually used for a request.

## 2026-12-12 (late): the quality bug is in the PLE path

Bisect at real dimensions (CPU backend vs HF hidden states, corrected off-by-one):
  layer 0: cos 0.990  <- MATCHES
  layer 1: cos 0.311  <- diverges (|hyper| 38.0 vs HF 13.7); layer 1 is the PLE layer
The n-gram ids themselves are CORRECT: the engine's ids match a from-scratch Python
implementation of the HF hashing exactly (verified on the real checkpoint).
But the gathered embedding is wrong:  l1.ple_emb cos = -0.003 vs HF.
Root cause: the quantised PLE cache `ple.octq` contains the wrong rows.
Verified independently in Python (no engine involved): gathering the same ids straight
out of ple.octq gives cos -0.019 against HF, and reproduces the engine's wrong values
(0.2529, -0.0843, 0.2529, ...) whereas the checkpoint rows give (-0.1973, 0.2314, ...).
=> `quantize_ple_table` writes rows in the wrong order (or maps shards wrongly).
Note: removing ple.octq (bf16-shard path, which is verified correct) did NOT fix the
degenerate output, so there is at least one further bug in the PLE/forward path.

Next concrete steps:
1. Compare the built ple.octq row-by-row against the checkpoint shards in Python to find
   the exact mapping error in quantize_ple_table (row permutation? shard permutation?).
2. Rebuild the cache, then re-run the layer bisect: layer 1 should reach cos > 0.99.
3. Then re-check the final logits against HF (target token 11751 " Paris").

## 2026-12-12: PLE cache bug ROOT CAUSE (quality blocker) - FIXED

`quantize_ple_table` aligned the payload with `pad = (64 - pos % 64) % 64` before
writing it, but `OctqWriter::finish` unconditionally sets `data_off = 16 + header_len`.
For the PLE table that meant the header advertised a data offset 48 bytes before the
real payload, so every gather read shifted garbage (NaN / constant rows) - the whole
PLE contribution was noise, layer 1 exploded and the model degenerated.

Fix: no padding (the payload must start right after the header, which is what
`finish` records). Guarded by `debug_assert_eq!(data_off, 16 + header_len)`.

Reproduction: `cargo test -p octallm-engine --release --test ple_roundtrip`
- it quantises the tiny model's PLE shards, loads the cache back and compares rows
- before the fix: relative L2 = NaN, worst row error 1.1e8
- after:   relative L2 = 0.053 (int4 quantisation noise), test passes in ~10 ms

Note: the weights cache was never affected (its payload starts exactly at the header
end), which is why only the PLE path was wrong.

Next: rebuild the PLE cache on the GPU host (`octallm quantize --quant q4 --ple-quant q4`)
and re-check the logits against HF (target: token 11751 " Paris").
