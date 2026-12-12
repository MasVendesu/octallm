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
