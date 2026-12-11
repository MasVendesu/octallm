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
