# GPU checklist (first run)

Run through this once on the target machine (RTX PRO 6000 / Blackwell, or any
`sm_80+` GPU). It takes about a minute.

## 0. Driver

```bash
nvidia-smi            # driver must support the GPU's compute capability
```

The binary embeds PTX for `sm_86`, `sm_90` and `sm_120`; the driver JITs it. For an
RTX PRO 6000 you want a driver recent enough for `sm_120` (CUDA 12.8+ / driver 570+).
If the embedded PTX is rejected, the engine falls back to NVRTC (then a
`libnvrtc.so` must be installed, e.g. `pip install nvidia-cuda-nvrtc-cu12`).

## 1. Build

```bash
cargo build --release            # CUDA is a default feature; no toolkit needed
./target/release/octallm info --model <model dir>
```

`info` on the real checkpoint should print:

```
layers:           40 (30 linear-attention, 10 indexed-attention)
parameters:       55.342B total, ~3.126B active/token
ngram (PLE):      1 layers [1], 160003584 rows x 128 (38.15 GiB bf16)
```

## 2. Kernel self-test (CPU vs GPU, whole model)

Needs the tiny test checkpoint that ships in `models/tiny`:

```bash
cargo test -p octallm-engine --release --features cuda --test cuda_selftest -- --nocapture
```

Expected output: every layer finite, per-layer `max|diff|` in the 1e-3..1e-2 range
(bf16 vs f32), final logits close, and **the same greedy argmax on CPU and CUDA**.
If a layer blows up (diff on the order of the activation scale), a kernel is broken —
please report the layer index and the numbers.

## 3. Quantize once (reads the full 112 GiB checkpoint)

```bash
./target/release/octallm quantize --model <model dir> --quant q4 --ple-quant q4
```

This writes `<model dir>/octallm-cache/{weights.octq, ple.octq, meta.json}`.
Q4 sizes: `weights.octq` ≈18 GB, `ple.octq` ≈10 GB. Q8: ≈36 GB + ≈20 GB.
It takes roughly 10-40 minutes depending on disk speed.

## 4. Benchmark

```bash
./target/release/octallm bench --model <model dir> --device cuda --quant q4 \
    --ple-device device --batch 16 --prompt-len 512 --gen-len 128
```

Note the "pure decode" tok/s. Try `--batch 1`, `8`, `16`, `32`, `64` to find the
aggregate-throughput sweet spot for your workload.

## 5. Serve

```bash
./target/release/octallm serve --model <model dir> --device cuda --quant q4 \
    --ple-quant q4 --ple-device device --max-num-seqs 64 --max-batch-tokens 4096 \
    --num-blocks 65536
curl localhost:8000/v1/models
curl localhost:8000/metrics | grep -E 'decode_tps|generated_tokens'
```

## Long context (1 M in / 128 K out)

```bash
./target/release/octallm serve --model <dir> --device cuda --quant q4 --ple-quant q4 \
  --ple-device device --max-num-seqs 1 --max-batch-tokens 8192 --max-prefill-chunk 4096 \
  --max-seq-len 1131072 --num-blocks 72000
```

Expect (Q4, one request): prefill of 1 M tokens ≈ 4–8 min (compute-bound), decode at
1.1 M context ≈ 350–500 tok/s, i.e. a full 128 K-token answer in ≈ 10–15 min total.
Memory: ~53 GB. Two such requests fit (~79 GB); three do not. Details and the sizing
formulas are in [CAPACITY.md](CAPACITY.md).

Verify the long-context path on the tiny model first (it exercises selection with a
40-token prompt, which is already beyond the tiny dense limit):

```bash
cargo test -p octallm-engine --release --test tiny_ref tiny_model_matches_long_context_selection -- --nocapture
```

## If something goes wrong

| Symptom | Likely cause / fix |
|---|---|
| `no NVIDIA CUDA driver found` | driver not installed / container without `--gpus` |
| `cuModuleLoadDataEx failed: ... no kernel image` | PTX too new for the driver → install a newer driver or NVRTC fallback |
| CUDA OOM at startup | lower `--max-batch-tokens`, `--num-blocks`, or use `--ple-device host` |
| OOM while declaring `ple.octq` | use Q4 for the PLE table (`--ple-quant q4`) or `--ple-device host` |
| `context ... exceeds the QSA selection window` | lower `--max-seq-len` (≤32768) |
| Self-test: layer 0 already diverges | a projection/norm kernel bug (report numbers) |
| Self-test: first indexed layer diverges | QSA/attention kernel bug |
| Self-test: only MoE layers diverge | `k_moe_*` kernel bug |
