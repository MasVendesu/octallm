# Reference testing kit (tiny `qwen4_moe` checkpoint + HF reference dump)

Two pieces:

1. **`/root/octallm/tools/tiny-model`** — Rust binary that writes a tiny,
   randomly initialised checkpoint with the same tensor names / shape formulas as
   `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`
   (`Qwen4MoeForConditionalGeneration`, `qwen4_moe`).
2. **`/root/octallm/python/ref_dump.py`** — runs the official HF `transformers`
   implementation (from the local checkout `/tmp/tf-main`, *not* pip installed)
   on that checkpoint and dumps reference numbers to JSON.

## Generate the tiny checkpoint

```bash
cd /root/octallm
CARGO_TARGET_DIR=/tmp/tiny-target cargo run -p tiny-model --release -- \
    --out /root/octallm/models/tiny --seed 1234
```

Output: `model.safetensors` (hand-written; BF16 except the three I64 n-gram
buffers), `config.json`, and the four tokenizer/generation files copied verbatim
from `/tmp/modelref`. The run is deterministic: same `--seed` ⇒ byte-identical
`safetensors`.

Tiny shape summary (h=64, 4 layers, 3×linear_attention + 1×indexed_attention):

| item | value |
| --- | --- |
| checkpoint tensors | 151 (148 BF16 + 3 I64) |
| HF runtime state-dict tensors | 144 (8 n-gram shards concatenated on load) |
| parameters | 32,312,232 |
| n-gram attention heads | 16 (3−1)×8, head dim 4 |
| n-gram vocab | 16 primes after 999 → total 16826, padded 16896 |
| n-gram shards | 8 × `[2112, 4]` BF16 (`ngram_embedding.shard_{k}.weight`) |
| harness prompt | `[40, 1183, 264, 1407, 248046, 40, 1183, 2319]` |

## Run the reference dump

```bash
/root/octallm/python/run_ref.sh                       # defaults
# or explicitly:
/tmp/venv/bin/python /root/octallm/python/ref_dump.py \
    --model /root/octallm/models/tiny \
    --out   /root/octallm/python/out/ref.json
```

~10 s on CPU, output ≈14 MB, deterministic (two runs give a byte-identical file).

## JSON schema (`ref.json`)

```text
prompt_ids           [8 ints]                 tokens fed to the prefill forward
logits_all           [[248320 floats]]       only the FINAL position (rounded 6 dp)
logits_last          [248320 floats]          same vector as logits_all[0]
argmax               [8 ints]                 argmax at every prompt position
last_hidden_state    [64 floats]              final position, BEFORE lm_head
decode_steps         [{step, token, argmax, min, max, logits_last}]
greedy_ids           [24 ints]                generate() output including the prompt
greedy_new_ids       [16 ints]                only the new tokens
config_hash          sha256 hex               sha256 of raw config.json bytes
```

`logits_last @ lm_head.weight.T == last_hidden_state` (the refused pair is
consistent to the 6-decimal rounding), and `greedy_new_ids[0] == argmax[-1]`.

## HF route actually used

* Class: **`Qwen4MoeForConditionalGeneration`** (full multimodal class; vision
  tower is loaded but never executed since no `pixel_values` are passed).
* `Qwen4MoeForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32,
  use_kernels=False)`, CPU, `torch.set_grad_enabled(False)`, `torch.manual_seed(0)`.
* Transformers version: `5.28.0.dev0` from `/tmp/tf-main/src`
  (`sys.path.insert(0, "/tmp/tf-main/src")`), torch `2.15.0+cpu`.
* The 8 `ngram_embedding.shard_*.weight` keys are concatenated into
  `ngram_embedding.weight` by transformers' conversion mapping
  (`conversion_mapping.py`, model_type `qwen4_moe_text` → `qwen4_exp_text`).
  The checkpoint's fused `mlp.experts.gate_up_proj` / `mlp.experts.down_proj`
  tensors load directly. All 144 runtime tensors were verified to match the
  checkpoint exactly (no missing/unexpected keys).
* `causal_conv1d` / `flash-linear-attention` reference PyTorch fallbacks are used
  (the first-party kernels are not installed); this is the same math, slower.

## Deviations / decisions worth knowing

1. **`use_kernels=False` is mandatory** in this transformers build: the default
   tries to download hub kernels and raises
   `ValueError: Kernels are not available...` when the `kernels` package is
   missing. With `use_kernels=False` everything runs through the reference
   PyTorch paths.
2. **`linear_attn.norm.weight = 1.0`, not 0.0.** The task brief's blanket rule
   "all `*norm*.weight` are 0.0 because the reference uses `(1 + w)`" does not
   hold for `Qwen4MoeTextRMSNormGated`: it uses the weight *directly*
   (`hidden = weight * hidden`) and HF initialises it to ones. Writing 0.0 there
   would zero every linear-attention block's output and make the delta-rule path
   numerically untestable. All other RMSNorm-style weights (`hc_norm`, `q_norm`,
   `k_norm`, `q_layernorm`, `k_layernorm`, PLE norms) are 0.0 = identity under
   `(1 + w)`.
3. **Vision `nn.LayerNorm` weights = 1.0, biases = 0.0** (same reasoning: HF
   `LayerNorm` identity is weight 1 / bias 0; the brief's "0 for norms" would
   zero the vision tower).
4. **`text_config.model_type: "qwen4_moe_text"`** is included in `config.json`
   (as in the real checkpoint) even though the brief's list omitted it; it is
   needed for the n-gram shard concatenation conversion to be found.
5. Experts are stored **fused** (3-D `gate_up_proj` / `down_proj`) exactly like
   the real checkpoint. Note `model.save_pretrained()` would split them into
   per-expert tensors; both layouts load, but the reference checkpoint layout
   here follows the real repository.
6. Initialisation is benign: N(0, 0.02) matmuls/embeddings,
   `A_log = log(U(0.01, 16))`, `dt_bias = 1`, PLE `conv1d` zero, biases zero,
   all values finite; logits stay small (max |logit| ≈ 0.41) and the recurrent
   state stays bounded over the 16-token greedy generation.
