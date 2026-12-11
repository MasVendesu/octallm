#!/usr/bin/env python3
"""Reference outputs for the tiny ``qwen4_moe`` checkpoint, using the official
HuggingFace ``transformers`` implementation from the local checkout at
``/tmp/tf-main`` (never pip-installed: it is imported via ``sys.path``).

Usage:
    /tmp/venv/bin/python ref_dump.py --model /root/octallm/models/tiny \
        --out /root/octallm/python/out/ref.json

What is dumped (see ``REFERENCE_SPEC`` below for the exact keys):
  (a) one full forward over the 8-token prompt with ``use_cache=True``:
      full last-position logits, argmax for every position, and the final
      hidden state (before ``lm_head``);
  (b) incremental decode of 4 fixed tokens one at a time with the KV /
      recurrent-state cache carried over from (a), dumping the last-position
      logits after each step;
  (c) greedy generation of 16 tokens from the same prompt.

Everything is run under ``torch.set_grad_enabled(False)``, in ``float32`` on
CPU, with ``torch.manual_seed(0)``, so repeated runs are deterministic.

Route used (documented for the Rust side that consumes this file):
  * ``Qwen4MoeForConditionalGeneration.from_pretrained(..., dtype=torch.float32,
    use_kernels=False)`` -- the full multimodal config/class.  The checkpoint is
    text-only (no ``pixel_values`` are passed); the vision tower is loaded but
    never executed.
  * ``use_kernels=False`` is required: this transformers build defaults to
    downloading hub kernels and hard-errors when the ``kernels`` package is
    missing.  It does not change the math (all ops fall back to reference
    PyTorch implementations, see the emitted warnings).
  * The 8 ``ngram_embedding.shard_*.weight`` checkpoint tensors are concatenated
    into ``ngram_embedding.weight`` by transformers' built-in class-name /
    model_type conversion mapping; the fused ``mlp.experts.gate_up_proj`` /
    ``mlp.experts.down_proj`` tensors load directly.
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import traceback

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TF_SRC_DEFAULT = "/tmp/tf-main/src"

PROMPT_IDS = [40, 1183, 264, 1407, 248046, 40, 1183, 2319]  # 8 fixed valid ids
DECODE_IDS = [1234, 5678, 40, 1183]                          # 4 fixed decode steps
MAX_NEW_TOKENS = 16
ROUND_DECIMALS = 6

REFERENCE_SPEC = {
    "prompt_ids": "8 token ids fed to the prefill forward",
    "logits_all": "[[...]] -- only the FINAL position's full 248320 logits; "
    "argmax covers all positions (full logits for 8 positions would be ~8M numbers)",
    "logits_last": "the same final-position vector as logits_all[0] (convenience)",
    "argmax": "argmax of the logits at each of the 8 prompt positions",
    "last_hidden_state": "final hidden state of the last prompt position (before lm_head)",
    "decode_steps": "[{step, token, logits_last, argmax, min, max}] for the 4 incremental steps",
    "greedy_ids": "model.generate(...) output INCLUDING the prompt",
    "greedy_new_ids": "only the newly generated token ids",
    "config_hash": "sha256 of the raw config.json bytes",
}


def log(msg: str) -> None:
    print(f"[ref_dump] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_model(model_dir: str):
    """Load the official HF implementation in float32 on CPU."""
    import inspect

    import torch
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    config = AutoConfig.from_pretrained(model_dir)
    assert type(config).__name__ == "Qwen4MoeConfig", type(config).__name__

    from_pretrained = Qwen4MoeForConditionalGeneration.from_pretrained
    accepts = inspect.signature(from_pretrained).parameters
    has_use_kernels = "use_kernels" in accepts or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in accepts.values()
    )

    base_kwargs = {"local_files_only": True}
    # transformers >= 5.x uses `dtype`; older releases use `torch_dtype`.
    dtype_key = "dtype" if "dtype" in accepts else "torch_dtype"
    if has_use_kernels:
        base_kwargs["use_kernels"] = False

    try:
        model = from_pretrained(model_dir, **{dtype_key: torch.float32}, **base_kwargs)
    except TypeError as exc:
        log(f"from_pretrained failed with {dtype_key}/use_kernels kwargs ({exc}); retrying")
        model = from_pretrained(model_dir, torch_dtype=torch.float32, **base_kwargs)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return config, model


def checkpoint_tensor_count(model_dir: str) -> int:
    """Number of tensors in the (single-file) safetensors checkpoint header."""
    path = os.path.join(model_dir, "model.safetensors")
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    return len([k for k in header if k != "__metadata__"])


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rounded(values) -> list:
    return [round(float(v), ROUND_DECIMALS) for v in values]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(args) -> dict:
    import torch

    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(False)

    if args.tf_src:
        sys.path.insert(0, args.tf_src)
    import transformers

    log(f"python={sys.version.split()[0]} torch={torch.__version__} "
        f"transformers={transformers.__version__} ({args.tf_src})")

    config, model = load_model(args.model)
    text_cfg = config.text_config
    vocab = int(text_cfg.vocab_size)
    param_count = sum(p.numel() for p in model.parameters())
    sd_tensor_count = len(model.state_dict())
    log(f"model=Qwen4MoeForConditionalGeneration params={param_count:,} "
        f"runtime_state_dict_tensors={sd_tensor_count} vocab={vocab}")

    prompt = torch.tensor([PROMPT_IDS], dtype=torch.long)
    assert prompt.max().item() < vocab

    # ---- (a) full forward with cache -------------------------------------
    t0 = time.time()
    out = model(prompt, use_cache=True)
    logits = out.logits[0].float()            # (8, vocab)
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError("non-finite logits in prefill")
    logits_last = logits[-1]
    argmax = [int(i) for i in logits.argmax(dim=-1).tolist()]

    # hidden state before lm_head (same forward graph, re-run for the base model)
    base_out = model.model(prompt, use_cache=True)
    last_hidden = base_out.last_hidden_state[0, -1].float()

    cache = out.cache
    log(f"prefill: logits={tuple(out.logits.shape)} cache_len={int(cache.get_seq_length())} "
        f"max|logit|={float(logits_last.abs().max()):.6f} argmax_last={argmax[-1]} "
        f"({time.time() - t0:.2f}s)")

    # ---- (b) incremental decode with the carried-over cache --------------
    decode_steps = []
    for step, token in enumerate(DECODE_IDS):
        step_out = model(torch.tensor([[token]], dtype=torch.long), cache=cache, use_cache=True)
        step_logits = step_out.logits[0, -1].float()
        if not bool(torch.isfinite(step_logits).all()):
            raise RuntimeError(f"non-finite logits at decode step {step} (token {token})")
        decode_steps.append(
            {
                "step": step,
                "token": int(token),
                "argmax": int(step_logits.argmax()),
                "min": float(step_logits.min()),
                "max": float(step_logits.max()),
                "logits_last": rounded(step_logits.tolist()),
            }
        )
        log(f"decode step {step}: token={token} min={float(step_logits.min()):.6f} "
            f"max={float(step_logits.max()):.6f} argmax={int(step_logits.argmax())} "
            f"max|logit|={float(step_logits.abs().max()):.6f}")

    # ---- (c) greedy generation -------------------------------------------
    generated = model.generate(
        prompt,
        do_sample=False,
        max_new_tokens=MAX_NEW_TOKENS,
        use_cache=True,
    )
    greedy_ids = [int(i) for i in generated[0].tolist()]
    greedy_new_ids = greedy_ids[len(PROMPT_IDS):]
    log(f"greedy: total={len(greedy_ids)} new={len(greedy_new_ids)} ids={greedy_new_ids}")

    # ---- JSON payload -----------------------------------------------------
    logits_last_list = rounded(logits_last.tolist())
    payload = {
        "reference_spec": REFERENCE_SPEC,
        "model_class": "Qwen4MoeForConditionalGeneration",
        "model_dir": os.path.abspath(args.model),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "dtype": "float32",
        "device": "cpu",
        "use_kernels": False,
        "prompt_ids": list(PROMPT_IDS),
        "decode_token_ids": list(DECODE_IDS),
        "vocab_size": vocab,
        "param_count": param_count,
        "checkpoint_tensors": checkpoint_tensor_count(args.model),
        "runtime_state_dict_tensors": sd_tensor_count,
        "logits_shape": list(out.logits.shape),
        "max_abs_logit_prefill": float(logits_last.abs().max()),
        "argmax": argmax,
        "logits_all": [logits_last_list],
        "logits_last": logits_last_list,
        "last_hidden_state": rounded(last_hidden.tolist()),
        "decode_steps": decode_steps,
        "greedy_ids": greedy_ids,
        "greedy_new_ids": greedy_new_ids,
        "config_hash": sha256_file(os.path.join(args.model, "config.json")),
        "config_hash_algorithm": "sha256 of raw config.json bytes",
    }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="tiny checkpoint directory")
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--tf-src", default=TF_SRC_DEFAULT, help="path to transformers src (default: %(default)s)")
    args = parser.parse_args()

    try:
        payload = run(args)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        size = os.path.getsize(args.out)
        print(f"[ref_dump] wrote {args.out} ({size / 1e6:.2f} MB)", file=sys.stderr, flush=True)
        print(f"[ref_dump] config_hash={payload['config_hash']}", file=sys.stderr, flush=True)
        print(f"[ref_dump] max|logit|={payload['max_abs_logit_prefill']:.6f}", file=sys.stderr, flush=True)
        print(f"[ref_dump] argmax={payload['argmax']}", file=sys.stderr, flush=True)
        print(f"[ref_dump] greedy_new_ids={payload['greedy_new_ids']}", file=sys.stderr, flush=True)
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
