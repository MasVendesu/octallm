#!/usr/bin/env python3
"""Hook every interesting sub-module of layer 0 and dump its output."""
import sys, json
import torch
sys.path.insert(0, "/tmp/tf-main/src")
from transformers import Qwen4MoeForConditionalGeneration

torch.set_grad_enabled(False)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    "/root/octallm/models/tiny", dtype=torch.float32, use_kernels=False).eval()
lm = model.model.language_model
layer = lm.layers[0]
parts = {}

def flat(t):
    return t.detach().float().reshape(-1)[:4096].tolist()

def hook(name):
    def f(_m, _i, out):
        if isinstance(out, tuple):
            for k, o in enumerate(out):
                if torch.is_tensor(o):
                    parts[f"{name}.{k}"] = flat(o)
        elif torch.is_tensor(out):
            parts[name] = flat(out)
    return f

for nm, mod in [
    ("emb", lm.embed_tokens),
    ("mixer", lm.hyper_connection_mixer),
    ("attn_hc", layer.attn_hyper_connection),
    ("la", layer.linear_attn),
    ("mlp_hc", layer.mlp_hyper_connection),
    ("moe", layer.mlp),
    ("shared", layer.mlp.shared_expert),
    ("router", layer.mlp.gate),
    ("experts", layer.mlp.experts),
    ("conv", layer.linear_attn.conv1d),
    ("in_qkv", layer.linear_attn.in_proj_qkv),
    ("in_z", layer.linear_attn.in_proj_z),
    ("in_b", layer.linear_attn.in_proj_b),
    ("in_a", layer.linear_attn.in_proj_a),
    ("la_norm", layer.linear_attn.norm),
    ("out_proj", layer.linear_attn.out_proj),
]:
    mod.register_forward_hook(hook(nm))

layer1 = lm.layers[1]
ple = layer1.ple
for nm, mod in [
    ("l1.ple_emb", ple.ple_embedding),
    ("l1.ple_ngram", ple.ple_embedding.ngram_embedding),
    ("l1.ple_key_proj", ple.key_proj),
    ("l1.ple_value_proj", ple.value_proj),
    ("l1.ple_norm_key", ple.norm_key),
    ("l1.ple_norm_query", ple.norm_query),
    ("l1.ple_norm_conv", ple.norm_conv),
    ("l1.ple_out", ple),
    ("l1.attn_hc", layer1.attn_hyper_connection),
    ("l1.la", layer1.linear_attn),
    ("l1.mlp_hc", layer1.mlp_hyper_connection),
    ("l1.moe", layer1.mlp),
]:
    mod.register_forward_hook(hook(nm))

ids = torch.tensor([[40]])
out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
parts["final"] = flat(out.hidden_states[-1])
json.dump(parts, open("/root/octallm/python/out/parts.json", "w"))
for k, v in parts.items():
    print(f"{k:12s} len={len(v):5d} head={[round(x,5) for x in v[:5]]}")
