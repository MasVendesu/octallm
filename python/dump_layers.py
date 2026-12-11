#!/usr/bin/env python3
"""Dump per-layer hidden states for a single-token forward of the tiny model."""
import sys, json
import numpy as np, torch
sys.path.insert(0, "/tmp/tf-main/src")
from transformers import Qwen4MoeForConditionalGeneration

torch.set_grad_enabled(False)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    "/root/octallm/models/tiny", dtype=torch.float32, use_kernels=False).eval()
ids = torch.tensor([[40]])
out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
hs = out.hidden_states
print("num hidden states:", len(hs), "shapes:", [tuple(h.shape) for h in hs])
data = {f"layer_{i}": h[0, 0].float().numpy().tolist() for i, h in enumerate(hs)}
data["final_logits_top"] = torch.topk(out.logits[0, 0].float(), 5).indices.tolist()
json.dump(data, open("/root/octallm/python/out/layers.json", "w"))
print("final logits top5:", data["final_logits_top"])
