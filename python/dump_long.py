#!/usr/bin/env python3
"""Reference logits for a >dense-limit prompt (exercises QSA selection + pooling)."""
import sys, json
import numpy as np, torch
sys.path.insert(0, "/tmp/tf-main/src")
from transformers import Qwen4MoeForConditionalGeneration

torch.set_grad_enabled(False)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    "/root/octallm/models/tiny", dtype=torch.float32, use_kernels=False).eval()
ids = [40, 1183, 264, 1407, 248046, 40, 1183, 2319, 17, 555, 900, 23, 771, 88, 1444, 3001,
       42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65]
t = torch.tensor([ids])
out = model(input_ids=t, use_cache=False)
logits = out.logits[0].float().numpy()
np.asarray(logits, dtype=np.float32).tofile("/root/octallm/python/out/long.bin")
argmax = logits.argmax(-1).tolist()
json.dump({"ids": ids, "argmax": argmax}, open("/root/octallm/python/out/long_meta.json", "w"))
print("len", len(ids), "last argmax", argmax[-1], "max|logit|", float(np.abs(logits).max()))
