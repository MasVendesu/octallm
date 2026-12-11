#!/usr/bin/env python3
"""Capture gated-delta-rule inputs and output from the reference for layer 0."""
import sys, json
import numpy as np, torch
sys.path.insert(0, "/tmp/tf-main/src")
import transformers.models.qwen4_moe.modeling_qwen4_moe as M
from transformers import Qwen4MoeForConditionalGeneration

cap = {}
orig = M.torch_chunk_gated_delta_rule

def wrap(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
         use_qk_l2norm_in_kernel=False, **kw):
    out = orig(query, key, value, g=g, beta=beta, chunk_size=chunk_size,
               initial_state=initial_state, output_final_state=output_final_state,
               use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
    cap.setdefault("q", []).append(query.detach().clone())
    cap.setdefault("k", []).append(key.detach().clone())
    cap.setdefault("v", []).append(value.detach().clone())
    cap.setdefault("g", []).append(g.detach().clone())
    cap.setdefault("beta", []).append(beta.detach().clone())
    cap.setdefault("out", []).append(out[0].detach().clone())
    return out

M.torch_chunk_gated_delta_rule = wrap
# the class references the module-level symbol, so patch again after import of model module
torch.set_grad_enabled(False)
model = Qwen4MoeForConditionalGeneration.from_pretrained(
    "/root/octallm/models/tiny", dtype=torch.float32, use_kernels=False).eval()
M.__dict__["torch_chunk_gated_delta_rule"] = wrap
ids = torch.tensor([[40]])
with torch.no_grad():
    model(input_ids=ids, use_cache=False)
print("captured layers:", len(cap.get("q", [])))
import struct
def save(name, arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    a.tofile(f"/root/octallm/python/out/delta0_{name}.bin")
    return list(a.shape)
shapes = {
  "q": save("q", cap["q"][0][0,0].numpy()),
  "k": save("k", cap["k"][0][0,0].numpy()),
  "v": save("v", cap["v"][0][0,0].numpy()),
  "g": save("g", cap["g"][0][0,0].numpy()),
  "beta": save("beta", cap["beta"][0][0,0].numpy()),
  "out": save("out", cap["out"][0][0,0].numpy()),
}
json.dump(shapes, open("/root/octallm/python/out/delta0_shapes.json","w"))
print("q", cap["q"][0].shape, "g", cap["g"][0].shape, "out head", cap["out"][0][0,0,0,:4].tolist())
