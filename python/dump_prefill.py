#!/usr/bin/env python3
"""Dump full per-position logits for the tiny checkpoint (all 8 prompt positions)."""
import argparse, json, sys
import numpy as np
import torch

sys.path.insert(0, "/tmp/tf-main/src")
from transformers import Qwen4MoeForConditionalGeneration

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/octallm/models/tiny")
    ap.add_argument("--out", default="/root/octallm/python/out/prefill.bin")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, use_kernels=False)
    model.eval()
    ids = torch.tensor([[40, 1183, 264, 1407, 248046, 40, 1183, 2319]])
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits[0].float().numpy()
    logits.astype(np.float32).tofile(args.out)
    top = np.argsort(-logits, axis=-1)[:, :5]
    print(json.dumps({"shape": list(logits.shape), "top5": top.tolist()}))
    # also the hidden state before lm_head
    print("done")

if __name__ == "__main__":
    main()
