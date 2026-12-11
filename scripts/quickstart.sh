#!/usr/bin/env bash
# One-shot helper for a first GPU run.
#
#   scripts/quickstart.sh <model_dir> [q4|q8]
#
# 1) builds the release binary, 2) prints the geometry, 3) builds the quantized
# cache if missing, 4) runs the CPU<->GPU self-test, 5) benchmarks batch 1/16/64,
# 6) starts the OpenAI server on :8000.
set -euo pipefail

MODEL="${1:?usage: quickstart.sh <model_dir> [q4|q8]}"
QUANT="${2:-q4}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/target/release/octallm"

echo "== building (release) =="
(cd "$ROOT" && cargo build --release)

echo "== geometry =="
"$BIN" info --model "$MODEL"

if [ ! -f "$MODEL/octallm-cache/weights.octq" ]; then
    echo "== quantizing ($QUANT) — reads the full checkpoint once =="
    "$BIN" quantize --model "$MODEL" --quant "$QUANT" --ple-quant "$QUANT"
fi

echo "== CUDA self-test (CPU vs GPU, tiny model) =="
(cd "$ROOT" && cargo test -p octallm-engine --release --features cuda --test cuda_selftest -- --nocapture) || {
    echo "self-test FAILED — do not serve yet; see docs/GPU_CHECKLIST.md"; exit 1; }

echo "== benchmarks =="
for b in 1 16 64; do
    echo "--- batch=$b"
    "$BIN" bench --model "$MODEL" --device cuda --quant "$QUANT" --ple-device device \
        --batch "$b" --prompt-len 512 --gen-len 128 2>&1 | grep -E "prefill:|decode:|total:"
done

echo "== serving on :8000 =="
exec "$BIN" serve --model "$MODEL" --device cuda --quant "$QUANT" --ple-device device \
    --host 0.0.0.0 --port 8000 --max-num-seqs 64 --max-batch-tokens 4096 \
    --max-prefill-chunk 1024 --max-seq-len 32768 --num-blocks 65536
