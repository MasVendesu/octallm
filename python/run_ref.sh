#!/usr/bin/env bash
# Run the reference dump against the tiny checkpoint using the /tmp/venv Python
# environment (torch CPU + local transformers checkout at /tmp/tf-main).
#
#   ./run_ref.sh [MODEL_DIR] [OUT_JSON]
#
# Defaults:
#   MODEL_DIR=/root/octallm/models/tiny
#   OUT_JSON=/root/octallm/python/out/ref.json
set -euo pipefail

VENV="${VENV:-/tmp/venv}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${1:-/root/octallm/models/tiny}"
OUT_JSON="${2:-${SCRIPT_DIR}/out/ref.json}"

# shellcheck disable=SC1091
source "${VENV}/bin/activate"

echo "[run_ref] model=${MODEL_DIR}" >&2
echo "[run_ref] out=${OUT_JSON}" >&2
exec python "${SCRIPT_DIR}/ref_dump.py" --model "${MODEL_DIR}" --out "${OUT_JSON}"
