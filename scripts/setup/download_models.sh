#!/usr/bin/env bash
# Download the base model. Usage: bash scripts/setup/download_models.sh [HF_HOME]
# On a cluster, run it on a node with internet access and HF_HOME in shared storage.
set -euo pipefail
export HF_HOME="${1:-${HF_HOME:-$HOME/.cache/huggingface}}"
mkdir -p "$HF_HOME"
PY=${PY:-python3}
command -v hf >/dev/null || $PY -m pip install -q --user "huggingface_hub[cli]"
for m in Qwen/Qwen3-VL-2B-Instruct; do
  echo "== $m -> $HF_HOME"; hf download "$m" --exclude "*.pt" >/dev/null && echo "ok $m"
done
du -sh "$HF_HOME" 2>/dev/null
