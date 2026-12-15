#!/usr/bin/env bash
# Ask a trained planner for the demo task's plan with vLLM (local GPU).
#
#   scripts/demo/model_plan.sh --model DIR --variant main|privileged|blind [--out FILE] [--results-dir DIR]
#
#   --model        merged model directory
#   --variant      prompt variant the model was trained with
#   --out          default scripts/demo/data/model_plan.json (read by run_demo.sh --plan model --replan)
#   --results-dir  where the runner writes <row>/predictions.jsonl (default: a temp dir)
#
# PTW_ML_PY selects the Python with the pinned vLLM stack (default .venv/bin/python).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$REPO/scripts/demo/data"
PY="${PTW_ML_PY:-$REPO/.venv/bin/python}"
MODEL=""
VARIANT=""
OUT="$DATA/model_plan.json"
RESULTS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --results-dir) RESULTS="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[[ -n "$MODEL" && -n "$VARIANT" ]] || { echo "--model and --variant are required" >&2; exit 2; }
[[ -d "$MODEL" ]] || { echo "no model directory $MODEL" >&2; exit 2; }
"$PY" -c "import vllm" 2>/dev/null || { echo "$PY has no vllm (set PTW_ML_PY)" >&2; exit 2; }
RESULTS="${RESULTS:-$(mktemp -d /tmp/ptw_demo_run.XXXXXX)}"

ROW="demo_$(basename "$MODEL")_${VARIANT}"
cd "$REPO"
"$PY" -m ptw.eval.runners vllm --tasks "$DATA/task.jsonl" --row "$ROW" --model "$MODEL" \
  --prompt-variant "$VARIANT" --results-dir "$RESULTS"

"$PY" - "$RESULTS/$ROW/predictions.jsonl" "$OUT" "$MODEL" "$VARIANT" <<'PYEOF'
import json, sys
from pathlib import Path

preds_path, out, model, variant = sys.argv[1:5]
preds = [json.loads(ln) for ln in Path(preds_path).read_text().splitlines() if ln.strip()]
assert len(preds) == 1, f"expected one prediction, found {len(preds)}"
p = preds[0]
rec = {
    "task_id": p["task_id"],
    "output": p["raw_text"],
    "plan": p["plan"],
    "parse_error": p["parse_error"],
    "stop_reason": p["stop_reason"],
    "model": Path(model).name,
    "prompt_variant": variant,
}
Path(out).write_text(json.dumps(rec, indent=1) + "\n")
print(f"[model_plan] {out}: parse_error={p['parse_error']}")
print(p["raw_text"])
PYEOF
