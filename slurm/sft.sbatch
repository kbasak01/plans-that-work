#!/bin/bash
# SFT on one GPU, then merge the LoRA adapter for vLLM. Resubmitting resumes from the newest checkpoint.
#
#   sbatch slurm/sft.sbatch configs/train/sft_main.yaml
#SBATCH --job-name=ptw-sft
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=%x_%j.out
set -uo pipefail   # no -e: the trainer's exit code decides
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh" || exit 1
rm_job_tmp() { [ "${TMPDIR:-}" = "/tmp/ptw_tmp_${USER:-?}_${SLURM_JOB_ID:-$$}" ] && rm -rf "$TMPDIR" || true; }
trap rm_job_tmp EXIT
CFG=${1:?config}; RUN=$(basename "$CFG" .yaml); OUT=$G/runs/$RUN; MERGED=$G/models/${RUN}_merged
PY=/opt/venv/bin/python
[ -f "$MERGED/merge_provenance.json" ] && { echo "$MERGED already merged"; exit 0; }
mkdir -p "$OUT"
TRAIN=""
trap '[ -s "$OUT/trainer.pid" ] && kill -USR1 "$(cat "$OUT/trainer.pid")" 2>/dev/null' USR1
rm -f "$OUT/trainer.pid"
ptw_exec bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$OUT/trainer.pid" \
  "$PY" -m ptw.train.sft --config "/opt/ptw/$CFG" --out "$OUT" --resume & TRAIN=$!
while kill -0 "$TRAIN" 2>/dev/null; do wait "$TRAIN"; done   # a trapped USR1 interrupts wait: wait again
wait "$TRAIN"; RC=$?
case "$RC" in
  0) ;;
  75) echo "stopped by USR1 at a checkpoint ($(cat "$OUT/STOPPED" 2>/dev/null)); resubmit to resume"; exit 75 ;;
  *) echo "SFT failed: exit $RC" >&2; exit "$RC" ;;
esac
ptw_exec "$PY" -m ptw.train.merge --adapter "$OUT/final" --out "$MERGED" || { echo "merge failed" >&2; exit 1; }
echo DONE
