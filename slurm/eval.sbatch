#!/bin/bash
# Generate predictions with vLLM for one model on one or more splits, then score them on a MoveIt pool.
#
#   sbatch slurm/eval.sbatch <row> <model-dir> <variant> [split ...]
#     <row>      results row; with several splits it must contain {split}, e.g. sft_main_{split}
#     <variant>  blind | main | privileged
#     split      $G/data/<split>.jsonl; default: test heldout_large heldout_human
#   EVAL_MERGE_ADAPTER=<checkpoint> EVAL_MERGE_BASE=<merged SFT model> merges a LoRA checkpoint into <model-dir> first.
#SBATCH --job-name=ptw-eval
#SBATCH --gres=gpu:rtxa5000:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
set -uo pipefail   # no -e: failures are reported per step below
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh" || exit 1
ROW_T=${1:?row}; MODEL=${2:?model dir}; VARIANT=${3:?variant}; shift 3
case "$VARIANT" in blind|main|privileged) ;; *) echo "variant must be blind, main or privileged, got $VARIANT" >&2; exit 1 ;; esac
SPLITS=("$@"); [ ${#SPLITS[@]} -gt 0 ] || SPLITS=(test heldout_large heldout_human)
if [ ${#SPLITS[@]} -gt 1 ] && [[ $ROW_T != *"{split}"* ]]; then
  echo "several splits (${SPLITS[*]}) need {split} in the row name, got $ROW_T" >&2; exit 1
fi
for S in "${SPLITS[@]}"; do
  [ -s "$G/data/$S.jsonl" ] || { echo "no task file $G/data/$S.jsonl" >&2; exit 1; }
done
MERGE_ADAPTER=${EVAL_MERGE_ADAPTER:-}; MERGE_NEEDED=0
if [ -n "$MERGE_ADAPTER" ]; then
  [ -n "${EVAL_MERGE_BASE:-}" ] && [ -d "$EVAL_MERGE_BASE" ] || { echo "EVAL_MERGE_ADAPTER needs EVAL_MERGE_BASE (an existing model dir)" >&2; exit 1; }
  [ -s "$MERGE_ADAPTER/adapter_model.safetensors" ] || { echo "no adapter_model.safetensors in $MERGE_ADAPTER" >&2; exit 1; }
  [ -z "${EVAL_MERGE_RUN_DIR:-}" ] || [ -d "$EVAL_MERGE_RUN_DIR" ] || { echo "EVAL_MERGE_RUN_DIR $EVAL_MERGE_RUN_DIR not found" >&2; exit 1; }
  ADAPTER_SHA=$(sha256sum "$MERGE_ADAPTER/adapter_model.safetensors" | cut -d' ' -f1)
  if [ -d "$MODEL" ]; then
    [ "$(cat "$MODEL/merged_from_adapter.sha256" 2>/dev/null)" = "$ADAPTER_SHA" ] || {
      echo "model dir $MODEL exists but was not merged from $MERGE_ADAPTER (merged_from_adapter.sha256 differs or is missing)" >&2; exit 1; }
    echo "reusing $MODEL (merged from this adapter, sha256 ${ADAPTER_SHA:0:16})"
  else
    MERGE_NEEDED=1
  fi
fi
[ -d "$MODEL" ] || [ "$MERGE_NEEDED" = 1 ] || { echo "model dir $MODEL not found" >&2; exit 1; }
PY=/opt/venv/bin/python
JOB=${SLURM_JOB_ID:-manual}
WORKERS=${EVAL_WORKERS:-12}
DOMAIN_BASE=${EVAL_DOMAIN_BASE:-$(( ${SLURM_JOB_ID:-$$} % 90 ))}   # worker i: ROS_DOMAIN_ID (base + i) mod 102
LOGDIR=$G/runs/eval; mkdir -p "$LOGDIR" "$G/cache" "$G/results"
row_of() { printf '%s' "${ROW_T//\{split\}/$1}"; }

for S in "${SPLITS[@]}"; do
  R=$(row_of "$S"); mkdir -p "$G/results/$R"
  ptw_host_init "$G/results/$R" "$JOB" "eval row $R split $S variant $VARIANT model $MODEL" || exit 1
done
VCACHE=$G/cache/verdicts_eval_${CPU_CLASS}.jsonl
echo "host $PTW_HOST, CPU class $CPU_CLASS; eval verdict cache $VCACHE; workers $WORKERS, domain base $DOMAIN_BASE"
echo "model $MODEL variant $VARIANT splits ${SPLITS[*]} code $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null))"

ROS_LOG=/tmp/ptw_ros_log_${USER}_$JOB; mkdir -p "$ROS_LOG"; export APPTAINERENV_ROS_LOG_DIR=$ROS_LOG
export TMPDIR=/tmp/ptw_tmp_${USER}_$JOB APPTAINER_TMPDIR=/tmp/ptw_tmp_${USER}_$JOB; mkdir -p "$TMPDIR"
SOCK=/tmp/ptw_${USER}_$JOB.sock
POOL=""; RUNNER=""
cleanup() {
  [ -n "$RUNNER" ] && kill "$RUNNER" 2>/dev/null   # a cancelled job must not keep generating
  [ -n "$POOL" ] && kill "$POOL" 2>/dev/null   # pool serve exits on SIGTERM and stops its workers
  sleep 5
  pkill -u "$USER" -f "ptw.verifier.cli serve .*$SOCK" 2>/dev/null   # in case apptainer did not pass SIGTERM on
  wait 2>/dev/null
  du -sm "$ROS_LOG" > "$LOGDIR/ros_log_$JOB.du" 2>/dev/null; rm -rf "$ROS_LOG" "$SOCK" "$TMPDIR"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

if [ "$MERGE_NEEDED" = 1 ]; then
  MTMP=$MODEL.merging_$JOB
  RUN_DIR_ARGS=(); [ -n "${EVAL_MERGE_RUN_DIR:-}" ] && RUN_DIR_ARGS=(--run-dir "$EVAL_MERGE_RUN_DIR")
  echo "$(date +%T) merge $MERGE_ADAPTER onto $EVAL_MERGE_BASE -> $MODEL"
  if ptw_exec "$PY" -m ptw.train.merge --adapter "$MERGE_ADAPTER" --base "$EVAL_MERGE_BASE" --out "$MTMP" \
       --device cuda "${RUN_DIR_ARGS[@]}" > "$LOGDIR/merge_$JOB.log" 2>&1 && [ -s "$MTMP/merge_provenance.json" ]; then
    echo "$ADAPTER_SHA" > "$MTMP/merged_from_adapter.sha256"
    mv -T "$MTMP" "$MODEL" || { echo "could not move $MTMP to $MODEL" >&2; exit 1; }
    tail -1 "$LOGDIR/merge_$JOB.log"
  else
    echo "merge failed; see $LOGDIR/merge_$JOB.log (nothing generated)" >&2; rm -rf "$MTMP"; exit 1
  fi
fi

ptw_exec "$PY" -m ptw.verifier.cli serve --workers "$WORKERS" --socket "$SOCK" --domain-base "$DOMAIN_BASE" \
  --cache "$VCACHE" > "$LOGDIR/pool_$JOB.log" 2>&1 & POOL=$!

RC=0; declare -A GEN_FAILED=()
for S in "${SPLITS[@]}"; do
  R=$(row_of "$S"); T=$G/data/$S.jsonl
  echo "$(date +%T) generate $R ($T, sha256 $(sha256sum "$T" | cut -c1-16))"
  ptw_exec "$PY" -m ptw.eval.runners vllm --tasks "$T" --row "$R" --model "$MODEL" --prompt-variant "$VARIANT" \
    --results-dir "$G/results" > "$G/results/$R/runner_$JOB.log" 2>&1 & RUNNER=$!
  if ! wait "$RUNNER"; then
    RUNNER=""; GEN_FAILED[$R]=1
    echo "runner failed for $R; see $G/results/$R/runner_$JOB.log (not scored: no stale predictions)" >&2; RC=1; continue
  fi
  RUNNER=""
  tail -3 "$G/results/$R/runner_$JOB.log"
done

ready=0
for _ in $(seq 120); do
  if [ -S "$SOCK" ] &&
     ptw_exec "$PY" -c "from ptw.backends.moveit_client import MoveItBackend as M; print(M('$SOCK').version())" >/dev/null 2>&1; then
    ready=1; break
  fi
  kill -0 "$POOL" 2>/dev/null || { echo "verifier pool exited; see $LOGDIR/pool_$JOB.log" >&2; exit 1; }
  sleep 5
done
[ "$ready" = 1 ] || { echo "pool not ready after 10 min; see $LOGDIR/pool_$JOB.log" >&2; exit 1; }

for S in "${SPLITS[@]}"; do
  R=$(row_of "$S"); T=$G/data/$S.jsonl
  [ -n "${GEN_FAILED[$R]:-}" ] && continue   # never score a previous job's predictions
  [ -s "$G/results/$R/predictions.jsonl" ] || { echo "no predictions for $R: not scored" >&2; RC=1; continue; }
  echo "$(date +%T) score $R"
  if ptw_exec "$PY" -m ptw.eval.score --tasks "$T" --predictions "$G/results/$R/predictions.jsonl" --row "$R" \
      --backend moveit --socket "$SOCK" --workers "$WORKERS" --results-dir "$G/results" \
      > "$G/results/$R/score_$JOB.log" 2>&1; then
    tail -5 "$G/results/$R/score_$JOB.log"
  else
    echo "scorer failed for $R; see $G/results/$R/score_$JOB.log" >&2; RC=1
  fi
done
echo "$(date +%T) DONE rc=$RC"
exit "$RC"
