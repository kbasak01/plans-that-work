#!/bin/bash
# Score existing predictions on a MoveIt pool (rows from the API runner or the feedback loop).
#
#   sbatch slurm/score.sbatch <row> <tasks> [<row> <tasks> ...]
#SBATCH --job-name=ptw-score
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh" || exit 1
PY=/opt/venv/bin/python
JOB=${SLURM_JOB_ID:-manual}
WORKERS=${EVAL_WORKERS:-12}
DOMAIN_BASE=${EVAL_DOMAIN_BASE:-$(( ${SLURM_JOB_ID:-$$} % 90 ))}   # worker i: ROS_DOMAIN_ID (base + i) mod 102
EXPECT_CLASS=${SCORE_EXPECT_CLASS:-}

if [ "$#" -eq 0 ] || [ $(( $# % 2 )) -ne 0 ]; then
  echo "usage: sbatch slurm/score.sbatch <row> <tasks> [<row> <tasks> ...] (pairs; got $# argument(s))" >&2; exit 1
fi
ROWS=(); TASKS=(); declare -A SEEN=(); bad=0
while [ "$#" -gt 0 ]; do
  R=$1; A=$2; shift 2
  case "$R" in
    "" | . | .. | */*) echo "bad row name '$R' (a plain directory name under $G/results)" >&2; bad=1; continue ;;
  esac
  if [ -n "${SEEN[$R]:-}" ]; then echo "row $R given twice" >&2; bad=1; continue; fi
  SEEN[$R]=1
  case "$A" in
    /*) T=$A ;;
    "" | */*) echo "task file '$A' for $R: give an absolute path or a split name under $G/data" >&2; bad=1; continue ;;
    *) T=$G/data/${A%.jsonl}.jsonl ;;
  esac
  [ -s "$T" ] || { echo "no task file $T (row $R)" >&2; bad=1; }
  [ -s "$G/results/$R/predictions.jsonl" ] || { echo "no predictions $G/results/$R/predictions.jsonl (row $R)" >&2; bad=1; }
  ROWS+=("$R"); TASKS+=("$T")
done
[ "$bad" = 0 ] || { echo "refusing: fix the arguments above; nothing was scored" >&2; exit 1; }

REC=$(ptw_host_record "$JOB" "score") || { echo "lscpu failed; cannot record the CPU class" >&2; exit 1; }
CLASS=$(ptw_cpu_slug "$(printf '%s\n' "$REC" | ptw_host_model)")
if [ -n "$EXPECT_CLASS" ] && [ "$CLASS" != "$EXPECT_CLASS" ]; then
  echo "this node is CPU class '${CLASS:-unknown}', SCORE_EXPECT_CLASS is '$EXPECT_CLASS'; nothing was written" >&2
  exit 1
fi
for i in "${!ROWS[@]}"; do ptw_host_guard "$G/results/${ROWS[$i]}" "$CLASS" || exit 1; done
for i in "${!ROWS[@]}"; do
  ptw_host_init "$G/results/${ROWS[$i]}" "$JOB" "score row ${ROWS[$i]} tasks ${TASKS[$i]}" || exit 1
done
LOGDIR=$G/runs/score; mkdir -p "$LOGDIR" "$G/cache"
VCACHE=$G/cache/verdicts_eval_${CPU_CLASS}.jsonl
echo "host $PTW_HOST, CPU class $CPU_CLASS; eval verdict cache $VCACHE; workers $WORKERS, domain base $DOMAIN_BASE"
echo "rows ${ROWS[*]} code $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null))"

ROS_LOG=/tmp/ptw_ros_log_${USER}_$JOB; mkdir -p "$ROS_LOG"; export APPTAINERENV_ROS_LOG_DIR=$ROS_LOG
export TMPDIR=/tmp/ptw_tmp_${USER}_$JOB APPTAINER_TMPDIR=/tmp/ptw_tmp_${USER}_$JOB; mkdir -p "$TMPDIR"
SOCK=/tmp/ptw_${USER}_$JOB.sock
POOL=""; SCORER=""
cleanup() {
  set +e   # cleanup runs to the end whatever fails
  [ -n "$SCORER" ] && kill "$SCORER" 2>/dev/null   # a scancel'd job must not keep scoring
  [ -n "$POOL" ] && kill "$POOL" 2>/dev/null   # pool serve exits on SIGTERM and stops its workers
  sleep 5
  pkill -u "$USER" -f "ptw.verifier.cli serve .*$SOCK" 2>/dev/null   # in case apptainer did not pass SIGTERM on
  wait 2>/dev/null
  du -sm "$ROS_LOG" > "$LOGDIR/ros_log_$JOB.du" 2>/dev/null; rm -rf "$ROS_LOG" "$SOCK" "$TMPDIR"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

ptw_exec "$PY" -m ptw.verifier.cli serve --workers "$WORKERS" --socket "$SOCK" --domain-base "$DOMAIN_BASE" \
  --cache "$VCACHE" > "$LOGDIR/pool_$JOB.log" 2>&1 & POOL=$!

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

RC=0
for i in "${!ROWS[@]}"; do
  R=${ROWS[$i]}; T=${TASKS[$i]}; P=$G/results/$R/predictions.jsonl
  echo "$(date +%T) score $R (tasks $T sha256 $(sha256sum "$T" | cut -c1-16), predictions sha256" \
    "$(sha256sum "$P" | cut -c1-16))"
  ptw_exec "$PY" -m ptw.eval.score --tasks "$T" --predictions "$P" --row "$R" \
    --backend moveit --socket "$SOCK" --workers "$WORKERS" --results-dir "$G/results" \
    > "$G/results/$R/score_$JOB.log" 2>&1 & SCORER=$!
  if wait "$SCORER"; then
    SCORER=""; tail -5 "$G/results/$R/score_$JOB.log"
  else
    SCORER=""; echo "scorer failed for $R; see $G/results/$R/score_$JOB.log" >&2; RC=1
  fi
done
echo "$(date +%T) DONE rc=$RC"
exit "$RC"
