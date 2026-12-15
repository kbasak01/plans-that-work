#!/bin/bash
# GRPO: one GPU serves vLLM, one trains; the job's CPUs run the verifier pool. Each job trains whole phases and
# exits at a checkpoint; resubmit (or chain with --dependency=afterany:<jobid>) to continue.
#
#   sbatch slurm/grpo.sbatch configs/train/grpo_main.yaml          # main run
#   sbatch slurm/grpo.sbatch configs/train/grpo_main.yaml pilot    # the config's pilot block
#SBATCH --job-name=ptw-grpo
#SBATCH --gres=gpu:rtxa5000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=23:30:00
#SBATCH --signal=B:USR1@1500
#SBATCH --output=%x_%j.out
set -uo pipefail   # no -e: exit codes are handled below
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh" || exit 1
CFG=${1:?config}; MODE=${2:-main}
case "$MODE" in main|pilot) ;; *) echo "mode must be main or pilot, got $MODE" >&2; exit 1 ;; esac
RUN=$(basename "$CFG" .yaml)
PY=/opt/venv/bin/python
PORT=${GRPO_PORT:-8000}
MARGIN_S=${GRPO_MARGIN_S:-1800}
LOAD_S=${GRPO_LOAD_S:-600}
if [ "$MODE" = pilot ]; then OUT=$G/runs/${RUN}_pilot; MODEFLAG=(--pilot); else OUT=$G/runs/$RUN; MODEFLAG=(); fi
mkdir -p "$OUT"
JOB=${SLURM_JOB_ID:-manual}
DOMAIN_BASE=$(( ${SLURM_JOB_ID:-$$} % 90 ))
GRPO=(-m ptw.train.grpo --config "/opt/ptw/$CFG" --output-dir "$OUT" "${MODEFLAG[@]}")

plan() { local s; s=$(ptw_exec "$PY" "${GRPO[@]}" --plan) || { echo "--plan failed" >&2; return 1; }; eval "$s"; }
plan || exit 1
echo "run $RUN mode $MODE: done step $DONE_STEP, next phase $NEXT_PHASE, finished $FINISHED, workers $WORKERS"
if [ "$POOL_FAILED" = 1 ]; then
  echo "$OUT/POOL_FAILED exists ($(cat "$OUT/POOL_FAILED" 2>/dev/null)): the verifier pool failed in an earlier job;" \
    "check its pool log, fix the pool, then remove the marker and resubmit" >&2
  exit 69
fi
[ "$FINISHED" = 1 ] && { echo "already finished"; exit 0; }
if [ "$WORKERS" = none ]; then
  echo "verifier.workers is null in $CFG: set the pool size first" >&2
  exit 1
fi
ptw_host_init "$OUT" "$JOB" "run $RUN mode $MODE" || exit 1
EXPECT=${PTW_EXPECT_CPU_CLASS:-}
if [ -n "$EXPECT" ] && ! printf '%s\n' "$CPU_CLASS" | grep -Eq "$EXPECT"; then
  echo "CPU class $CPU_CLASS on $PTW_HOST does not match PTW_EXPECT_CPU_CLASS '$EXPECT'" >&2
  rm -f "$HOST_TXT"; exit 1
fi
VCACHE=$G/cache/verdicts_train_${CPU_CLASS}.jsonl
echo "host $PTW_HOST, CPU class $CPU_CLASS (record $HOST_TXT); reward verdict cache $VCACHE"

time_left_s() {
  local t d=0 n=0 x; t=$(squeue -h -j "$JOB" -o %L 2>/dev/null | head -1)
  [ -n "$t" ] || { echo 84600; return; }
  if [[ $t == *-* ]]; then d=${t%%-*}; t=${t#*-}; fi
  IFS=: read -r -a parts <<< "$t"
  for x in "${parts[@]}"; do n=$((n * 60 + 10#$x)); done
  echo $((d * 86400 + n))
}

IFS=, read -r GPU_A GPU_B _ <<< "${CUDA_VISIBLE_DEVICES:-0,1}"; GPU_B=${GPU_B:-1}
ROS_LOG=/tmp/ptw_ros_log_${USER}_$JOB; mkdir -p "$ROS_LOG"; export APPTAINERENV_ROS_LOG_DIR=$ROS_LOG
JOBTMP=/tmp/ptw_tmp_${USER}_$JOB; mkdir -p "$JOBTMP"; export TMPDIR=$JOBTMP APPTAINER_TMPDIR=$JOBTMP
echo "node-local /tmp: $(df -h /tmp 2>/dev/null | tail -1)"
SOCK=/tmp/ptw_${USER}_$JOB.sock
SERVER=""; POOL=""; MEM=""; TRAIN=""; STOP_REQ=0
export PTW_GPU_MEM_CSV=$OUT/gpu_mem_$JOB.csv   # GPU memory log read by the pilot
cleanup() {
  [ -n "$MEM" ] && kill "$MEM" 2>/dev/null
  [ -n "$SERVER" ] && kill "$SERVER" 2>/dev/null
  [ -n "$POOL" ] && kill "$POOL" 2>/dev/null   # pool serve exits on SIGTERM and stops its workers
  sleep 5
  pkill -u "$USER" -f "vllm serve .*--port $PORT" 2>/dev/null
  pkill -u "$USER" -f "ptw.verifier.cli serve .*$SOCK" 2>/dev/null
  wait 2>/dev/null
  du -sm "$ROS_LOG" > "$OUT/ros_log_$JOB.du" 2>/dev/null; rm -rf "$ROS_LOG" "$JOBTMP"
}
trap cleanup EXIT
on_usr1() {
  STOP_REQ=1
  echo "$(date +%T) SIGUSR1: wall time near; asking the trainer to checkpoint and stop"
  [ -s "$OUT/trainer.pid" ] && kill -USR1 "$(cat "$OUT/trainer.pid")" 2>/dev/null
}
trap on_usr1 USR1

( while true; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed "s/^/$(date +%s),/"; sleep 5; done ) \
  >> "$PTW_GPU_MEM_CSV" 2>/dev/null & MEM=$!

CUDA_VISIBLE_DEVICES=$GPU_A ptw_vllm_serve "$MODEL" "$PORT" > "$OUT/vllm_$JOB.log" 2>&1 & SERVER=$!
ptw_exec "$PY" -m ptw.verifier.cli serve --workers "$WORKERS" --socket "$SOCK" --domain-base "$DOMAIN_BASE" \
  --cache "$VCACHE" > "$OUT/pool_$JOB.log" 2>&1 & POOL=$!
ready=0
for _ in $(seq 180); do
  if curl -sf "localhost:$PORT/health" >/dev/null 2>&1 && [ -S "$SOCK" ] &&
     ptw_exec "$PY" -c "from ptw.backends.moveit_client import MoveItBackend as M; print(M('$SOCK').version())" >/dev/null 2>&1; then
    ready=1; break
  fi
  kill -0 "$SERVER" 2>/dev/null || { echo "vllm serve exited; see $OUT/vllm_$JOB.log" >&2; exit 1; }
  kill -0 "$POOL" 2>/dev/null || { echo "verifier pool exited; see $OUT/pool_$JOB.log" >&2; exit 1; }
  sleep 5
done
[ "$ready" = 1 ] || { echo "server or pool not ready after 15 min" >&2; exit 1; }

wait_trainer() {
  while kill -0 "$TRAIN" 2>/dev/null; do wait "$TRAIN"; done
  wait "$TRAIN"
}

RC=0; PROGRESS=0
while :; do
  plan || { RC=1; break; }
  [ "$FINISHED" = 1 ] && { echo "run finished at step $DONE_STEP"; break; }
  [ "$STOP_REQ" = 1 ] && { echo "USR1 before phase $NEXT_PHASE: not starting it"; RC=75; break; }
  LEFT=$(time_left_s)
  if [ "$PROJECTED_S" != none ] && [ $((PROJECTED_S + LOAD_S + MARGIN_S)) -gt "$LEFT" ]; then
    echo "budget rule: phase $NEXT_PHASE needs ~$((PROJECTED_S + LOAD_S)) s (median step $STEP_S s), $LEFT s left: stop; resubmit"
    break
  fi
  if [ "$MODE" = pilot ]; then STEPFLAG=(); TAG=pilot; else STEPFLAG=(--phase "$NEXT_PHASE"); TAG=phase$NEXT_PHASE; fi
  echo "$(date +%T) $TAG: step $DONE_STEP -> $TARGET_STEP ($LEFT s left)"
  rm -f "$OUT/trainer.pid"
  CUDA_VISIBLE_DEVICES=$GPU_B ptw_exec bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$OUT/trainer.pid" \
    "$PY" "${GRPO[@]}" "${STEPFLAG[@]}" --socket "$SOCK" > "$OUT/train_${TAG}_$JOB.log" 2>&1 & TRAIN=$!
  wait_trainer; T_RC=$?
  TRAIN=""
  case "$T_RC" in
    0) PROGRESS=1; echo "$(date +%T) $TAG reached step $TARGET_STEP"; [ "$MODE" = pilot ] && break ;;
    75) echo "$(date +%T) $TAG stopped by USR1 at a checkpoint ($(cat "$OUT/STOPPED" 2>/dev/null)); resubmit"; RC=75; break ;;
    69) echo "$(date +%T) $TAG: verifier pool failed ($(cat "$OUT/POOL_FAILED" 2>/dev/null)); see $OUT/pool_$JOB.log;" \
          "a failure: do not resubmit until the pool is fixed and $OUT/POOL_FAILED removed" >&2; RC=69; break ;;
    *) echo "$(date +%T) $TAG failed: exit $T_RC; see $OUT/train_${TAG}_$JOB.log" >&2; RC=1; break ;;
  esac
done
if [ "$MODE" = pilot ] && [ -f "$OUT/pilot_measurements.json" ]; then
  echo "===== pilot measurements ($OUT/pilot_measurements.json) ====="; cat "$OUT/pilot_measurements.json"
fi
[ "$RC" = 0 ] && [ "$PROGRESS" = 0 ] && [ "$FINISHED" != 1 ] && echo "no phase was run in this job"
echo "DONE rc=$RC"
exit "$RC"
