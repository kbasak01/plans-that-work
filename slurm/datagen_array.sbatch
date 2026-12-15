#!/bin/bash
# Generate one split of the benchmark as a CPU array job; array task K is shard K of N.
#
#   sbatch --array=0-<N-1> slurm/datagen_array.sbatch <split> <N> [n_scenes]
# Then merge the shards: python -m ptw.gen.run merge --out $G/data/raw/<split>/merged $G/data/raw/<split>/shard_*
#SBATCH --job-name=ptw-datagen
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:-.}/slurm/common.sh"
rmdir "$APPTAINER_TMPDIR" "$TMPDIR" 2>/dev/null || true
export TMPDIR=/tmp/ptw_tmp_${USER}_${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}
export APPTAINER_TMPDIR=$TMPDIR/apptainer
mkdir -p "$APPTAINER_TMPDIR"
SPLIT=${1:?split}; NSHARDS=${2:?num_shards}; NSCENES=${3:-}; SHARD=${SLURM_ARRAY_TASK_ID:-0}
if (( SHARD >= NSHARDS )); then echo "array index $SHARD >= num_shards $NSHARDS" >&2; exit 2; fi
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
DOMAIN_BASE=$(( ${SLURM_JOB_ID:-$$} % 90 ))
export APPTAINERENV_TMPDIR=/tmp
SOCK=/tmp/ptw_${SLURM_JOB_ID}_${SHARD}.sock
WORK=/tmp/ptw_work_${SLURM_JOB_ID}_${SHARD}
export APPTAINERENV_ROS_LOG_DIR=$WORK/ros_log
OUT=$G/data/raw/$SPLIT/shard_$SHARD
mkdir -p "$OUT"
{ echo "host $(hostname -s)"; lscpu | grep -E "Model name|^CPU\(s\)|Flags" | sed 's/Flags:.*avx512.*/flags: avx512/; s/Flags:.*/flags: no-avx512/'; \
  echo "job ${SLURM_JOB_ID} array ${SLURM_ARRAY_TASK_ID:-}"; } > "$OUT/host.txt"
GCACHE=$G/cache/verdicts_${SPLIT}_${SHARD}.jsonl; GIK=$G/cache/ik_${SPLIT}_${SHARD}
mkdir -p "$WORK/ik" "$G/cache"
[ -f "$GCACHE" ] && cp "$GCACHE" "$WORK/verdicts.jsonl"
save_caches() { cp "$WORK/verdicts.jsonl" "$GCACHE.tmp" 2>/dev/null && mv "$GCACHE.tmp" "$GCACHE" || true; }
ptw_exec /opt/venv/bin/python -m ptw.verifier.cli serve --workers 12 --plan-timeout-margin 120 --socket "$SOCK" \
  --domain-base "$DOMAIN_BASE" --cache "$WORK/verdicts.jsonl" --work-dir "$WORK/pool" &
POOL=$!
trap 'kill $POOL 2>/dev/null || true; sleep 5; save_caches; rm -rf "$WORK" "$SOCK" "$TMPDIR"' EXIT
trap 'exit 143' TERM
sleep 30
ptw_exec /opt/venv/bin/python -m ptw.gen.run --split "$SPLIT" --shard "$SHARD" --num-shards "$NSHARDS" \
  --socket "$SOCK" --config /opt/ptw/configs/datagen.yaml --out "$OUT" --workers "${CLIENTS:-36}" --no-render ${NSCENES:+--n-scenes "$NSCENES"} \
  --report "$OUT/report.json"
touch "$OUT/DONE"; echo DONE
