# Shared settings for the SLURM jobs, sourced by slurm/*.sbatch and container/pull_sif.sh.
# PTW_GROUP_DIR is the working directory for data, runs, models, caches and the Apptainer image.
: "${PTW_GROUP_DIR:?set PTW_GROUP_DIR to the working directory}"
export G=$PTW_GROUP_DIR
export REPO=${REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
export SIF=${PTW_SIF:-$G/sif/ptw.sif}
export HF_HOME=${HF_HOME:-$G/hf}
export TMPDIR=/tmp/ptw_tmp_${USER:-?}_${SLURM_JOB_ID:-$$}
export APPTAINER_TMPDIR=$TMPDIR
mkdir -p "$TMPDIR"

# Run a command in the image: repo at /opt/ptw (working directory), GPUs, $G and /tmp bound.
ptw_exec() {
  apptainer exec --nv --pwd /opt/ptw --bind "$REPO:/opt/ptw" --bind "$G" --bind /tmp "$SIF" \
    env -u PYTHONPATH -u PYTHONHOME "$@"
}

# vLLM server for GRPO rollouts, with the weight-sync endpoints TRL's server mode uses. $1 model dir, $2 port.
ptw_vllm_serve() {
  VLLM_SERVER_DEV_MODE=1 ptw_exec /opt/venv/bin/vllm serve "$1" --port "${2:-8000}" \
    --weight-transfer-config '{"backend": "nccl"}' --logprobs-mode processed_logprobs --max-logprobs -1 \
    --enable-scale-out --max-model-len 4096 --gpu-memory-utilization 0.85
}

# MoveIt verdicts depend on wall-clock planning budgets, so every scoring or training job records the CPU model of
# its node in <out>/host_<job>.txt, and a row or run never mixes CPU classes.
ptw_cpu_slug() {
  printf '%s' "${1:-}" | LC_ALL=C tr '[:upper:]' '[:lower:]' | LC_ALL=C sed -E 's/[^a-z0-9]+/-/g; s/^-+//; s/-+$//'
}

ptw_host_record() {  # [job] [note]
  local out model cpus
  out=$(LC_ALL=C lscpu) || return 1
  model=$(printf '%s\n' "$out" | sed -n 's/^[[:space:]]*Model name:[[:space:]]*//p' | head -1)
  cpus=$(printf '%s\n' "$out" | sed -n 's/^CPU(s):[[:space:]]*//p' | head -1)
  printf 'host %s\nModel name: %s\nCPU(s): %s\njob %s\ntime %s\n' \
    "$(hostname -s)" "$model" "$cpus" "${1:-manual}${2:+ $2}" "$(date -Is)"
}

ptw_host_model() {
  sed -n 's/^[[:space:]]*Model name:[[:space:]]*//p' | tail -1 | sed 's/[[:space:]]*$//'
}

ptw_host_guard() {  # <out> <class>
  local f c bad=0
  for f in "$1"/host_*.txt; do
    [ -e "$f" ] || continue
    c=$(ptw_cpu_slug "$(ptw_host_model < "$f")")
    if [ "$c" != "$2" ]; then
      echo "$f is CPU class '${c:-unknown}', this job is '$2': resubmit on the earlier class or start a new run" >&2
      bad=1
    fi
  done
  return "$bad"
}

ptw_host_init() {  # <out> <job> [note]; sets PTW_HOST, CPU_CLASS, HOST_TXT
  local rec
  rec=$(ptw_host_record "$2" "${3:-}") || { echo "lscpu failed; cannot record the CPU class" >&2; return 1; }
  PTW_HOST=$(printf '%s\n' "$rec" | sed -n 's/^host //p')
  CPU_CLASS=$(ptw_cpu_slug "$(printf '%s\n' "$rec" | ptw_host_model)")
  [ -n "$CPU_CLASS" ] || { echo "no lscpu 'Model name:' on $PTW_HOST" >&2; return 1; }
  ptw_host_guard "$1" "$CPU_CLASS" || return 1
  HOST_TXT=$1/host_$2.txt
  if [ "${SLURM_RESTART_COUNT:-0}" != 0 ]; then HOST_TXT=$1/host_${2}_r${SLURM_RESTART_COUNT}.txt; fi
  printf '%s\n' "$rec" > "$HOST_TXT"
}
