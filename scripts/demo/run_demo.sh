#!/usr/bin/env bash
# Replay a verified plan for "Stack the blocks, largest at the bottom." on MoveIt mock hardware in RViz.
#
#   scripts/demo/run_demo.sh [--plan witness|model] [--speed X] [--replan] [--hold S]
#
#   --plan    witness (default) or model: scripts/demo/data/<plan>_traj.json
#   --speed   replay speed factor (default 1)
#   --replan  re-verify the plan on a 1-worker pool and re-export its trajectories first
#   --hold    seconds to keep the final scene up (default 20; -1 = until Ctrl-C)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA="$REPO/scripts/demo/data"
PLAN=witness
SPEED=1.0
REPLAN=0
HOLD=20
while [[ $# -gt 0 ]]; do
  case "$1" in
    --plan) PLAN="$2"; shift 2 ;;
    --speed) SPEED="$2"; shift 2 ;;
    --replan) REPLAN=1; shift ;;
    --hold) HOLD="$2"; shift 2 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$PLAN" in
  witness) PLAN_SRC=witness ;;
  model) PLAN_SRC="$DATA/model_plan.json" ;;
  *) echo "--plan must be witness or model" >&2; exit 2 ;;
esac
TRAJ="$DATA/${PLAN}_traj.json"

export ROS_LOG_DIR="${ROS_LOG_DIR:-/tmp/ptw_demo_ros_logs}"
mkdir -p "$ROS_LOG_DIR"
WORK="$(mktemp -d /tmp/ptw_demo.XXXXXX)"
POOL_PID=""
LAUNCH_PID=""
EXEC_PID=""

cleanup() {
  set +e
  if [[ -n "$EXEC_PID" ]] && kill -0 "$EXEC_PID" 2>/dev/null; then
    kill -INT "$EXEC_PID"
    for _ in $(seq 1 10); do kill -0 "$EXEC_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL "$EXEC_PID" 2>/dev/null
  fi
  if [[ -n "$POOL_PID" ]] && kill -0 "$POOL_PID" 2>/dev/null; then
    kill -TERM "$POOL_PID"
    for _ in $(seq 1 20); do kill -0 "$POOL_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL "$POOL_PID" 2>/dev/null
  fi
  if [[ -n "$LAUNCH_PID" ]] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    kill -INT -- "-$LAUNCH_PID" 2>/dev/null
    for _ in $(seq 1 30); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$LAUNCH_PID" 2>/dev/null
  fi
  rm -rf "$WORK"
}
trap cleanup EXIT INT TERM

if [[ "$REPLAN" == 1 ]]; then
  [[ "$PLAN_SRC" == witness || -f "$PLAN_SRC" ]] || { echo "no model plan at $PLAN_SRC" >&2; exit 2; }
  echo "[run_demo] --replan: starting a 1-worker verifier pool (ROS domain 99)"
  (cd "$REPO" && exec setsid nice -n 19 "$REPO/.venv/bin/python" -m ptw.verifier.cli serve --workers 1 \
    --domain-base 99 --socket "$WORK/pool.sock" --work-dir "$WORK/pool") > "$WORK/pool.log" 2>&1 &
  POOL_PID=$!
  for _ in $(seq 1 180); do grep -q serving "$WORK/pool.log" 2>/dev/null && break; sleep 1; done
  grep -q serving "$WORK/pool.log" || { cat "$WORK/pool.log" >&2; echo "pool did not start" >&2; exit 3; }
  (cd "$REPO" && nice -n 19 "$REPO/.venv/bin/python" scripts/demo/export_traj.py --socket "$WORK/pool.sock" \
    --plan "$PLAN_SRC" --out "$DATA")
  kill -TERM "$POOL_PID"
  for _ in $(seq 1 40); do kill -0 "$POOL_PID" 2>/dev/null || break; sleep 0.5; done
  kill -KILL -- "-$POOL_PID" 2>/dev/null || true   # setsid: the pool leads its own group (its workers too)
  sleep 1
  if kill -0 "$POOL_PID" 2>/dev/null; then echo "pool $POOL_PID did not stop; not starting move_group" >&2; exit 3; fi
  POOL_PID=""
  echo "[run_demo] pool stopped"
fi
[[ -f "$TRAJ" ]] || { echo "no trajectory file $TRAJ (run with --replan)" >&2; exit 2; }

# ROS 2 Jazzy, without the ML venv
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME
set +u
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
set -u
export ROS_DOMAIN_ID=98
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

RVIZ="$REPO/scripts/demo/demo.rviz"
echo "[run_demo] launching move_group + mock controllers + RViz (domain 98)"
setsid nice -n 19 ros2 launch moveit_resources_panda_moveit_config demo.launch.py \
  rviz_config:="$RVIZ" > "$ROS_LOG_DIR/ptw_demo_launch.log" 2>&1 &
LAUNCH_PID=$!

nice -n 19 /usr/bin/python3 "$REPO/scripts/demo/execute_plan.py" --traj "$TRAJ" --speed "$SPEED" --hold "$HOLD" &
EXEC_PID=$!
wait "$EXEC_PID"
echo "[run_demo] done (launch output: $ROS_LOG_DIR/ptw_demo_launch.log)"
