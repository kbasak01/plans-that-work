#!/usr/bin/env bash
# Build the image with Docker and check it; push only with --push.
#   bash container/build_push.sh ghcr.io/<user>/ptw:v1           # build + check
#   bash container/build_push.sh ghcr.io/<user>/ptw:v1 --push    # build + check + push
set -euo pipefail
usage="usage: build_push.sh <registry/image:tag> [--push]"
TAG=${1:?$usage}
PUSH=${2:-}
if [[ -n "$PUSH" && "$PUSH" != "--push" ]]; then echo "$usage" >&2; exit 2; fi
cd "$(dirname "$0")/.."
docker build -f container/Dockerfile -t "$TAG" .
# Post-build check: MTC Python bindings under system python with ROS sourced; venv pins from the same ROS-sourced
# shell, and the venv must not see rclpy (00-ptw-no-ros.pth).
docker run --rm "$TAG" bash -c "
  set -e
  source /opt/ros/jazzy/setup.bash
  python3 -c 'import moveit.task_constructor.core, moveit.task_constructor.stages; print(\"MTC python ok\")'
  /opt/venv/bin/python -c '
import importlib.util, torch, vllm, transformers, trl, peft, accelerate, anthropic
assert importlib.util.find_spec(\"rclpy\") is None, \"venv sees ROS packages\"
for m in (torch, vllm, transformers, trl, peft, accelerate, anthropic): print(m.__name__, m.__version__)
'
"
docker image inspect "$TAG" --format 'image {{.Id}} size {{.Size}} bytes'
if [[ "$PUSH" == "--push" ]]; then
  docker push "$TAG"
  echo "Pushed $TAG. On the cluster: PTW_GROUP_DIR=<dir> bash container/pull_sif.sh $TAG"
else
  echo "Built and checked $TAG (not pushed). To push: bash container/build_push.sh $TAG --push"
fi
