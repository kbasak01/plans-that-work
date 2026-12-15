# One image for data generation, the verifier pool, training and evaluation. It holds dependencies only: the repo is
# bind-mounted at /opt/ptw at run time (slurm/common.sh), the MoveIt worker runs from /opt/ptw/ros_ws/src and the ML
# venv imports ptw through ptw.pth.
#
#   bash container/build_push.sh ghcr.io/<user>/ptw:v1 [--push]
#   docker run --rm -it -v $PWD:/opt/ptw -w /opt/ptw ghcr.io/<user>/ptw:v1
#
# System /usr/bin/python3 with /opt/ros/jazzy runs the verifier workers; /opt/venv (ML) never sees ROS packages.
FROM ros:jazzy-ros-base

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-moveit \
      ros-jazzy-moveit-py \
      ros-jazzy-moveit-planners-chomp \
      ros-jazzy-moveit-task-constructor-core \
      ros-jazzy-moveit-task-constructor-capabilities \
      ros-jazzy-moveit-task-constructor-demo \
      ros-jazzy-moveit-resources-panda-moveit-config \
      ros-jazzy-moveit-configs-utils \
      ros-jazzy-ros-gz-sim \
      ros-jazzy-gz-ros2-control \
      ros-jazzy-joint-trajectory-controller \
      ros-jazzy-joint-state-broadcaster \
      ros-jazzy-controller-manager \
      python3-yaml python3-numpy python3-venv python3-pip \
      libopenblas0-pthread liblapack3 \
      libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libgbm1 \
      git curl jq ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ML stack in its own venv: requirements/ml.txt (without `-e .`) plus pyproject's dependencies.
COPY requirements/ /tmp/ptw_req/requirements/
COPY pyproject.toml /tmp/ptw_req/pyproject.toml
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -U pip \
    && grep -v '^-e ' /tmp/ptw_req/requirements/ml.txt > /tmp/ptw_req/ml_no_editable.txt \
    && python3 -c "import tomllib; print('\n'.join(tomllib.load(open('/tmp/ptw_req/pyproject.toml', 'rb'))['project']['dependencies']))" \
         > /tmp/ptw_req/core.txt \
    && /opt/venv/bin/pip install --no-cache-dir -r /tmp/ptw_req/ml_no_editable.txt -r /tmp/ptw_req/core.txt \
    && SP=$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])') \
    && echo /opt/ptw > "$SP/ptw.pth" \
    && echo "import sys; sys.path[:] = [p for p in sys.path if not p.startswith('/opt/ros/')]" \
         > "$SP/00-ptw-no-ros.pth" \
    && rm -rf /tmp/ptw_req

# Docker entrypoint; under Apptainer, slurm/common.sh unsets the same variables.
RUN printf '#!/bin/sh\n# Keep the two Python worlds apart: never inherit PYTHONPATH/PYTHONHOME.\nunset PYTHONPATH PYTHONHOME\nexec "$@"\n' \
      > /usr/local/bin/ptw-entry \
    && chmod 755 /usr/local/bin/ptw-entry

ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ENTRYPOINT ["/usr/local/bin/ptw-entry"]
CMD ["bash"]
