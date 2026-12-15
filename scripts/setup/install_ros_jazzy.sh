#!/usr/bin/env bash
# Install ROS 2 Jazzy + MoveIt 2 + MTC + Panda config + Gazebo Harmonic vendor packages on Ubuntu 24.04 (WSL2 ok).
# Uses the official ros2-apt-source package. Needs sudo. Safe to re-run.
set -euo pipefail
. /etc/os-release
[ "$VERSION_CODENAME" = "noble" ] || { echo "Ubuntu 24.04 (noble) required, found $VERSION_CODENAME"; exit 1; }

sudo apt-get update
sudo apt-get install -y software-properties-common curl
sudo add-apt-repository -y universe

if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  V=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F '"tag_name"' | awk -F'"' '{print $4}')
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${V}/ros2-apt-source_${V}.${VERSION_CODENAME}_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
fi

sudo apt-get update
sudo apt-get install -y \
  ros-jazzy-desktop \
  ros-jazzy-moveit \
  ros-jazzy-moveit-task-constructor-core \
  ros-jazzy-moveit-task-constructor-capabilities \
  ros-jazzy-moveit-task-constructor-demo \
  ros-jazzy-moveit-task-constructor-visualization \
  ros-jazzy-moveit-resources-panda-moveit-config \
  ros-jazzy-moveit-configs-utils \
  ros-jazzy-ros-gz \
  ros-jazzy-gz-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-ros2controlcli \
  python3-colcon-common-extensions python3-rosdep python3-venv python3-pip \
  mesa-utils jq

# Optional: MoveIt Python bindings (moveit_py), if packaged for Jazzy
sudo apt-get install -y ros-jazzy-moveit-py || echo "NOTE: ros-jazzy-moveit-py not available; worker uses MTC bindings + services"

grep -q "/opt/ros/jazzy/setup.bash" ~/.bashrc || echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
echo "Done. Open a new shell (or: source /opt/ros/jazzy/setup.bash) and run make ros-build"
