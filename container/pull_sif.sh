#!/usr/bin/env bash
# Pull the image as an Apptainer SIF into $PTW_GROUP_DIR/sif/ptw.sif (on the cluster's login node).
#   PTW_GROUP_DIR=<dir> bash container/pull_sif.sh ghcr.io/<user>/ptw:v1
set -euo pipefail
TAG=${1:?usage: pull_sif.sh <registry/image:tag>}
source "$(dirname "$0")/../slurm/common.sh"
mkdir -p "$(dirname "$SIF")" "$G/cache/apptainer"
export APPTAINER_CACHEDIR=$G/cache/apptainer
apptainer pull "$SIF" "docker://$TAG"
echo "SIF at $SIF ($(du -h "$SIF" | cut -f1))"
