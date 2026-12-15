#!/usr/bin/env bash
# Download the Panda URDF and visual meshes for the static web demo into build/webdemo/panda/.
# Source: moveit/moveit_resources 3.1.0, panda_description (Apache-2.0, LICENSE shipped with the site).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${PANDA_DEST:-$REPO/build/webdemo/panda}"
COMMIT=9e3c48401260a3d225903b901ecb596ce609219f
BASE="https://raw.githubusercontent.com/moveit/moveit_resources/$COMMIT/panda_description"
FILES=(urdf/panda.urdf LICENSE)
for m in finger hand link0 link1 link2 link3 link4 link5 link6 link7; do FILES+=("meshes/visual/$m.dae"); done

missing=0
for f in "${FILES[@]}"; do [[ -s "$DEST/$f" ]] || missing=1; done
if [[ "$missing" == 0 ]]; then echo "[fetch_panda] already present ($DEST)"; exit 0; fi
tmp="$(mktemp -d)"
trap 'rm -r -- "$tmp"' EXIT
for f in "${FILES[@]}"; do
  mkdir -p "$tmp/$(dirname "$f")"
  curl -fsSL --retry 3 "$BASE/$f" -o "$tmp/$f"
done
mkdir -p "$DEST"
cp -r "$tmp"/. "$DEST"/
echo "[fetch_panda] moveit_resources@${COMMIT:0:7} panda_description -> $DEST"
