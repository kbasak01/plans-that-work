#!/usr/bin/env bash
# Download the pinned browser libraries of the web demo into ptw/webdemo/static/vendor/ (committed; no build step).
# three.js 0.187.0 (MIT) and urdf-loader 0.13.1 (Apache-2.0, license text from the GitHub tag), from jsDelivr.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENDOR="$REPO/ptw/webdemo/static/vendor"
THREE=0.187.0
URDF=0.13.1
URDF_COMMIT=8656a073ba97f2db92d336a8c7ac1f795c738375
FILES=(
  "npm/three@$THREE/build/three.module.js three/build/three.module.js"
  "npm/three@$THREE/build/three.core.js three/build/three.core.js"
  "npm/three@$THREE/examples/jsm/controls/OrbitControls.js three/examples/jsm/controls/OrbitControls.js"
  "npm/three@$THREE/examples/jsm/loaders/STLLoader.js three/examples/jsm/loaders/STLLoader.js"
  "npm/three@$THREE/examples/jsm/loaders/ColladaLoader.js three/examples/jsm/loaders/ColladaLoader.js"
  "npm/three@$THREE/examples/jsm/loaders/TGALoader.js three/examples/jsm/loaders/TGALoader.js"
  "npm/three@$THREE/examples/jsm/loaders/collada/ColladaParser.js three/examples/jsm/loaders/collada/ColladaParser.js"
  "npm/three@$THREE/examples/jsm/loaders/collada/ColladaComposer.js three/examples/jsm/loaders/collada/ColladaComposer.js"
  "npm/three@$THREE/LICENSE three/LICENSE"
  "npm/urdf-loader@$URDF/src/URDFLoader.js urdf-loader/URDFLoader.js"
  "npm/urdf-loader@$URDF/src/URDFClasses.js urdf-loader/URDFClasses.js"
  "npm/urdf-loader@$URDF/package.json urdf-loader/package.json"
  "gh/gkjohnson/urdf-loaders@$URDF_COMMIT/LICENSE urdf-loader/LICENSE"
)

mkdir -p "$VENDOR"
for entry in "${FILES[@]}"; do
  src="${entry%% *}"; dst="${entry##* }"
  mkdir -p "$VENDOR/$(dirname "$dst")"
  curl -fsSL "https://cdn.jsdelivr.net/$src" -o "$VENDOR/$dst"
done
echo "[fetch_vendor] three $THREE, urdf-loader $URDF -> $VENDOR ($(du -sh "$VENDOR" | cut -f1))"
