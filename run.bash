#!/usr/bin/env bash
set -euo pipefail

cache="${XDG_CACHE_HOME:-$HOME/.cache}/learn-from-color"
mkdir -p "$cache"

exec docker run --rm --init --gpus all \
  --network host --ipc host --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/cache -e ROS_DOMAIN_ID \
  -v "$cache:/cache" -v "$PWD:/work" \
  -v "${LFC_DATA:-$PWD}:/data:ro" \
  -w /work learn-from-color:local "$@"
