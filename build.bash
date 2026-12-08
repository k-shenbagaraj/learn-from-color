#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
docker build --tag learn-from-color:local .
