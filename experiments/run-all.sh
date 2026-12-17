#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:?Provide an absolute path to the GGUF}
[[ "$model" == /* && -f "$model" ]] || { echo "GGUF not found: $model"; exit 1; }
run() { bash experiments/wsl/run.sh "$@"; }
run cpu
run build
run verify "$model"
for i in 1 2 3; do run bench "$model"; done
run bench-host "$model"
status=0
if ! run tune "$model" "${2:-4096}"; then
    echo "Tuning failed. Check session.log. Continuing with the direct sweep." >&2
    status=1
fi
for i in 1 2; do run sweep "$model" "${3:-2048}"; done
run pack
exit "$status"
