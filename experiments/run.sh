#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=0c4e8c850d34eaa7e6db4760ed764a3ade667f28
work="$PWD/build-mmid-lab/${base:0:9}"
lab="$PWD/experiments/wsl"
action=${1:-cpu}
case "$action" in
    cpu|build) ;;
    bench) [[ ${2:-} == /* && -f "$2" ]] || { echo "Provide an absolute GGUF path"; exit 1; } ;;
    *) echo "Use cpu, build or bench MODEL"; exit 1 ;;
esac
git cat-file -e "$base^{commit}" || git fetch --depth=1 origin "$base"
mkdir -p "$work/results"
out=$(mktemp -d "$work/results/$action-XXXXXX")
echo "Results: $out"
exec > >(tee "$out/session.log") 2>&1
git rev-parse HEAD
uname -sm
unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_IN_GRAPH PYTHONOPTIMIZE
case "$action" in
    cpu)
        cp "$lab/cpu/fixed.txt" "$out/"
        git show "$base:ggml/src/ggml-cpu/ggml-cpu.c" > "$out/original.c"
        python3 "$lab/cpu/pc.py" "$out" "$out/original.c" ;;
    build)
        if [[ ! -d "$work/base-src" ]]; then
            tmp=$(mktemp -d "$work/source-XXXXXX")
            git archive "$base" | tar -xf - -C "$tmp"
            mv "$tmp" "$work/base-src"
        fi
        cuda=ON
        if [[ $(uname -s) == Darwin ]]; then cuda=OFF; fi
        for variant in base trial; do
            src="$PWD"
            if [[ "$variant" == base ]]; then src="$work/base-src"; fi
            cmake -S "$src" -B "$work/$variant" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA="$cuda" -DBUILD_SHARED_LIBS=OFF
            cmake --build "$work/$variant" --target llama-server -j 4
        done ;;
    bench)
        i=0
        for variant in base trial trial base; do
            i=$((i+1))
            echo "$i $variant"
            python3 "$lab/check_routes.py" "$work/$variant/bin/llama-server" "$2" "$out/$i-$variant" bench
        done
        python3 "$lab/summary.py" "$out" ;;
esac
