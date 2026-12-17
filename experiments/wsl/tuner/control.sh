#!/usr/bin/env bash
# Called by run.sh in the repository root.
set -euo pipefail
model=$1
out=$2
ref=e1c548b6be9366e4186d13419877fcdf4cf3e9aa
patch=60ab3854b1364201c345e828e51c6f765afd1cbe
lab=experiments/wsl/tuner
dir=build-moe-lab/control-${ref:0:9}
src=$dir/source
bin=$PWD/$dir/build/bin/llama-server
echo "Upstream $ref, tuner patch $patch"
if ! git cat-file -e "$ref^{commit}" 2>/dev/null; then
    git fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$ref"
fi
if ! git rev-parse --verify --quiet "$patch^" >/dev/null; then
    git fetch --depth=2 origin "$patch"
fi
mkdir -p "$dir"
exec 9>"$dir/lock"
flock -n 9 || { echo "Another control run is active"; exit 1; }
if [[ ! -d "$src" ]]; then
    tmp=$(mktemp -d "$dir/source-XXXXXX")
    git archive "$ref" | tar -xf - -C "$tmp"
    mv "$tmp" "$src"
fi
file=src/llama-moe-cache.cpp
git show "$ref:$file" > "$src/$file"
mkdir -p "$dir/patched/scripts"
cp "$src/scripts/moe-cache-tune.py" "$dir/patched/scripts/"
git diff "$patch^" "$patch" -- scripts/moe-cache-tune.py | git apply --directory="$dir/patched"
unset GGML_CUDA_NO_PINNED LLAMA_MOE_CACHE_DIAG
cmake -S "$src" -B "$dir/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF
build_server() {
    cmake --build "$dir/build" --target llama-server -j 4
}
build_server
args=("$bin" -m "$model" -ngl 99 -ncmoe 36 -lm none -nr -t 4 -tb 4 -c 4096 -np 1 -fit off)
if [[ -n ${3:-} ]]; then
    [[ $3 =~ ^control-[[:alnum:]]+$ ]] || { echo "Expected a control run ID"; exit 1; }
    previous="${out%/*}/$3"
    echo "Reusing calibration and recommendations from $3"
    mkdir "$out/calibration"
    cp "$previous"/{source,patched}.txt "$out/"
    cp "$previous/calibration"/{command.txt,run-*.json,verify-*.json,verify-*.log} "$out/calibration/"
else
    for variant in source patched; do
        echo "Running $variant tuner"
        python3 -u "$dir/$variant/scripts/moe-cache-tune.py" --out "$out/calibration" --max-mib 4096 -- "${args[@]}" | tee "$out/$variant.txt"
    done
fi
test_cmd=(python3 -B "$lab/control.py" "$dir/patched/scripts/moe-cache-tune.py" "$out")
"${test_cmd[@]}" repeat "${args[@]}"
# Only the two short probes use a server with extra device counters.
"${test_cmd[@]}" instrument "$src/$file"
build_server
"${test_cmd[@]}" probe "${args[@]}"
