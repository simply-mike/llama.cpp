#!/usr/bin/env bash
# Called by run.sh in the repository root.
set -euo pipefail
ref=e1c548b6be9366e4186d13419877fcdf4cf3e9aa
routes=0b9890f799af9be07cdd655c6175ce4fb3b54972
lab=experiments/wsl
dir=build-moe-lab/matrix-${ref:0:9}
src=$dir/source
out=$2
echo "Upstream $ref, Routes $routes"
git cat-file -e "$ref^{commit}" 2>/dev/null || git fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$ref"
git rev-parse --verify --quiet "$routes^" >/dev/null || git fetch --depth=2 origin "$routes"
mkdir -p "$dir"
exec 9>"$dir/lock"
flock -n 9 || { echo "Another matrix run is active"; exit 1; }
if [[ ! -d "$src" ]]; then
    tmp=$(mktemp -d "$dir/source-XXXXXX")
    git archive "$ref" | tar -xf - -C "$tmp"
    mv "$tmp" "$src"
fi
unset GGML_CUDA_NO_PINNED LLAMA_MOE_CACHE_DIAG
files=(src/llama-moe-cache.cpp ggml/src/ggml-cuda/internal-ops.cu tests/test-moe-cache-ops.cpp)
# git archive restores old timestamps. Rewrite each file so a second run rebuilds the baseline.
for file in CMakeLists.txt "${files[@]}"; do
    git show "$ref:$file" > "$src/$file"
done
cp "$lab/placement.cpp" "$src/"
cat >> "$src/CMakeLists.txt" <<'CMAKE'

add_executable(moe-matrix placement.cpp)
target_compile_features(moe-matrix PRIVATE cxx_std_17)
target_link_libraries(moe-matrix PRIVATE llama ggml-cpu)
CMAKE
python3 -B "$lab/tuner/control.py" x x instrument "$src/src/llama-moe-cache.cpp"
cmake -S "$src" -B "$dir/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON
for variant in base routes; do
    if [[ $variant == routes ]]; then
        git diff "$routes^" "$routes" -- "${files[@]}" | git apply --directory="$src"
    fi
    cmake --build "$dir/build" --target moe-matrix test-moe-cache-ops -j 4
    cp "$dir/build/bin/moe-matrix" "$dir/$variant"
    "$dir/build/bin/test-moe-cache-ops" | tee "$out/$variant-ops.log"
    grep -Eq 'n_tokens=4, .*share=32768/65536, .*: OK' "$out/$variant-ops.log" || {
        echo "Missing multi-token CPU share test for $variant"
        exit 1
    }
done
if [[ ${3:-matrix} == quality ]]; then
    c++ -std=c++17 -O3 "$lab/compare-logits.cpp" -o "$dir/compare"
    python3 -B "$lab/quality.py" "$PWD/$dir" "$1" "$out"
else
    python3 -B "$lab/matrix.py" "$PWD/$dir" "$1" "$out"
fi
