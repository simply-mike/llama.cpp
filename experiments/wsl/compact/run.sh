#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
lab=experiments/wsl/compact
mode=${1:-compact}
variants=(base compact)
if [[ $mode == hybrid ]]; then variants+=(hybrid); fi
ref=775593b4b5dd531f7c80b028a4197d08a851a9a7
mkdir -p build-moe-lab
tmp=$(mktemp -d build-moe-lab/compact-build-XXXXXX)
out=$(mktemp -d "build-moe-lab/$mode-XXXXXX")
trap 'rm -rf "$tmp"' EXIT
echo "Results: $out"
set +e
(
    set -e
    echo "Upstream $ref"
    git rev-parse HEAD
    uname -sm
    if command -v lscpu >/dev/null; then lscpu; else sysctl -n machdep.cpu.brand_string; fi
    git cat-file -e "$ref^{commit}" 2>/dev/null || git fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$ref"
    git archive "$ref" ggml | tar -xf - -C "$tmp"
    cp "$lab/bench.cpp" "$tmp/"
    cat > "$tmp/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.20)
project(compact_mmid C CXX ASM)
add_subdirectory(ggml)
add_executable(bench bench.cpp)
target_compile_features(bench PRIVATE cxx_std_17)
target_link_libraries(bench PRIVATE ggml-cpu ggml-base)
CMAKE
    cmake -S "$tmp" -B "$tmp/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_OPENMP=OFF
    for variant in "${variants[@]}"; do
        if [[ $variant == compact ]]; then
            git apply --directory="$tmp" "$lab/compact.patch"
        elif [[ $variant == hybrid ]]; then
            git apply -R --directory="$tmp" "$lab/compact.patch"
            git apply --directory="$tmp" "$lab/hybrid.patch"
        fi
        # Fast rebuilds can share a timestamp on Make generators.
        find "$tmp/build" -name ggml-cpu.c.o -delete
        rm -f "$tmp/build/bench"
        cmake --build "$tmp/build" --target bench -j "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
        for previous in "$tmp"/{base,compact}; do
            if [[ -f $previous ]] && cmp -s "$previous" "$tmp/build/bench"; then
                echo "Identical binaries: ${previous##*/} and $variant" >&2
                exit 1
            fi
        done
        cp "$tmp/build/bench" "$tmp/$variant"
    done
    python3 -B "$lab/compare.py" "$tmp" "$out" "$mode"
) 2>&1 | tee "$out/session.log"
status=$?
set -e
archive="results-${out##*/}.tar.gz"
tar -czf "$archive" -C build-moe-lab "${out##*/}"
echo "$PWD/$archive"
exit "$status"
