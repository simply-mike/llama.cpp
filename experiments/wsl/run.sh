#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
lab="$PWD/experiments/wsl"
base=0c4e8c850d34eaa7e6db4760ed764a3ade667f28
work="$PWD/build-moe-lab/${base:0:9}"
action=${1:-help}
case "$action" in
    compact|hybrid|compact-final) exec bash "$lab/compact/run.sh" "$action" ;;
    cpu|build) ;;
    suite|routes-v2|quality|matrix|control|placement|probe|verify|bench|bench-host|tune|sweep)
        model=${2:?Provide an absolute path to the GGUF}
        [[ "$model" == /* && -f "$model" ]] || { echo "GGUF not found: $model"; exit 1; } ;;
    pack)
        tar -C "$work" --exclude='*.mct' --exclude='*.trace' -czf "$PWD/results-wsl.tar.gz" results
        echo "$PWD/results-wsl.tar.gz"
        exit ;;
    *) echo "Use compact, hybrid, compact-final, cpu, build, suite MODEL [suite-ID], routes-v2 MODEL, quality MODEL, matrix MODEL, control MODEL [control-ID], placement MODEL [quick|full], probe MODEL, verify MODEL, bench MODEL, bench-host MODEL, tune MODEL [MiB], sweep MODEL [unit MiB], pack"; exit 1 ;;
esac
mkdir -p "$work/results"
if [[ $action == suite && -n ${3:-} ]]; then
    [[ $3 =~ ^suite-[[:alnum:]]{6}$ && -d "$work/results/$3" ]] || { echo "Invalid suite ID"; exit 1; }
    out="$work/results/$3"
else
    out=$(mktemp -d "$work/results/$action-XXXXXX")
fi
system_info() {
    git rev-parse HEAD
    uname -sr
    lscpu
    free -h
    cmake --version
    python3 --version
}
unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_IN_GRAPH PYTHONOPTIMIZE
echo "Results: $out"
if [[ $action == suite ]]; then
    exec 8>"$work/suite.lock"
    flock -n 8 || { echo "Another suite is active"; exit 1; }
    signature=$( { git rev-parse HEAD; sha256sum "$model" "$lab"/*.{sh,py,cpp,patch} "$lab/tuner/control.py"; } )
    if [[ -n ${3:-} ]]; then
        [[ "$signature" == "$(cat "$out/inputs.txt")" ]] || { echo "Model or code changed. Start a new suite."; exit 1; }
    else
        echo "$signature" > "$out/inputs.txt"
    fi
    status=0
    (
        system_info && nvidia-smi && nvcc --version || exit 1
        bash "$lab/matrix.sh" "$model" "$out" "$action"
    ) 2>&1 | tee -a "$out/session.log" || status=$?
    archive="$PWD/results-${out##*/}.tar.gz"
    tar -C "$work" -czf "$archive" "results/${out##*/}"
    echo "$archive"
    exit "$status"
fi
exec > >(tee "$out/session.log") 2>&1
system_info
if [[ "$action" == cpu ]]; then
    cp "$lab/cpu/fixed.txt" "$out/"
    python3 "$lab/cpu/pc.py" "$out"
    exit
fi
nvidia-smi
nvcc --version
trial="$work/trial/bin/llama-server"
if [[ "$action" == build || "$action" == sweep ]]; then
    if [[ ! -d "$work/base-src" ]]; then
        git cat-file -e "$base^{commit}" || git fetch --depth=1 origin "$base"
        tmp=$(mktemp -d "$work/source-XXXXXX")
        git archive "$base" | tar -xf - -C "$tmp"
        mv "$tmp" "$work/base-src"
    fi
fi
configure() {
    cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF "${@:3}"
}
case "$action" in
    build)
        configure "$work/base-src" "$work/base"
        cmake --build "$work/base" --target llama-server -j 4
        configure . "$work/trial" -DLLAMA_BUILD_TESTS=ON
        cmake --build "$work/trial" --target llama-server test-moe-cache-ops -j 4
        "$work/trial/bin/test-moe-cache-ops" | tee "$out/ops.log"
        grep -Eq 'n_tokens=4, .*share=32768/65536, .*: OK' "$out/ops.log" || {
            echo "Multi-token cache assignment with CPU share was not tested."
            exit 1
        } ;;
    routes-v2|quality|matrix) bash "$lab/matrix.sh" "$model" "$out" "$action" ;;
    control) bash "$lab/tuner/control.sh" "$model" "$out" "${3:-}" ;;
    placement)
        mode=${3:-quick}
        [[ "$mode" == quick || "$mode" == full ]] || { echo "Use quick or full"; exit 1; }
        if [[ -n "${GGML_CUDA_NO_PINNED+x}" ]]; then
            echo "Unset GGML_CUDA_NO_PINNED before testing"
            exit 1
        fi
        configure . "$work/trial" -DLLAMA_MOE_PLACEMENT=ON
        cmake --build "$work/trial" --target moe-placement -j 4
        python3 "$lab/placement.py" "$work/trial/bin/moe-placement" "$model" "$out" "$mode" ;;
    probe)
        configure . "$work/trial" -DLLAMA_BUILD_TESTS=ON
        cmake --build "$work/trial" --target llama-server -j 4
        python3 "$lab/check_routes.py" "$trial" "$model" "$out/check" probe ;;
    verify) python3 "$lab/check_routes.py" "$trial" "$model" "$out/check" verify ;;
    bench|bench-host)
        if [[ "$action" == bench-host ]]; then export LLAMA_MOE_CACHE_IN_GRAPH=0; fi
        i=0
        for variant in base trial trial base; do
            i=$((i+1))
            echo "$i $variant"
            python3 "$lab/check_routes.py" "$work/$variant/bin/llama-server" "$model" "$out/$i-$variant" bench
        done
        python3 "$lab/summary.py" "$out" ;;
    tune)
        python3 scripts/moe-cache-tune.py --out "$out/tune" --max-mib "${3:-4096}" -- "$trial" -m "$model" -ngl 99 -cmoe -lm none -nr -t 4 -tb 4 -c 4096 -np 1 ;;
    sweep)
        configure "$lab/tuner" "$work/sweep" -DBASE_DIR="$work/base-src"
        cmake --build "$work/sweep" --target share-sweep -j 4
        cp "$work/base-src/scripts/moe-cache-tune.py" "$work/upstream.py"
        export PYTHONPATH="$work"
        cd "$out"
        "$work/sweep/bin/share-sweep" "$model" "${3:-2048}" > sweep.csv 2> sweep.log
        python3 "$lab/tuner/static_test.py"
        python3 "$lab/tuner/validate.py" ;;
esac
