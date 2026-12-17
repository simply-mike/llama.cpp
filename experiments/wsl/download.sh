#!/usr/bin/env bash
# Download only the requested GGUF, resume partial files and verify SHA-256.
set -euo pipefail
dir=${MODEL_DIR:-"$HOME/models"}

download() {
    local url=$1 file=$2 sha=$3
    mkdir -p "$(dirname "$file")"
    if [[ -e "$file" ]]; then
        printf '%s  %s\n' "$sha" "$file" | sha256sum -c -
        return
    fi
    if [[ ! -f "$file.part" ]] || ! printf '%s  %s\n' "$sha" "$file.part" | sha256sum -c - > /dev/null 2>&1; then
        curl --fail --location --retry 5 --continue-at - --output "$file.part" "$url"
    fi
    printf '%s  %s\n' "$sha" "$file.part" | sha256sum -c -
    mv "$file.part" "$file"
}

case ${1:-} in
    olmoe)
        download https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/7448e4317d367a3d6838fe367fe996758da6fc6e/OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf \
            "$dir/olmoe.gguf" 3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe ;;
    qwen3)
        file=Qwen3-30B-A3B-Q4_K_M.gguf
        download "https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF/resolve/d5b1d57bd0b504ac62ae6c725904e96ef228dc74/$file" \
            "$dir/$file" 9f1a24700a339b09c06009b729b5c809e0b64c213b8af5b711b3dbdfd0c5ba48 ;;
    qwen4)
        url=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q3_K_XL
        first=Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
        second=Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf
        download "$url/$first" "$dir/qwen4/$first" 8f74f0d5a9dda914c5dc2046249002d529cdbb84155559514921779d68b61810
        download "$url/$second" "$dir/qwen4/$second" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 ;;
    *) echo "Usage: bash experiments/wsl/download.sh olmoe|qwen3|qwen4" >&2; exit 2 ;;
esac
