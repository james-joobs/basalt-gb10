#!/usr/bin/env bash
# Prepare a native GB10 checkout. Serving remains an explicit bin/basalt command.
set -euo pipefail
cd "$(dirname "$0")/.."

fail() {
    echo "GB10 setup failed: $*" >&2
    exit 1
}

download=true
jobs=8
while (($#)); do
    case "$1" in
        --skip-download) download=false ;;
        --jobs)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || fail "--jobs needs a positive integer"
            jobs=$2
            shift ;;
        -h|--help)
            echo "Usage: tools/gb10_install.sh [--jobs N] [--skip-download]"
            echo "Build locally with N jobs (default 8), sync Python, check the system"
            echo "and download a 21.15 GB model unless --skip-download is set."
            exit 0 ;;
        *) fail "unknown option. See --help" ;;
    esac
    shift
done

file=Qwen3.8-27B-QUASAR-NVFP4.basalt
revision=531b0d26ccfb8d144b46d81a4f6ed295e75098b9
digest=5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba

echo "Checking GB10 prerequisites"
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || fail "requires Linux Arm64 on GB10"
required=(nvidia-smi nvcc g++ cmake ninja uv)
if $download; then
    required+=(uvx sha256sum)
fi
for tool in "${required[@]}"; do
    command -v "$tool" >/dev/null || fail "missing $tool. See docs/gb10/install.md"
done
nvidia-smi -L | grep -i 'GB10' >/dev/null || fail "no GB10 detected by nvidia-smi"
nvcc --version | grep 'release 13\.' >/dev/null || fail "select NVIDIA CUDA Toolkit 13.x on PATH"
[[ $(g++ -dumpversion | cut -d. -f1) -ge 13 ]] || fail "requires GCC 13 or newer"
CUDACXX=$(command -v nvcc)
export CUDACXX

echo "Building Qwen3.8-27B support for sm_121"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=qwen35 \
    -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF
cmake --build build --target basalt -j "$jobs"
uv sync --locked --python 3.12
bin/basalt doctor --host 127.0.0.1 --port 8080

if ! $download; then
    echo "Build complete. Model download and verification skipped."
    exit 0
fi

if [[ ! -e models/$file && ! -L models/$file ]]; then
    echo "Downloading the 21.15 GB model pack"
    uvx hf download jesdga/Qwen3.8-27B-Basalt "$file" --revision "$revision" --local-dir models
fi
[[ -f models/$file ]] || fail "expected a regular model file"
echo "Verifying SHA-256"
printf '%s  %s\n' "$digest" "models/$file" | sha256sum -c - ||
    fail "check the model revision and move the mismatched file aside before retrying"
echo "Setup complete. Start the local API from the repository root with"
echo "bin/basalt serve models/$file --host 127.0.0.1 --port 8080 --kv int8 --max-context 8192 --max-running 16"
