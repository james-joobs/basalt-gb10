# Install basalt-gb10 on DGX Spark

[← basalt-gb10](../../README.md) · [한국어](install.ko.md) · [API](../api.md) · [Docker](docker.md) · [Installer](installer.md) · [Prebuilt archive](binary.md)

Run steps 1–5 in terminal A on the Spark. Use a second session on the same machine for step 6. The examples use Bash and Ubuntu 24.04 on Arm64. Start in a writable directory. Allow space for the 21.15 GB model plus the build, Python environment and download cache.

## 1. Check the GPU and CUDA compiler

```sh
uname -m
nvidia-smi
command -v nvcc
nvcc --version
df -h .
```

Look for `aarch64`, a visible GB10 GPU and `release 13.x` from NVIDIA’s `nvcc`. The CUDA version in `nvidia-smi` describes driver compatibility. Check the installed toolkit separately with `nvcc`. The native build was checked with CUDA 13.5.

If the compiler is installed under the default CUDA directory, run `export PATH="/usr/local/cuda/bin:$PATH"` and repeat the checks. If missing, install the [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) for your Arm64 system including cuBLAS. Resolve driver issues before continuing.

## 2. Install build and client tools

```sh
sudo apt update
sudo apt install -y build-essential cmake ninja-build git curl jq ca-certificates pipx
g++ --version
cmake --version
ninja --version
```

Check for GCC 13+ and CMake 3.24+. If you already have `uv` and `uvx`, skip this next block. Otherwise install [uv](https://docs.astral.sh/uv/getting-started/installation/) for your user account.

```sh
pipx install uv
pipx ensurepath
export PATH="$HOME/.local/bin:$PATH"
uv --version
uvx --version
```

## 3. Build the gb10 branch

Clone this fork once. The `qwen35` build option includes Qwen3.8-27B. Architecture `121` selects GB10. The last command creates the server environment in `.venv` using the lockfile.

```sh
git clone --branch gb10 https://github.com/james-joobs/basalt-gb10.git
cd basalt-gb10
export CUDACXX="$(command -v nvcc)"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=qwen35 \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF
cmake --build build --target basalt -j 8
uv sync --locked --python 3.12
```

Stay in the repository root. Confirm `gb10` and `Build OK`, then review the CUDA and cuBLAS checks.

```sh
git branch --show-current
test -x bin/basalt && test -x .venv/bin/python && echo "Build OK"
bin/basalt doctor
```

## 4. Download one pack and check its SHA-256

The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) fetches a pinned revision of [Qwen3.8-27B QUASAR NVFP4](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/531b0d26ccfb8d144b46d81a4f6ed295e75098b9). Review its license before use. DFlash 2 is included. No second model server is needed.

```sh
uvx hf download jesdga/Qwen3.8-27B-Basalt \
  Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --revision 531b0d26ccfb8d144b46d81a4f6ed295e75098b9 --local-dir models
echo '5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba  models/Qwen3.8-27B-QUASAR-NVFP4.basalt' | sha256sum -c -
```

Continue only when the filename is followed by `OK`. If interrupted, rerun the block. If verification fails, check the revision, filename and free disk space before downloading again.

## 5. Terminal A — start the server

```sh
bin/basalt serve models/Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 --kv int8 --max-context 8192 --max-running 16
```

Keep this process running. The API is local to the Spark. With SSH, open another SSH session to the same machine for the next step. Wait for model loading to finish.

| Setting | Effect |
|---|---|
| `--kv int8` | Use INT8 for the key/value cache. |
| `--max-context 8192` | Budget 8,192 tokens for prompt and output together. |
| `--max-running 16` | Request up to 16 active slots. Check the actual count at startup. |

## 6. Terminal B — verify the first reply

Check health, discover the model ID and send a non-streaming chat request.

```sh
base=http://127.0.0.1:8080
curl -fsS "$base/health" | jq -e '.loaded == true' &&
model=$(curl -fsS "$base/v1/models" | jq -er '.data[0].id') &&
jq -n --arg model "$model" '{
  model: $model, stream: false, temperature: 0, reasoning_effort: "none",
  max_tokens: 64, messages: [{role: "user", content: "What is 17 + 25? Reply with the number only."}]
}' | curl -fsS "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' --data-binary @- |
  jq -er '.choices[0].message.content | select(length > 0)'
```

The answer should contain **42**. This checks the request path only. Stop the server with **Ctrl+C** in terminal A. To restart, return to the repository root and repeat steps 5–6.

## Troubleshooting

| Symptom | Next step |
|---|---|
| Wrong CUDA compiler or SVE error | Fix PATH in step 1. Repeat step 3 from `export CUDACXX` with `cmake --fresh -S .` in place of `cmake -S .` to reset cached settings. |
| Build killed | Retry the build with `-j 4` and close other memory-heavy programs. |
| Python import error | Repeat `uv sync --locked --python 3.12` at the repository root. |
| Out of memory at startup | Try `--max-running 1` first, then increase gradually. Check [memory controls](../../README.md#controls). |
| Connection refused or port busy | Check terminal A and wait for readiness. If 8080 is occupied, use 8081 in both steps 5 and 6. |

## Update an existing checkout

Stop the server. On a clean `gb10` branch with the build directory from step 3, run the following and repeat steps 5–6.

```sh
git pull --ff-only origin gb10
cmake --build build --target basalt -j 8
uv sync --locked --python 3.12
```

[Report a setup issue](https://github.com/james-joobs/basalt-gb10/issues/new?template=installation.md) · [Arm64](../arm64.md) · [Benchmark guide](../../README.md#compare-on-your-own-gb10)
