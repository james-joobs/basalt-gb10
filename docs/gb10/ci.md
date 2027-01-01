# GB10 continuous integration

[Workflow](../../.github/workflows/gb10.yml) · [Run history](https://github.com/james-joobs/basalt-gb10/actions/workflows/gb10.yml) · [Installation](install.md)

Pushes to `gb10` and pull requests targeting it trigger a clean build. Pushes that only change the README or files under `docs/` skip the build. Maintainers can also select **Actions → GB10 build and tests → Run workflow** and choose `gb10`. A newer run for the same branch or pull request cancels the older one.

| Check | Scope |
|---|---|
| Scripts | Bash syntax for the installer and Python compilation for both GB10 clients |
| Configure | GitHub-hosted Ubuntu 24.04 Arm64 runner, CUDA 13.0 toolkit, Python 3.12 and locked server dependencies |
| Compile | Release build of the `qwen35` engine and test targets for CUDA architecture 121 |
| Test | CTest entries labeled `cpu`, excluding AVX-512. An empty test selection fails the job. |

The [hosted runner](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) uses a fresh Arm64 VM with no GB10 GPU. The workflow uses a read-only repository token, omits saved checkout credentials and needs no model pack or secrets. It publishes no binaries. Verify GPU execution, throughput, memory and output quality separately on [real hardware](../../README.md#compare-on-your-own-gb10).

## Reproduce a build failure

Follow the [Arm64 installation steps](install.md) through the source checkout and environment setup. In the repository root, with the toolkit's `nvcc` on PATH, use a separate build directory for tests.

```sh
export CUDACXX="$(command -v nvcc)"
uv sync --locked --python 3.12
cmake -S . -B build-ci -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=qwen35 \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-ci --parallel 4
ctest --test-dir build-ci -L cpu -LE avx512 -j 4 \
  --output-on-failure --timeout 300 --no-tests=error
```

The build still writes executables into `bin/`. Use a separate checkout to preserve an existing server binary. When reporting failures, share the public run link or a sanitized excerpt and remove local paths and machine identifiers.
