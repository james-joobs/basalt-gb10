# basalt-gb10

![basalt-gb10 · Batched LLM inference with DFlash 2 on NVIDIA DGX Spark](docs/gb10/banner.svg)

**[Installation guide](docs/gb10/install.md) · [한국어 설치 가이드](docs/gb10/install.ko.md) · [Benchmarks](#measurements) · [Memory](#how-it-uses-unified-memory) · [API](docs/api.md) · [Contribute](#contributing) · [MIT](LICENSE)**

**Serve Qwen3.8-27B with DFlash 2 on a single NVIDIA GB10.** This community fork of [Basalt v0.11.0](https://github.com/jesdga95/basalt/tree/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) targets concurrent inference on DGX Spark. It batches draft work, reuses recurrent state and changes how the GPU reads NVFP4 weights from unified memory.

| 16 simultaneous requests | Basalt v0.11.0 | basalt-gb10 | Change |
|:---|---:|---:|---:|
| English · tok/s | 139.18 | 279.84 | **+101.1%** |
| Korean · tok/s | 138.65 | 199.37 | **+43.8%** |

**One GB10, two runs per engine.** Aggregate output throughput for short prompts with a 200-token cap. The mean peak drop in available system RAM rose from 30.01 to 31.99 GiB. Both engines passed 30 of 32 short answer checks. [See the comparison and its limits](docs/gb10/comparison.md).

[![Arm64 build and CPU tests](https://github.com/james-joobs/basalt-gb10/actions/workflows/gb10.yml/badge.svg?branch=gb10)](https://github.com/james-joobs/basalt-gb10/actions/workflows/gb10.yml) · [v0.1.0 release](https://github.com/james-joobs/basalt-gb10/releases/tag/v0.1.0)

## Build and serve

| Installation | Get started |
|---|---|
| [Prebuilt Linux Arm64 archive](docs/gb10/binary.md) | Skip compilation on a compatible GB10 host. |
| [Native installer](docs/gb10/installer.md) | After prerequisites and cloning, run `./tools/gb10_install.sh` and use the printed launch command. |
| [Docker Compose](docs/gb10/docker.md) | Run `docker compose up -d --build` from a clean clone. Add the [Open WebUI profile](docs/gb10/docker.md#4-optional-open-webui) for a browser interface. |
| Manual build below | Choose your toolkit and inspect each step. |

All four routes use a separate model download. Review the model license before starting.

New to Spark? Start with the **[step-by-step guide](docs/gb10/install.md)** or **[한국어 가이드](docs/gb10/install.ko.md)** for system packages, CUDA checks and troubleshooting.

### 1. Build the engine

Use a Linux Arm64 GB10 host with a working NVIDIA driver, CUDA Toolkit 13.x including cuBLAS, GCC 13+, CMake 3.24+, Ninja, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), curl and jq. Run these commands on the Spark with NVIDIA’s `nvcc` on your PATH.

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

### 2. Download and verify the model

The [Qwen3.8-27B QUASAR NVFP4](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/531b0d26ccfb8d144b46d81a4f6ed295e75098b9) pack is a separate 21.15 GB download. It includes DFlash 2, enabled by default. Run from the repository root and check for `OK` before starting the server.

```sh
uvx hf download jesdga/Qwen3.8-27B-Basalt \
  Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --revision 531b0d26ccfb8d144b46d81a4f6ed295e75098b9 --local-dir models
echo '5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba  models/Qwen3.8-27B-QUASAR-NVFP4.basalt' | sha256sum -c -
```

### 3. Start the local API in terminal A

Keep this terminal open. The server listens on loopback and requests up to 16 concurrent slots. Check the granted slot count in the startup log.

```sh
bin/basalt serve models/Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 --kv int8 --max-context 8192 --max-running 16
```

### 4. Send a request from terminal B

Open a second shell **on the same Spark** once the model has loaded. This example reads the server’s model ID and prints the assistant’s reply. Look for **42**.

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

Stop with **Ctrl+C** in terminal A. Next time, repeat steps 3 and 4 from this checkout. See [client API](docs/api.md), [model details](docs/models/qwen38-27b.md) or [compare on your own GB10](#compare-on-your-own-gb10).

## Measurements

Two clean public builds on one GB10, each with DFlash 2, INT8 KV, 8,192-token context and 16 slots. Runs alternated in upstream → fork → fork → upstream order. The native builds used CUDA 13.5. Rates include prompt processing and the wait for the last response.

![Upstream and fork throughput at one, four, eight and sixteen requests](docs/gb10/release-throughput.svg)

| Requests | Basalt EN | Fork EN | Change | Basalt KO | Fork KO | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.06 | 29.95 | **+6.7%** | 17.50 | 18.90 | **+8.0%** |
| 4 | 89.48 | 106.02 | **+18.5%** | 52.23 | 65.09 | **+24.6%** |
| 8 | 134.82 | 176.18 | **+30.7%** | 90.00 | 120.67 | **+34.1%** |
| 16 | 139.18 | 279.84 | **+101.1%** | 138.65 | 199.37 | **+43.8%** |

At 16 requests, the mean of the two server-reported batch medians went from 3.35 to 1.05 seconds in English and 3.40 to 0.93 seconds in Korean.

| Sampled memory in GiB | Basalt | Fork |
|---|---:|---:|
| Drop in available RAM after loading | 25.88 | 26.85 |
| Largest drop during the workload | 30.01 | 31.99 |

The fork used about **1.98 GiB more** by this system-wide peak estimate. Higher throughput comes with a memory cost on this workload.

**Quality checks.** For each engine, all 32 short replies matched between sequential and batched requests. Both scored 15/16 in each language. A separate eight-prompt mixed batch produced three identical texts across engines. Both missed a multi-step distance problem. This small check does not establish general quality parity.

[Method and examples](docs/gb10/comparison.md) · [Per-run timings](docs/gb10/release-results.csv) · [Memory data](docs/gb10/release-memory.csv) · [Repeat the comparison](#compare-on-your-own-gb10)

<details>
<summary>Historical development results and earlier same-build controls</summary>

These historical runs compare GB10 batching off and on in the same Basalt v0.11.0-based binary. The current public branch includes later changes. Its native engine was built on GB10 with CUDA 13.5. The table below isolates the initial batching change. The direct upstream comparison above uses separate public builds.

![English aggregate throughput by concurrency, from one to 32 requests](docs/gb10/throughput.svg)

| Concurrent requests | Basalt EN | GB10 EN | Change | Basalt KO | GB10 KO | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.8 | 28.8 | 0% | 17.9 | 17.9 | 0% |
| 4 | 90.7 | 96.0 | +6% | 53.9 | 57.1 | +6% |
| 8 | 136.4 | 149.6 | +10% | 90.8 | 101.4 | +12% |
| **16** | **140.4** | **229.2** | **+63%** | **140.7** | **160.6** | **+14%** |
| 32¹ | 196.0 | 261.7 | +34% | 197.8 | 217.2 | +10% |

All throughput values are aggregate output tokens per second, including prompt processing, measured until the last request finished. ¹ The 32-request case has only one run per setting. [Per-run measurements and first-token times](docs/gb10/throughput.csv).

<details>
<summary>Test conditions, first-token latency and output agreement</summary>

- **Setup.** One GB10, Qwen3.8-27B QUASAR NVFP4, DFlash 2, INT8 KV, 8,192-token context, greedy decoding, reasoning disabled, 200 generated tokens per request. Both settings used the same model placement. The historical GPU power limit was not recorded.
- **Control.** The original experiment used a v0.11.0-based executable with GB10 batch optimizations off, then on, on, off. Each setting averaged two runs at 1, 4, 8 and 16 requests. The 32-request comparison used a separate server configuration. The exact intermediate revision was not archived for release. These figures describe the batching feature and do not measure a clean upstream binary against today's fork.
- **First-token latency.** At 16 requests the median server-reported time went from 3.4 to 3.2 seconds in English and stayed at 3.4 seconds in Korean. At 32 Korean requests it rose from 6.8 to 7.0 seconds. Logs had 0.1-second resolution. Client streaming latency was not measured.
- **Output checks.** Across four baseline/optimized pairings at 16 requests, 14–16 of 16 texts matched exactly in each language. Two baseline runs matched on 15 English and 14 Korean texts. In 36 multi-turn comparisons, 30–31 matched across settings and 30 matched between baseline runs. Exact text agreement does not establish answer quality. Batch shape and draft precision can change outputs, even at temperature zero.

</details>

<details>
<summary>Later development builds and the 64-question English workload</summary>

Separate development builds reached the following rates. They used different workloads or revisions, so no speedup against the table above is inferred.

| Workload | Concurrency | English tok/s | Korean tok/s |
|---|---:|---:|---:|
| Weight tiling and draft-head revision | 1 | 30.2 | 19.3 |
| Same revision | 4 | 100.4 | 61.4 |
| Same revision | 16 | 239.0 | 170.4 |
| Short-prompt DFlash build, 64 distinct English questions | 16 | **315.66** | — |

The last result combines four groups of 16, each run twice, with a 200-token cap. The first 32 questions yielded 305.38 tok/s and the other 32 yielded 326.65 tok/s. The combined rate divides all 25,600 tokens by total elapsed batch time. It used burst coalescing, which is opt-in here. Prompt mix matters. Long contexts, sustained production traffic and other models need independent measurements.

</details>

</details>

## How it uses unified memory

GB10 shares memory between CPU and GPU. Moving the same state back and forth on each short decoding step can cost more than keeping a small amount of extra working data.

| Change | Effect on the data path |
|---|---|
| [Deferred recurrent updates](src/dense/session_decode.cpp) | Retain compact inputs for up to 12 committed rows and apply them with subsequent work. This avoids repeatedly writing a large Gated DeltaNet state for every slot. |
| [Batched DFlash context](src/dense/session_draft.cpp) | Combine per-request context updates into a shared pass. Keep speculative decoding available at higher concurrency. |
| [NVFP4 layout](src/dense/model.cpp) | Reorder eligible codes at load time into contiguous 16 KiB tiles. The stored code values and file on disk stay unchanged. |
| [Draft scoring](src/dense/model_planes.cpp) | Use a compact NVFP4 copy of the FP8 output head for drafting. The target checks proposals with its original head. |
| [Prompt and output handling](src/dense/session_internal.hpp) | Fold eligible short prompts into shared windows. Sample directly from batch logits when a request will not need them again. |

**Memory budget.** The original logs reported 16.0 GiB of CUDA placement and 2.4 GiB of host placement for the model in both configurations. Those are logical allocations on shared memory. Peak usage also includes KV, scratch space, the server and the OS. Deferred updates can add about 32 MB per slot and the optional draft head about 0.75 GB for this pack. Tiling needs temporary loading space. The optimization targets memory traffic. In our direct test the fork consumed more available memory at peak.

### Controls

Set these variables before starting the server. The main fast path checks for an integrated GPU and a single, unsplit model. Other integrated GPUs have not been validated.

| Variable | Behavior |
|---|---|
| `BASALT_GB10=0` | Disable the integrated-memory fast path for a same-build control. Enabled automatically on eligible systems. |
| `BASALT_TILED=0` | Preserve the original weight layout. |
| `BASALT_DRAFT_HEAD=0` | Skip the extra NVFP4 draft head when memory is tight. |
| `BASALT_GB10_JOIN=1` | Opt into burst coalescing on the Python server. Wait up to 6 ms for a peer, then up to 25 ms more to fill the batch. Leave unset for latency-sensitive traffic. |

## Compare on your own GB10

See the [test procedure](docs/gb10/comparison.md#repeat-on-another-spark) and [quality client](tools/gb10_quality.py). For an independent baseline, build [upstream v0.11.0](https://github.com/jesdga95/basalt/tree/v0.11.0) in a separate checkout with the same compiler and flags. Use one server at a time, the same pack and the same arguments. For a same-build control instead, prefix the server command with `BASALT_GB10=0`. Label which control you used.

Run the [local workload](tools/gb10_load.py) in a second terminal after each server restart. It sends fixed public prompts and prints only aggregate timing and token counts. It makes real requests. It does not write response bodies to disk.

```sh
python3 tools/gb10_load.py --port 8080 --slots 16
# For a separate server started with --max-running 32
python3 tools/gb10_load.py --port 8080 --slots 32
```

Run baseline → fork → fork → baseline. Each invocation warms up twice, then submits English followed by Korean at each concurrency. The 32-request mode adds a second set of prompts asking for examples. Record both Git revisions, power limits, toolkit and driver, memory placement and granted slots. Keep other GPU work idle. The harness is a new implementation of the workload and has no access to the original test environment.

## Contributing

[Arm64 build and CPU tests](docs/gb10/ci.md) · [Workflow runs](https://github.com/james-joobs/basalt-gb10/actions/workflows/gb10.yml)

[Get installation help](https://github.com/james-joobs/basalt-gb10/issues/new?template=installation.md) · [Share a GB10 result or report a regression](https://github.com/james-joobs/basalt-gb10/issues/new?template=gb10.md)

Especially useful are peak unified-memory measurements, first-token latency under sustained traffic and cases where a larger batch is slower. Include sanitized numbers and a small public reproduction. Omit private prompts, machine names, absolute paths and credentials.

Target the **gb10** branch of this fork for pull requests. The inherited [contribution guidelines](CONTRIBUTING.md) and [build notes](docs/building.md) describe the underlying engine. The **main** branch is the upstream snapshot from when this fork was created.

## Credits and license

An independent fork of [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo and contributors. Thanks to the upstream developers, [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) and [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). No official affiliation or endorsement is implied.

Source is distributed under the [MIT license](LICENSE) with the applicable [third-party notices and licenses](THIRD_PARTY_LICENSES). The Linux Arm64 release includes the engine and server. Model packs are distributed separately by their publishers. Model licenses apply separately.
