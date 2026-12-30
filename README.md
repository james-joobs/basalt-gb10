# basalt-gb10

**Serve Qwen3.8-27B with DFlash 2 on a single NVIDIA GB10.** This community fork of [Basalt v0.11.0](https://github.com/jesdga95/basalt/tree/14a54d72362ff3c92d15acc19fd3054cf20bc3b6) targets concurrent inference on DGX Spark. It batches draft work, reuses recurrent state and changes how the GPU reads NVFP4 weights from unified memory.

**16 concurrent requests · 140.4 → 229.2 English tokens/s (+63%) · 140.7 → 160.6 Korean tokens/s (+14%).** These are historical measurements of the initial GB10 batching changes against Basalt's baseline behavior in the same build. The public branch includes further changes. Its native engine was built on GB10, but this exact branch has no new performance run.

[Build and serve](#build-and-serve) · [Measurements](#measurements) · [Memory](#how-it-uses-unified-memory) · [Reproduce](#compare-on-your-own-gb10) · [Report a result](https://github.com/james-joobs/basalt-gb10/issues/new?template=gb10.md)

![Historical English throughput with Basalt baseline behavior and GB10 batching enabled, at one through 32 simultaneous requests](docs/gb10/throughput.svg)

## Build and serve

Use Linux Arm64 on GB10, a CUDA 13 toolkit with cuBLAS, a compatible driver, GCC 13+, Ninja, CMake 3.24+ and [uv](https://docs.astral.sh/uv/). The native build was checked with CUDA 13.5. The commands below build just the architecture for the 27B pack. See [building](docs/building.md) and [Arm64](docs/arm64.md) for other options.

```sh
git clone --branch gb10 https://github.com/james-joobs/basalt-gb10.git
cd basalt-gb10
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=qwen35 \
  -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF
cmake --build build --target basalt -j 8
uv sync --locked
```

Obtain the [official Basalt pack for Qwen3.8-27B](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) separately. With the Hugging Face CLI installed, run the following from the repository root. The pack includes DFlash 2 and enables it by default. No training or separate draft server is required.

```sh
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
bin/basalt serve models/Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 --kv int8 --max-context 8192 --max-running 16
```

Once the server is ready, try `curl http://127.0.0.1:8080/v1/models`. The [API](docs/api.md) supports OpenAI and Anthropic clients. Check the number of slots actually granted before measuring. The [model guide](docs/models/qwen38-27b.md) describes the pack, precision and context limits.

## Measurements

The target workload is **many short prompts arriving together**. One request showed no gain in the original batching comparison. The largest measured speedup was at 16 English requests.

| Concurrent requests | Basalt EN | GB10 EN | Change | Basalt KO | GB10 KO | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.8 | 28.8 | 0% | 17.9 | 17.9 | 0% |
| 4 | 90.7 | 96.0 | +6% | 53.9 | 57.1 | +6% |
| 8 | 136.4 | 149.6 | +10% | 90.8 | 101.4 | +12% |
| **16** | **140.4** | **229.2** | **+63%** | **140.7** | **160.6** | **+14%** |
| 32¹ | 196.0 | 261.7 | +34% | 197.8 | 217.2 | +10% |

All throughput values are aggregate output tokens per second, including prompt processing, measured until the last request finished. ¹ The 32-request case has only one run per setting. [Per-run measurements and first-token times](docs/gb10/throughput.csv).

- **Setup.** One GB10, Qwen3.8-27B QUASAR NVFP4, DFlash 2, INT8 KV, 8,192-token context, greedy decoding, reasoning disabled, 200 generated tokens per request. Both settings used the same model placement. The historical GPU power limit was not recorded.
- **Control.** The original experiment used a v0.11.0-based executable with GB10 batch optimizations off, then on, on, off. Each setting averaged two runs at 1, 4, 8 and 16 requests. The 32-request comparison used a separate server configuration. The exact intermediate revision was not archived for release. These figures describe the batching feature and do not measure a clean upstream binary against today's fork.
- **First-token latency.** At 16 requests the median server-reported time went from 3.4 to 3.2 seconds in English and stayed at 3.4 seconds in Korean. At 32 Korean requests it rose from 6.8 to 7.0 seconds. Logs had 0.1-second resolution. Client streaming latency was not measured.
- **Output checks.** Across four baseline/optimized pairings at 16 requests, 14–16 of 16 texts matched exactly in each language. Two baseline runs matched on 15 English and 14 Korean texts. In 36 multi-turn comparisons, 30–31 matched across settings and 30 matched between baseline runs. Exact text agreement does not establish answer quality. Batch shape and draft precision can change outputs, even at temperature zero.

### Later DFlash measurements

Separate development builds reached the following rates. They used different workloads or revisions, so no speedup against the table above is inferred.

| Workload | Concurrency | English tok/s | Korean tok/s |
|---|---:|---:|---:|
| Weight tiling and draft-head revision | 1 | 30.2 | 19.3 |
| Same revision | 4 | 100.4 | 61.4 |
| Same revision | 16 | 239.0 | 170.4 |
| Short-prompt DFlash build, 64 distinct English questions | 16 | **315.66** | — |

The last result combines four groups of 16, each run twice, with a 200-token cap. The first 32 questions yielded 305.38 tok/s and the other 32 yielded 326.65 tok/s. The combined rate divides all 25,600 tokens by total elapsed batch time. It used burst coalescing, which is opt-in here. Prompt mix matters. Long contexts, sustained production traffic and other models need independent measurements.

## How it uses unified memory

GB10 shares memory between CPU and GPU. Moving the same state back and forth on each short decoding step can cost more than keeping a small amount of extra working data.

| Change | Effect on the data path |
|---|---|
| [Deferred recurrent updates](src/dense/session_decode.cpp) | Retain compact inputs for up to 12 committed rows and apply them with subsequent work. This avoids repeatedly writing a large Gated DeltaNet state for every slot. |
| [Batched DFlash context](src/dense/session_draft.cpp) | Combine per-request context updates into a shared pass. Keep speculative decoding available at higher concurrency. |
| [NVFP4 layout](src/dense/model.cpp) | Reorder eligible codes at load time into contiguous 16 KiB tiles. The stored code values and file on disk stay unchanged. |
| [Draft scoring](src/dense/model_planes.cpp) | Use a compact NVFP4 copy of the FP8 output head for drafting. The target checks proposals with its original head. |
| [Prompt and output handling](src/dense/session_internal.hpp) | Fold eligible short prompts into shared windows. Sample directly from batch logits when a request will not need them again. |

**Memory budget.** The original logs reported 16.0 GiB of CUDA placement and 2.4 GiB of host placement for the model in both configurations. Those are logical allocations on shared memory. Peak usage also includes KV, scratch space, the server and the OS. Deferred updates can add about 32 MB per slot and the optional draft head about 0.75 GB for this pack. Tiling needs temporary loading space. The optimization targets memory traffic. A reduction in peak memory usage has not been demonstrated.

### Controls

Set these variables before starting the server. The main fast path checks for an integrated GPU and a single, unsplit model. Other integrated GPUs have not been validated.

| Variable | Behavior |
|---|---|
| `BASALT_GB10=0` | Disable the integrated-memory fast path for a same-build control. Enabled automatically on eligible systems. |
| `BASALT_TILED=0` | Preserve the original weight layout. |
| `BASALT_DRAFT_HEAD=0` | Skip the extra NVFP4 draft head when memory is tight. |
| `BASALT_GB10_JOIN=1` | Opt into burst coalescing on the Python server. Wait up to 6 ms for a peer, then up to 25 ms more to fill the batch. Leave unset for latency-sensitive traffic. |

## Compare on your own GB10

For an independent baseline, build [upstream v0.11.0](https://github.com/jesdga95/basalt/tree/v0.11.0) in a separate checkout with the same compiler and flags. Use one server at a time, the same pack and the same arguments. For a same-build control instead, prefix the server command with `BASALT_GB10=0`. Label which control you used.

Run the [local workload](tools/gb10_load.py) in a second terminal after each server restart. It sends fixed public prompts and prints only aggregate timing and token counts. It makes real requests. It does not write response bodies to disk.

```sh
python3 tools/gb10_load.py --port 8080 --slots 16
# For a separate server started with --max-running 32
python3 tools/gb10_load.py --port 8080 --slots 32
```

Run baseline → fork → fork → baseline. Each invocation warms up twice, then submits English followed by Korean at each concurrency. The 32-request mode adds a second set of prompts asking for examples. Record both Git revisions, power limits, toolkit and driver, memory placement and granted slots. Keep other GPU work idle. The harness is a new implementation of the workload and has no access to the original test environment.

## Contributing

[Share a GB10 result or report a regression](https://github.com/james-joobs/basalt-gb10/issues/new?template=gb10.md). Especially useful are peak unified-memory measurements, first-token latency under sustained traffic and cases where a larger batch is slower. Include sanitized numbers and a small public reproduction. Omit private prompts, machine names, absolute paths and credentials.

Target the **gb10** branch of this fork for pull requests. The inherited [contribution guidelines](CONTRIBUTING.md) and [build notes](docs/building.md) describe the underlying engine. The **main** branch is the upstream snapshot from when this fork was created.

## Credits and license

An independent fork of [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo and contributors. Thanks to the upstream developers, [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) and [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2). No official affiliation or endorsement is implied.

Source is distributed under the [MIT license](LICENSE) with the applicable [third-party notices and licenses](THIRD_PARTY_LICENSES). Model packs and executable binaries are not distributed by this fork. Model licenses apply separately.
