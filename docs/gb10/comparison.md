# Comparing basalt-gb10 with upstream Basalt on GB10

[Overview](../../README.md#measurements) · [Timing data](release-results.csv) · [Memory samples by run](release-memory.csv) · [Answer checks](../../tools/gb10_quality.py)

## What was compared

Two separate public checkouts on the same GB10. The upstream engine came from [Basalt v0.11.0](https://github.com/jesdga95/basalt/commit/14a54d72362ff3c92d15acc19fd3054cf20bc3b6). The fork used the engine and server from [6c00a0ad](https://github.com/james-joobs/basalt-gb10/commit/6c00a0adceae1e3a9137d84a84959a71202008b1). The installer, packaging, workflow, clients and documentation added for v0.1.0 leave those inference sources unchanged.

- **Host** — Linux Arm64, Ubuntu 24.04.5, one NVIDIA GB10, driver 620.73.04, CUDA 13.5.79, GCC 13.3.0, CMake 3.28.3. The driver reported no GPU power limit value. Existing host services remained running. No other benchmark or build ran on this host during timing.
- **Build** — Release, Ninja, CUDA architecture 121, `BASALT_MODELS=qwen35`, tests and automated Python environment off. Both servers used their locked Python 3.12 environment.
- **Model** — [Qwen3.8-27B QUASAR NVFP4 with DFlash 2](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/531b0d26ccfb8d144b46d81a4f6ed295e75098b9). Both used the same verified file. Draft window 16, INT8 KV, context 8,192, 16 slots requested and granted. Default optimization flags. Burst coalescing off.
- **Traffic** — Local HTTP, non-streaming, greedy decoding with reasoning disabled. After two warm-up prompts the [load client](../../tools/gb10_load.py) submitted English and then Korean at each concurrency in ascending order. Each request asked for an explanation of a public topic with a 200-token output cap.
- **Order** — Fresh server process and clean user cache for each run. Upstream → fork → fork → upstream. One test server at a time. No recompilation between runs.

## Installation checks

The pinned model downloaded through the native guide and passed SHA-256 verification. Both clean builds passed `basalt doctor`. Re-running the native installer reused the build and verified the pack. The extracted release archive and the Compose service each answered the README arithmetic example with **42** on GB10. Compose used a verified pack copied into a new volume. Only the optional Open WebUI configuration was checked. The throughput results below come from the native source builds.

## Throughput and latency

Throughput is total returned output tokens divided by client wall time from batch submission to the last complete response. It includes prompt processing. Tables show the arithmetic mean of two rates per engine. Each batch's server-reported median time to first token (TTFT) comes from individual request logs rounded to 0.1 seconds. Client streaming latency and sustained serving were outside this test.

| Requests | Basalt EN | Fork EN | Change | Basalt KO | Fork KO | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 28.06 | 29.95 | **+6.7%** | 17.50 | 18.90 | **+8.0%** |
| 4 | 89.48 | 106.02 | **+18.5%** | 52.23 | 65.09 | **+24.6%** |
| 8 | 134.82 | 176.18 | **+30.7%** | 90.00 | 120.67 | **+34.1%** |
| 16 | 139.18 | 279.84 | **+101.1%** | 138.65 | 199.37 | **+43.8%** |

At 16 requests, the mean of the two server-reported batch medians went from 3.35 to 1.05 seconds in English and 3.40 to 0.93 seconds in Korean.

## Unified memory

| Sampled memory in GiB | Basalt | Fork |
|---|---:|---:|
| Drop in available RAM after loading | 25.88 | 26.85 |
| Largest drop during the workload | 30.01 | 31.99 |

For each launch, read `MemAvailable` from Linux `/proc/meminfo` before starting the server. Sample every 0.5 seconds plus collection time. Subtract each sample from the pre-launch reading and convert KiB to GiB. The ready reading follows the health check and a two-second pause. The peak covers warm-up and timed requests. Each summary value averages two runs.

The [memory CSV](release-memory.csv) also gives the largest sampled sum of process-tree PSS from `/proc/<pid>/smaps_rollup` and the engine's logical KV pool. PSS can omit GPU allocations. The KV pool is a capacity figure. Neither can be added to the system delta. Both engines reported 16.0 GiB of CUDA placement and 2.4 GiB of host placement for weights. The GB10 driver returned N/A for dedicated GPU memory usage. OS caching, other processes and sampling intervals limit precision.

The fork used about **1.98 GiB more** by this system-wide peak estimate. Higher throughput comes with a memory cost on this workload.

## What the answers showed

The [32-item client](../../tools/gb10_quality.py) tests arithmetic, text transformation, extraction, basic facts and short translation. Each engine answered the same questions sequentially and then in two groups of 16 by language. Matching uses Unicode NFC, trimmed whitespace and case folding. The repeatability column compares the original reply strings within an engine.

| Engine | English single / batch | Korean single / batch | Unchanged across batch sizes |
|---|---:|---:|---:|
| Basalt v0.11.0 | 15/16 · 15/16 | 15/16 · 15/16 | 32/32 |
| basalt-gb10 | 15/16 · 15/16 | 15/16 · 15/16 | 32/32 |

Each engine missed one English text check and one Korean math check in both modes. These are short, exact-answer checks. The sample is too small to establish equal general accuracy.

A separate mixed batch of eight open-ended prompts (four per language, up to 180 tokens each) covered science, percentages, Python, summarization and travel. Three of eight response strings matched across engines. Both correctly found the net 4% decrease after raising a price by 20% and then lowering it by 20%. Both failed the two-leg travel problem. Driving at 60 km/h for 30 minutes and 90 km/h for 20 minutes gives 60 km at an average of 72 km/h. Upstream reported 30 km and 72 km/h. The fork reported 35 km and about 58.3 km/h. This was a qualitative inspection. Different wording alone does not imply an error.

## Repeat on another Spark

1. Follow the [build guide](install.md). Build upstream in a second checkout with identical CMake flags. Verify the model SHA-256 once and share the same pack between the two servers.
2. Start one server using the [README command](../../README.md#3-start-the-local-api-in-terminal-a). Check that 16 slots were granted and wait for `/health` to return `loaded: true`.
3. Run the following command **from this fork** for each server. Stop the server after the client finishes. Use a clean server cache on restart.

```sh
python3 tools/gb10_load.py --port 8080 --slots 16
```

4. Follow the run order above. Keep individual rates and token counts. Run the quality client separately on a fresh instance of each server.

```sh
python3 tools/gb10_quality.py --port 8080
```

Share only sanitized aggregate results. Keep raw logs and private prompts off public issues.
