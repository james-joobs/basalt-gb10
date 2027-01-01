# Run basalt-gb10 with Docker Compose

[README](../../README.md) · [Native install](install.md) · [한국어 네이티브 설치](install.ko.md) · [API](../api.md)

This local source build targets a Linux Arm64 GB10 with CUDA 13.5 containers. Compose builds the Qwen3.8-27B engine, downloads and verifies the pack, then starts an OpenAI-compatible API. Open WebUI is optional. No model files are baked into the image.

## 1. Check the host

Use Docker Engine with the Compose plugin and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The host must have a compatible driver and [GPU access in Docker](https://docs.docker.com/compose/how-tos/gpu-support/). Install Git and curl on the host.

```sh
uname -m
docker compose version
docker run --rm --gpus all nvidia/cuda:13.5.0-runtime-ubuntu24.04 nvidia-smi
```

Look for `aarch64` and a visible GB10. Allow room on Docker's storage device for the 21.15 GB [model pack](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/531b0d26ccfb8d144b46d81a4f6ed295e75098b9), CUDA build layers, runtime, optional WebUI and caches. Review the model license before proceeding. The initial build and download require internet access.

## 2. Build and start

Use a clean public checkout. Keep private files outside the build directories. The build context includes source directories such as `src`, `serve`, `tools` and `data`. Stop any native server already using port 8080.

```sh
git clone --branch gb10 https://github.com/james-joobs/basalt-gb10.git
cd basalt-gb10
docker compose config -q
docker compose up -d --build
```

The command waits for the model job. In another terminal in this checkout, inspect progress.

```sh
docker compose logs -f model basalt
```

The `model` service builds the shared image and checks the SHA-256 in [compose.yaml](../../compose.yaml) before promoting a partial download. An exit code of **0** is expected. The `basalt` service mounts that volume read-only and requests one GPU, INT8 KV, 8,192 tokens and up to 16 active slots. Check the granted count in the logs. Ctrl+C stops log viewing.

## 3. Verify the local API

```sh
docker compose ps -a
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

Wait for **healthy**. During loading the API can return HTTP 503. Try the [first chat request](../../README.md#4-send-a-request-from-terminal-b) on the same machine. The API has no authentication in this setup. Keep the loopback binding and use a trusted host.

## 4. Optional Open WebUI

For a first launch with the browser UI, replace the initial `up` command with the following. You can also run it from an existing checkout.

```sh
docker compose --profile webui up -d --build
```

1. Open [http://127.0.0.1:3000](http://127.0.0.1:3000) on the Spark after the UI starts. Set up the first administrator account.
2. Select the model returned by `/v1/models` and send a short prompt.
3. If the model is missing, check the OpenAI-compatible connection under **Admin Panel → Settings → Connections**. Use `http://basalt:8080/v1` inside Compose and `local-placeholder` as a dummy key. The service name resolves on the Compose network. A saved connection may override initial settings.

The [Open WebUI](https://docs.openwebui.com/getting-started/quick-start/) container is a separate project with its own license. It can download extra assets. Its volume can contain accounts and chat history. Treat that volume and the server state as private.

## Stop, restart or update

```sh
docker compose --profile webui down
```

This keeps the named volumes `models`, `state` and `webui`. Avoid `down -v` unless you intend to erase persisted data. Repeat the desired launch command to restart. For an update, run `git pull --ff-only origin gb10` on a clean gb10 branch first. The model job rechecks an existing pack before reusing it.

## Troubleshooting

| Symptom | Action |
|---|---|
| Docker cannot select a GPU | Repeat the host GPU test. Check the toolkit runtime configuration before rebuilding. |
| Build exceeds memory | Run `docker compose build --build-arg BUILD_JOBS=4 model`, then `docker compose up -d --no-build`. |
| Download interrupted | Check free space and connectivity. Repeat the launch command. An incomplete transfer starts again. |
| Cached pack checksum mismatch | Stop the stack. Inspect the model volume and keep a backup if needed. To remove only the failed file, run `docker compose run --rm --no-deps --entrypoint rm model /models/Qwen3.8-27B-QUASAR-NVFP4.basalt`, then relaunch. |
| Port already occupied | Stop the conflicting service or change the host port on the left side of the mapping, keeping `127.0.0.1`. |
