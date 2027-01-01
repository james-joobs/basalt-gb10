# Native GB10 installer

Use a fresh Linux Arm64 checkout on a GB10 machine. Complete the [system prerequisites](install.md) or [한국어 설치 준비](install.ko.md) in steps 1 and 2 first. Stop any previous server in the checkout. Review the [model license and pinned files](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/531b0d26ccfb8d144b46d81a4f6ed295e75098b9) and allow 21.15 GB for the pack plus space for the build and dependencies.

```sh
git clone --branch gb10 https://github.com/james-joobs/basalt-gb10.git
cd basalt-gb10
./tools/gb10_install.sh
```

The installer builds the native engine, syncs Python 3.12 into `.venv` with the lockfile and runs `bin/basalt doctor`. It downloads the Qwen3.8-27B DFlash 2 pack into `models/` and checks its SHA-256. It uses your user account and leaves system packages and services alone.

- Use `./tools/gb10_install.sh --jobs 4` to reduce build parallelism from eight jobs to four.
- Use `./tools/gb10_install.sh --skip-download` to skip both the model download and its checksum. The build and Python steps may still use the network.
- Re-running the default command reuses the build directory and verifies any existing pack with the same filename. If the checksum fails, move that file aside and rerun. Keep diagnostic logs private.

After setup succeeds, run the printed command in the repository root. The API stays on loopback.

```sh
bin/basalt serve models/Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 --kv int8 --max-context 8192 --max-running 16
```

[Send a first request](../../README.md#4-send-a-request-from-terminal-b) · [Troubleshooting](install.md#troubleshooting)
