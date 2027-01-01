# Prebuilt engine for NVIDIA GB10

[Releases](https://github.com/james-joobs/basalt-gb10/releases/tag/v0.1.0) · [Build from source](install.md) · [Docker](docker.md)

The fork's v0.1.0 archive targets **Linux Arm64 on GB10** and the Qwen3.8-27B pack. The underlying Basalt engine uses upstream version 0.11.0. Use Ubuntu 24.04, a compatible NVIDIA driver, CUDA 13 cuBLAS, [uv](https://docs.astral.sh/uv/getting-started/installation/), curl and jq. The engine was built inside the CUDA 13.5 Linux Arm64 image from this project’s Dockerfile. No native compiler is needed for this route. The package includes the text server and its locked Python dependency list. Install model weights separately.

## 1. Download and verify

Start in an empty writable directory on the Spark. Check that `uname -m` prints `aarch64` and `nvidia-smi` lists GB10.

```sh
url=https://github.com/james-joobs/basalt-gb10/releases/download/v0.1.0
archive=basalt-gb10-v0.1.0-linux-arm64.tar.gz
curl -fLO "$url/$archive" &&
curl -fLO "$url/SHA256SUMS" &&
sha256sum -c SHA256SUMS &&
tar -xzf "$archive"
```

Stop if the checksum fails. The digest checks the download against the release files. It is not a separate signature.

## 2. Prepare the server

```sh
cd basalt-gb10-v0.1.0-linux-arm64
uv sync --locked --python 3.12
bin/basalt doctor --host 127.0.0.1 --port 8080
```

## 3. Add the pack and start

Stay in the extracted directory. Follow [steps 2–4 of the quick start](../../README.md#2-download-and-verify-the-model) to verify the model, start the API and send a test message. The first model download is 21.15 GB. Check the [model terms](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) before use.

한국어 안내는 [설치 가이드 4~6단계](install.ko.md#4-모델-팩-다운로드와-sha-256-검증)를 참고하세요. 압축을 푼 디렉터리에서 모델을 받고 서버를 실행하면 됩니다.
