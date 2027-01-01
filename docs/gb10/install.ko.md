# DGX Spark에 basalt-gb10 설치하기

[← basalt-gb10](../../README.md) · [English](install.md) · [API](../api.md) · [Docker](docker.md) · [설치 스크립트](installer.md) · [사전 빌드 바이너리](binary.md)

Spark에서 터미널 A를 열어 1~5단계를 진행하고, 6단계에서 같은 장비에 터미널 B를 여세요. Ubuntu 24.04 Arm64와 Bash 기준입니다. 쓰기 권한이 있는 디렉터리에서 시작하세요. 모델 파일 21.15GB 외에도 빌드 파일, Python 환경과 다운로드 캐시를 저장할 공간이 필요합니다.

## 1. GPU와 CUDA 컴파일러 확인

```sh
uname -m
nvidia-smi
command -v nvcc
nvcc --version
df -h .
```

`aarch64`와 GB10 GPU가 표시되는지 확인하세요. `nvidia-smi`의 CUDA 버전은 드라이버의 지원 범위입니다. 실제 툴킷은 NVIDIA의 `nvcc --version`에서 `release 13.x`로 확인하세요. 네이티브 빌드에 사용한 버전은 CUDA 13.5입니다.

기본 CUDA 경로에 컴파일러가 있다면 `export PATH="/usr/local/cuda/bin:$PATH"`를 실행하고 다시 확인하세요. 없다면 Arm64 환경에 맞는 [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)과 cuBLAS를 설치하세요. 드라이버가 GPU를 인식한 뒤 다음 단계로 넘어가세요.

## 2. 빌드 도구와 API 테스트 도구 설치

```sh
sudo apt update
sudo apt install -y build-essential cmake ninja-build git curl jq ca-certificates pipx
g++ --version
cmake --version
ninja --version
```

GCC 13 이상과 CMake 3.24 이상인지 확인하세요. `uv`와 `uvx`가 이미 있다면 아래 블록은 생략하세요. 없다면 현재 사용자 계정에 [uv](https://docs.astral.sh/uv/getting-started/installation/)를 설치하세요.

```sh
pipx install uv
pipx ensurepath
export PATH="$HOME/.local/bin:$PATH"
uv --version
uvx --version
```

## 3. gb10 브랜치 빌드

처음 한 번만 저장소를 복제합니다. `qwen35` 빌드 옵션에는 Qwen3.8-27B가 포함됩니다. `121`은 GB10에 맞는 GPU 아키텍처입니다. 마지막 명령이 잠금 파일에 기록된 버전으로 서버용 `.venv`를 만듭니다.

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

이후 명령은 저장소 루트에서 실행하세요. `gb10`과 `Build OK`가 표시되는지 확인하고 CUDA와 cuBLAS 진단 결과를 살펴보세요.

```sh
git branch --show-current
test -x bin/basalt && test -x .venv/bin/python && echo "Build OK"
bin/basalt doctor
```

## 4. 모델 팩 다운로드와 SHA-256 검증

[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)로 [Qwen3.8-27B QUASAR NVFP4](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/tree/531b0d26ccfb8d144b46d81a4f6ed295e75098b9)의 지정된 버전을 받습니다. 사용 전 모델 라이선스를 확인하세요. DFlash 2가 포함되어 별도 드래프트 서버를 띄울 필요가 없습니다.

```sh
uvx hf download jesdga/Qwen3.8-27B-Basalt \
  Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --revision 531b0d26ccfb8d144b46d81a4f6ed295e75098b9 --local-dir models
echo '5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba  models/Qwen3.8-27B-QUASAR-NVFP4.basalt' | sha256sum -c -
```

파일명 뒤에 `OK`가 표시되어야 합니다. 다운로드가 끊기면 위 블록을 다시 실행하세요. 검증에 실패하면 버전, 파일명, 디스크 여유 공간을 확인한 뒤 다시 받으세요.

## 5. 터미널 A — 서버 시작

```sh
bin/basalt serve models/Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 --kv int8 --max-context 8192 --max-running 16
```

이 프로세스를 실행해 둡니다. API는 Spark 내부에서만 접근할 수 있습니다. SSH 접속 중이라면 같은 장비에 SSH 세션을 하나 더 여세요. 모델 로딩이 끝나면 다음 단계로 넘어가세요.

| 옵션 | 의미 |
|---|---|
| `--kv int8` | KV 캐시를 INT8로 저장합니다. |
| `--max-context 8192` | 입력과 출력을 합쳐 최대 8,192토큰으로 설정합니다. |
| `--max-running 16` | 동시 처리 슬롯을 최대 16개 요청합니다. 실제 할당 수는 시작 로그에서 확인하세요. |

## 6. 터미널 B — 첫 응답 확인

서버 상태를 확인하고 모델 ID를 자동으로 읽어 스트리밍 없이 질문을 보냅니다.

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

답변에 **42**가 포함되는지 확인하세요. 이 단계는 요청과 응답이 정상적으로 오가는지 확인하는 간단한 테스트입니다. 터미널 A에서 **Ctrl+C**로 종료합니다. 다시 실행할 때는 저장소 루트에서 5~6단계만 반복하세요.

## 문제 해결

| 증상 | 해결 방법 |
|---|---|
| CUDA 컴파일러 불일치 또는 SVE 오류 | 1단계의 PATH를 수정하세요. 3단계에서 `export CUDACXX`부터 다시 실행하되 `cmake -S .`를 `cmake --fresh -S .`로 바꿔 캐시를 초기화하세요. |
| 빌드 중 강제 종료 | 메모리를 많이 쓰는 프로그램을 종료하고 빌드 병렬도를 `-j 4`로 낮춰 다시 실행하세요. |
| Python 모듈 오류 | 저장소 루트에서 `uv sync --locked --python 3.12`를 다시 실행하세요. |
| 서버 시작 시 메모리 부족 | 먼저 `--max-running 1`로 시작하고 점차 늘리세요. [메모리 옵션](../../README.md#controls)도 확인하세요. |
| 접속 거부 또는 포트 충돌 | 터미널 A의 로그에서 준비 상태를 확인하세요. 8080이 사용 중이면 5단계와 6단계 모두 8081로 바꾸세요. |

## 기존 설치 업데이트

서버를 종료하세요. 3단계의 빌드 디렉터리가 남아 있고 로컬 변경이 없는 `gb10` 브랜치에서 아래 명령을 실행한 뒤 5~6단계를 반복하세요.

```sh
git pull --ff-only origin gb10
cmake --build build --target basalt -j 8
uv sync --locked --python 3.12
```

[설치 문제 제보](https://github.com/james-joobs/basalt-gb10/issues/new?template=installation.md) · [Arm64](../arm64.md) · [벤치마크 방법](../../README.md#compare-on-your-own-gb10)
