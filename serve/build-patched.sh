#!/usr/bin/env bash
set -euxo pipefail
cd "${SRC_DIR:?set SRC_DIR to your r9700-serving checkout}"
echo "=== STAGE 1: base nightly image ==="
podman build -t localhost/vllm-rocm-wheel-nightly -f docker/Dockerfile.wheel \
  --build-arg GFX_TARGET=gfx120X-all \
  --build-arg GFX_ARCH=gfx1201 \
  --build-arg PYTHON=python3.12 \
  --build-arg VLLM_WHEEL_URL=https://wheels.vllm.ai/rocm/nightly/rocm722 \
  --build-arg VLLM_VERSION=0.21.1rc1.dev390+g3207e7680.rocm722 \
  --build-arg ROCM_SDK_CORE_VERSION=7.13.0 \
  --build-arg ROCM_SDK_LIBRARIES_VERSION=7.13.0 \
  --build-arg FLASH_ATTN_VERSION=2.8.3 \
  .
echo "=== STAGE 2: apply gfx12x patch ==="
podman build -t localhost/vllm-rocm-wheel-gfx12x-patched -f docker/Dockerfile.wheel-gfx12x-patched \
  --build-arg BASE_IMAGE=localhost/vllm-rocm-wheel-nightly \
  .
echo "=== DONE ==="
podman images | grep -E "vllm-rocm-wheel"
