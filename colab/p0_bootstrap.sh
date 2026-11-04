#!/usr/bin/env bash
# Cai NaVILA tren Colab A100 (Python 3.10 venv, torch 2.3.0 cu121).
# Chay trong /content/NaVILA:
#   bash /content/p0_bootstrap.sh
set -euo pipefail

REPO="${REPO:-/content/NaVILA}"
VENV="${VENV:-/content/venv}"
PY="$VENV/bin/python"

cd "$REPO"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq libaio-dev git >/dev/null

python -m pip install -q uv
uv venv --python 3.10 "$VENV"
uv pip install --python "$PY" pip setuptools wheel ninja

uv pip install --python "$PY" \
    torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cu121

uv pip install --python "$PY" -e .
DS_BUILD_OPS=0 DS_BUILD_AIO=0 uv pip install --python "$PY" --no-build-isolation "deepspeed==0.14.5"
uv pip install --python "" "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8+cu122torch2.3cxx11abiFALSE-cp310-cp310-linux_x86_64.whl" fastapi uvicorn pydantic requests

SITE=$("$PY" -c "import site; print(site.getsitepackages()[0])")
cp -rv llava/train/transformers_replace/* "$SITE/transformers/"

"$PY" - <<'PY'
import deepspeed
import peft
import torch
import transformers

print("torch       ", torch.__version__, "cuda", torch.cuda.is_available())
print("gpu         ", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory // 2**30, "GiB")
print("transformers", transformers.__version__)
print("peft        ", peft.__version__)
print("deepspeed   ", deepspeed.__version__)
PY
