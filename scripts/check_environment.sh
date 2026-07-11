#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/paths.local.yaml}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -f "$CONFIG" ]]; then
  echo "Missing path configuration: $CONFIG" >&2
  echo "Copy configs/paths.example.yaml to configs/paths.local.yaml and edit it." >&2
  exit 2
fi

"$PYTHON_BIN" - "$CONFIG" <<'PY'
import importlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

config_path = Path(sys.argv[1])
paths = yaml.safe_load(config_path.read_text(encoding="utf-8"))
print("=== Runtime ===")
print("python:", sys.version.replace("\n", " "))
print("platform:", platform.platform())
print("ffmpeg:", shutil.which("ffmpeg") or "MISSING")
try:
    import imageio_ffmpeg
    print("imageio-ffmpeg:", imageio_ffmpeg.get_ffmpeg_exe())
except Exception as exc:
    print("imageio-ffmpeg: MISSING", exc)
try:
    print("nvidia-smi:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip())
except Exception as exc:
    print("nvidia-smi: unavailable", exc)

print("\n=== Configured paths ===")
for name, raw in paths.items():
    path = Path(raw).expanduser()
    print(f"{name}: {'OK' if path.exists() else 'MISSING'} - {path}")

print("\n=== Python packages ===")
for name in ["yaml", "torch", "torchvision", "diffusers", "transformers", "accelerate", "PIL", "cv2", "tensorflow", "tensorflow_hub"]:
    try:
        module = importlib.import_module(name)
        print(f"{name}: {getattr(module, '__version__', 'OK')}")
    except Exception as exc:
        print(f"{name}: MISSING ({exc})")

try:
    import torch
    print("\n=== CUDA ===")
    print("available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device:", torch.cuda.get_device_name(0))
        print("capability:", torch.cuda.get_device_capability(0))
except Exception:
    pass
PY

"$PYTHON_BIN" - "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path
from urllib import request

try:
    request.urlopen("http://127.0.0.1:8188/system_stats", timeout=5).read()
    print("\nComfyUI API: OK (http://127.0.0.1:8188)")
except Exception as exc:
    print(f"\nComfyUI API: not reachable ({exc})")
PY
