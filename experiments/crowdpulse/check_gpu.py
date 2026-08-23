"""Diagnose CUDA visibility before starting CrowdPulse training."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

import torch


def command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        output = (result.stdout + result.stderr).strip()
        return output or f"Exited with code {result.returncode} and no output"
    except Exception as error:
        return f"Unable to run: {error}"


print("CrowdPulse GPU diagnostic")
print("Python:", sys.executable)
print("Python version:", platform.python_version())
print("PyTorch:", torch.__version__)
print("PyTorch CUDA build:", torch.version.cuda)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>"))
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

if shutil.which("nvidia-smi"):
    print("\nnvidia-smi output:")
    print(command_output(["nvidia-smi"]))
else:
    print("\nnvidia-smi was not found on PATH.")

if torch.cuda.is_available():
    print("\nGPU:", torch.cuda.get_device_name(0))
    print("CUDA diagnostic passed.")
    raise SystemExit(0)

print(
    """
CUDA diagnostic failed.

Likely causes:
1. The NVIDIA display driver is missing, disabled, or needs a restart.
2. Windows Device Manager has disabled the discrete NVIDIA adapter.
3. The terminal is running in a restricted/sandboxed session.
4. NVIDIA Control Panel or laptop hybrid-graphics settings are forcing the
   Python process onto an incompatible mode.

Run `nvidia-smi` in a normal Administrator PowerShell window. It must list the
GPU before PyTorch training can start. If it succeeds there, run this launcher
from that same terminal. If it still fails, reinstall/update the NVIDIA driver
and restart Windows. The local CUDA Toolkit version does not need to exactly
match PyTorch's bundled CUDA runtime, but the NVIDIA driver must support it.
"""
)
raise SystemExit(2)

