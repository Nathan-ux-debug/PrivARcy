"""Shared pytest bootstrap.

Pre-imports ``torch`` before ``PyQt5`` on Windows so CUDA PyTorch's ``c10.dll``
initialises before Qt5 DLLs regardless of test collection order, and disables
UI transition animations / splash hold during automated test runs.
"""

import os

os.environ.setdefault("PRIVARCY_ANIM", "0")
os.environ.setdefault("PRIVARCY_SKIP_SPLASH", "1")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

try:
    import torch  # noqa: F401
except Exception:
    pass
