"""PrivARcy PyQt5 desktop application package.

Pre-imports ``torch`` before any ``PyQt5`` submodule loads on Windows to avoid
``c10.dll`` WinError 1114 / access-violation conflicts with Qt5 DLLs, and
disables slow MSMF hardware transform probing before OpenCV initialises.
"""

import os

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

try:
    import torch  # noqa: F401
except Exception:
    pass
