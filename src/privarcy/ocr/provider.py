"""Lazy, failure-tolerant access to the TrOCR engine.

The OCR engine needs ``transformers`` (and a one-time model download). Neither
is guaranteed, and model loading is slow, so the pipeline asks the provider
instead of importing TrOCR directly. If OCR cannot be loaded the pipeline keeps
working (YOLO only) and the UI reports the exact reason.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

logger = logging.getLogger(__name__)


class OCRProvider:
    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None, engine=None) -> None:
        # model_name is retained for compatibility with saved settings; the
        # inference pair is always the two supported pretrained TrOCR models.
        self.model_name = "microsoft/trocr-base-printed + microsoft/trocr-base-handwritten"
        self.device = device
        self._engine = engine          # injectable (tests / alternative engines)
        self._localizer = None
        self._error: Optional[str] = None
        self._lock = threading.Lock()
        self._attempted = engine is not None

    def get(self):
        """Return an engine with ``read_region`` or None. Never raises."""
        if self._engine is not None or self._attempted:
            return self._engine
        with self._lock:
            if self._attempted:
                return self._engine
            self._attempted = True
            try:
                from .engine import TrOCRPairEngine

                self._engine = TrOCRPairEngine(device=self.device)
                logger.info("OCR engines loaded: %s", self.model_name)
            except Exception as exc:
                self._error = str(exc)
                logger.warning("OCR unavailable: %s", exc)
        return self._engine

    @property
    def error(self) -> Optional[str]:
        return self._error

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    @property
    def localizer(self):
        """Return the shared lazy text detector without initializing PaddleOCR."""
        if self._localizer is None:
            with self._lock:
                if self._localizer is None:
                    from .localizer import TextLocalizer

                    self._localizer = TextLocalizer()
        return self._localizer

    def status(self) -> dict:
        """Cheap status that does NOT trigger a model load."""
        if self._engine is not None:
            engine_status = self._engine.status() if hasattr(self._engine, "status") else {}
            return {
                "available": True, "loaded": True, "model": self.model_name, "reason": "",
                "recognizers": engine_status.get("models", {}),
            }
        if self._error:
            return {
                "available": False, "loaded": False, "model": self.model_name, "reason": self._error,
                "recognizers": {},
            }
        try:
            import importlib.util

            has_tf = importlib.util.find_spec("transformers") is not None
        except Exception:
            has_tf = False
        try:
            has_torch = importlib.util.find_spec("torch") is not None
        except Exception:
            has_torch = False
        if not has_tf or not has_torch:
            return {
                "available": False, "loaded": False, "model": self.model_name,
                "reason": "OCR requires both 'transformers' and 'torch' (install the optional OCR dependencies).",
                "recognizers": {
                    "printed": {"model": "microsoft/trocr-base-printed", "loaded": False, "error": ""},
                    "handwritten": {"model": "microsoft/trocr-base-handwritten", "loaded": False, "error": ""},
                },
            }
        return {
            "available": True, "loaded": False, "model": self.model_name,
            "reason": "Both models will download automatically on first use.",
            "recognizers": {
                "printed": {"model": "microsoft/trocr-base-printed", "loaded": False, "error": ""},
                "handwritten": {"model": "microsoft/trocr-base-handwritten", "loaded": False, "error": ""},
            },
        }
