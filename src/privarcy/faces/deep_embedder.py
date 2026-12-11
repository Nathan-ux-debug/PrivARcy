"""Deep face embedding (ArcFace via InsightFace).

Same interface as FaceEmbedder: embed(crop) -> 1-D L2-normalised vector.
The same person gives a similar vector across angle, lighting and distance,
which is what lets a person who leaves and returns be linked again.
"""

import importlib.util
import logging
import threading

import cv2
import numpy as np

from .embedder import FaceEmbedder
from .exceptions import FacePrivacyError

logger = logging.getLogger(__name__)

_MIN_SIDE = 112        # upscale small crops so the model can re-find the face


def _onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort
        available = list(ort.get_available_providers())
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return ["CPUExecutionProvider"]


class DeepFaceEmbedder:
    name = "ArcFace (InsightFace buffalo_s)"
    merge_threshold = 0.55
    selected_threshold = 0.40

    def __init__(self, model_name: str = "buffalo_s"):
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise FacePrivacyError("insightface is not installed (pip install insightface onnxruntime).") from exc
        providers = _onnx_providers()
        ctx_id = 0 if "CUDAExecutionProvider" in providers else -1
        self._app = FaceAnalysis(
            name=model_name,
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        self._app.prepare(ctx_id=ctx_id, det_size=(192, 192))

    def embed(self, face_crop: np.ndarray) -> np.ndarray:
        if face_crop is None or not isinstance(face_crop, np.ndarray) or face_crop.size == 0:
            raise FacePrivacyError("embed() received an empty or invalid face crop.")
        img = face_crop if face_crop.ndim == 3 else cv2.cvtColor(face_crop, cv2.COLOR_GRAY2BGR)

        h, w = img.shape[:2]
        if min(h, w) < _MIN_SIDE:
            scale = _MIN_SIDE / min(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

        # The crop is tight, so add a margin for InsightFace's own detector/aligner.
        pad = max(img.shape[:2]) // 2
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

        faces = self._app.get(img)
        if not faces:
            raise FacePrivacyError("No face found in crop.")     # FaceBook treats this as unidentified -> blurred
        best = max(faces, key=lambda f: f.det_score)
        vector = np.asarray(best.normed_embedding, dtype=np.float64)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector


class AutoFaceEmbedder:
    """Lazily uses ArcFace (DeepFaceEmbedder) when installed, falling back to HOG safely.

    Does not import or download InsightFace weights at app startup; initializes on
    first embed() call and exposes the active backend's calibrated similarity thresholds.
    """

    def __init__(self, model_name: str = "buffalo_s", prefer_deep: bool = True) -> None:
        self._model_name = model_name
        self._prefer_deep = prefer_deep
        self._fallback = FaceEmbedder()
        self._deep: DeepFaceEmbedder | None = None
        self._attempted = False
        self._error: str = ""
        self._lock = threading.Lock()

    def _deep_packages_installed(self) -> bool:
        if not self._prefer_deep:
            return False
        for mod in ("insightface", "onnxruntime"):
            try:
                if importlib.util.find_spec(mod) is None:
                    return False
            except (ImportError, ValueError):
                return False
        return True

    def _resolve(self):
        if self._deep is not None:
            return self._deep
        if self._attempted or not self._deep_packages_installed():
            return self._fallback
        with self._lock:
            if not self._attempted:
                self._attempted = True
                try:
                    self._deep = DeepFaceEmbedder(model_name=self._model_name)
                    logger.info("Face recognition using %s", self._deep.name)
                except Exception as exc:
                    self._error = str(exc)
                    logger.warning("ArcFace unavailable (%s); using HOG fallback.", exc)
        return self._deep or self._fallback

    @property
    def name(self) -> str:
        if self._deep is not None:
            return self._deep.name
        if not self._attempted and self._deep_packages_installed():
            return f"ArcFace (InsightFace {self._model_name}, loads on first use)"
        return self._fallback.name

    @property
    def merge_threshold(self) -> float:
        return self._deep.merge_threshold if self._deep is not None else self._fallback.merge_threshold

    @property
    def selected_threshold(self) -> float:
        return self._deep.selected_threshold if self._deep is not None else self._fallback.selected_threshold

    @property
    def error(self) -> str:
        return self._error

    def embed(self, face_crop: np.ndarray) -> np.ndarray:
        return self._resolve().embed(face_crop)