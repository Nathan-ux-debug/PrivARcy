"""Text localisation: find text-line boxes in a frame or crop.

TrOCR recognises the text of a pre-cropped line; it does not produce text
boxes. PaddleOCR supplies the primary detector when installed. A dependency-
free OpenCV line detector is used when PaddleOCR cannot initialize; it is less
reliable for handwriting and low-contrast text.

Optionally a DB text-detection ONNX model can be supplied
(``model_path=...``, via ``cv2.dnn_TextDetectionModel_DB``); if it cannot be
loaded the classical method is used. Limitations (stated plainly): very small
or heavily blurred text, curved text and low-contrast handwriting are missed.

Coordinates
-----------
``locate(image, offset=(ox, oy))`` returns boxes in the ORIGINAL frame's
coordinates: each box found inside the crop is shifted by the crop's offset.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from importlib import import_module
from platform import python_version_tuple
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Box = Tuple[int, int, int, int]


@dataclass
class TextRegion:
    bbox: Box            # x1, y1, x2, y2 in ORIGINAL frame coordinates
    score: float         # 0..1 geometric/ink-density plausibility (NOT an OCR confidence)
    recognized_text: Optional[str] = None
    recognition_confidence: Optional[float] = None


class TextLocalizer:
    def __init__(
        self,
        min_height: int = 8,
        max_height_ratio: float = 0.35,
        min_aspect: float = 1.6,
        min_density: float = 0.18,
        working_width: int = 960,
        model_path: Optional[str] = None,
        use_paddle: bool = True,
    ) -> None:
        self.min_height = min_height
        self.max_height_ratio = max_height_ratio
        self.min_aspect = min_aspect
        self.min_density = min_density
        self.working_width = working_width
        self._dnn = None
        self._use_paddle = use_paddle
        self._paddle = None
        self._paddle_attempted = False
        self._paddle_error: Optional[str] = None
        self._paddle_failures = 0
        if model_path:
            try:
                self._dnn = cv2.dnn_TextDetectionModel_DB(str(model_path))
                self._dnn.setBinaryThreshold(0.3).setPolygonThreshold(0.5).setMaxCandidates(200)
                self._dnn.setInputParams(1.0 / 255, (736, 736), (122.68, 116.67, 104.01), True)
            except Exception as exc:  # pragma: no cover - optional
                logger.warning("DB text detector could not be loaded (%s); using classical method.", exc)
                self._dnn = None

    # ------------------------------------------------------------------
    def locate(self, image: np.ndarray, offset: Tuple[int, int] = (0, 0)) -> List[TextRegion]:
        if image is None or image.size == 0:
            return []
        if self._use_paddle:
            regions = self._locate_paddle(image, offset)
            if regions is not None:
                return regions
        if self._dnn is not None:
            regions = self._locate_dnn(image, offset)
            if regions is not None:
                return regions
        return self._locate_classical(image, offset)

    @property
    def detector_status(self) -> dict:
        if self._paddle is not None:
            return {
                "backend": "PaddleOCR", "state": "active", "available": True,
                "paddle_available": True, "reason": "",
            }
        if self._paddle_error:
            return {
                "backend": "OpenCV fallback", "state": "fallback", "available": True,
                "paddle_available": False, "reason": self._paddle_error,
            }
        if not self._use_paddle:
            return {
                "backend": "OpenCV fallback", "state": "fallback", "available": True,
                "paddle_available": False, "reason": "PaddleOCR text detection is disabled.",
            }
        if self._paddle_attempted:
            return {
                "backend": "OpenCV fallback", "state": "fallback", "available": True,
                "paddle_available": False, "reason": "PaddleOCR initialization did not complete.",
            }

        missing = []
        for module in ("paddle", "paddleocr", "torch"):
            try:
                if importlib.util.find_spec(module) is None:
                    missing.append(module)
            except (ImportError, ValueError):
                missing.append(module)
        if missing:
            reason = "Missing runtime package(s): " + ", ".join(missing)
            return {
                "backend": "OpenCV fallback", "state": "fallback", "available": True,
                "paddle_available": False, "reason": reason,
            }
        return {
            "backend": "PaddleOCR", "state": "not_initialized", "available": None,
            "paddle_available": True, "reason": "Initializes on first image.",
        }

    def _load_paddle(self) -> None:
        if self._paddle_attempted:
            return
        self._paddle_attempted = True
        py_ver = tuple(map(int, python_version_tuple()[:2]))
        if py_ver >= (3, 13):
            self._paddle_error = f"PaddleOCR 2.x is not supported on Python {py_ver[0]}.{py_ver[1]}; using the OpenCV fallback."
            return
        missing = [module for module in ("paddle", "paddleocr") if importlib.util.find_spec(module) is None]
        if missing:
            self._paddle_error = "Missing runtime package(s): " + ", ".join(missing)
            return
        try:
            import_module("torch")
            paddle = import_module("paddle")
            PaddleOCR = import_module("paddleocr").PaddleOCR

            use_gpu = bool(paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0)
            options = {"lang": "en", "use_angle_cls": False, "show_log": False, "use_gpu": use_gpu}
            try:
                self._paddle = PaddleOCR(**options)
            except Exception:
                if not use_gpu:
                    raise
                options["use_gpu"] = False
                self._paddle = PaddleOCR(**options)
                logger.warning("PaddleOCR GPU initialization failed; using its CPU backend.")
        except Exception as exc:
            self._paddle_error = str(exc)
            logger.warning("PaddleOCR unavailable (%s); using OpenCV text localization.", exc)

    def _locate_paddle(self, image: np.ndarray, offset: Tuple[int, int]) -> Optional[List[TextRegion]]:
        self._load_paddle()
        if self._paddle is None:
            return None
        try:
            pages = self._paddle.ocr(image, det=True, rec=True, cls=False)
            self._paddle_failures = 0
        except Exception as exc:
            self._paddle_failures += 1
            logger.warning(
                "PaddleOCR text detection failed (%d/3: %s); using OpenCV for this frame.",
                self._paddle_failures, exc,
            )
            if self._paddle_failures >= 3:
                self._paddle_error = str(exc)
                self._paddle = None
            return None

        height, width = image.shape[:2]
        regions: List[TextRegion] = []
        for polygon, recognized_text, recognition_confidence in self._paddle_lines(pages):
            x1, y1 = np.min(polygon, axis=0)
            x2, y2 = np.max(polygon, axis=0)
            box = (
                max(0, int(np.floor(x1))) + offset[0],
                max(0, int(np.floor(y1))) + offset[1],
                min(width, int(np.ceil(x2))) + offset[0],
                min(height, int(np.ceil(y2))) + offset[1],
            )
            if box[2] > box[0] and box[3] > box[1]:
                regions.append(TextRegion(box, 1.0, recognized_text, recognition_confidence))
        regions.sort(key=lambda region: (region.bbox[1], region.bbox[0]))
        return regions

    @staticmethod
    def _paddle_lines(pages) -> List[Tuple[np.ndarray, Optional[str], Optional[float]]]:
        if pages is None:
            return []
        page = pages
        if isinstance(pages, (list, tuple)) and len(pages) == 1:
            page = pages[0]
        if isinstance(page, np.ndarray) and page.ndim == 3:
            candidates = list(page)
        elif isinstance(page, (list, tuple)):
            candidates = list(page)
        else:
            candidates = [page]

        lines = []
        for candidate in candidates:
            points_candidate = candidate
            text = None
            confidence = None
            if (
                isinstance(candidate, (list, tuple))
                and len(candidate) >= 2
                and isinstance(candidate[1], (list, tuple))
                and len(candidate[1]) >= 2
                and isinstance(candidate[1][0], str)
            ):
                points_candidate = candidate[0]
                text = candidate[1][0]
                confidence = float(candidate[1][1])

            points = np.asarray(points_candidate)
            if points.ndim == 3 and points.shape[0] == 1:
                points = points[0]
            if points.ndim == 2 and points.shape[-1] == 2 and points.shape[0] >= 4:
                lines.append((points.astype(float), text, confidence))
        return lines

    @staticmethod
    def _paddle_polygons(pages) -> List[np.ndarray]:
        return [points for points, _, _ in TextLocalizer._paddle_lines(pages)]

    # ------------------------------------------------------------------
    def _locate_dnn(self, image, offset):  # pragma: no cover - optional path
        try:
            polygons, confidences = self._dnn.detect(image)
        except Exception as exc:
            logger.warning("DB text detection failed (%s); falling back.", exc)
            return None
        out = []
        for poly, conf in zip(polygons, confidences):
            pts = np.asarray(poly).reshape(-1, 2)
            x1, y1 = pts.min(axis=0)
            x2, y2 = pts.max(axis=0)
            out.append(TextRegion((int(x1) + offset[0], int(y1) + offset[1], int(x2) + offset[0], int(y2) + offset[1]), float(conf)))
        return out

    def _locate_classical(self, image, offset) -> List[TextRegion]:
        height, width = image.shape[:2]
        scale = 1.0
        work = image
        if width > self.working_width:
            scale = self.working_width / float(width)
            work = cv2.resize(image, (self.working_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
        elif width < 320:  # tiny crops: upscale so characters span enough pixels
            scale = 320.0 / width
            work = cv2.resize(image, (320, max(1, int(height * scale))), interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
        wh, ww = gray.shape[:2]
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        _, ink = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

        # Connect characters/words on a line: kernel width scales with image width.
        kernel_w = max(9, int(ww * 0.018))
        connected = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1)))
        connected = cv2.morphologyEx(connected, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2)))

        # Use RETR_LIST (not RETR_EXTERNAL) so text inside bordered cards, forms,
        # documents, and screen bezels is not hidden by the surrounding outline.
        contours, _ = cv2.findContours(connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes: List[Tuple[int, int, int, int, float]] = []
        min_h = max(4, int(self.min_height * scale))
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if h < min_h or h > wh * self.max_height_ratio:
                continue
            if w < h * self.min_aspect:
                continue
            roi = ink[y:y + h, x:x + w]
            density = float(np.count_nonzero(roi)) / float(w * h)
            if density < self.min_density:
                continue
            boxes.append((x, y, x + w, y + h, min(1.0, density * 2.0)))

        # Drop inner duplicate contours fully contained within a matching line box
        # (from RETR_LIST returning both outer/inner edges of thick strokes).
        deduped: List[Tuple[int, int, int, int, float]] = []
        for box in sorted(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
            x1, y1, x2, y2, _ = box
            if any(kx1 <= x1 + 2 and ky1 <= y1 + 2 and kx2 >= x2 - 2 and ky2 >= y2 - 2 for kx1, ky1, kx2, ky2, _ in deduped):
                continue
            deduped.append(box)

        merged = self._merge_lines(deduped)
        regions: List[TextRegion] = []
        pad_x, pad_y = 4, 4
        for x1, y1, x2, y2, score in merged:
            fx1 = int(max(0, (x1 - pad_x) / scale))
            fy1 = int(max(0, (y1 - pad_y) / scale))
            fx2 = int(min(width, (x2 + pad_x) / scale))
            fy2 = int(min(height, (y2 + pad_y) / scale))
            if fy2 - fy1 < self.min_height:
                continue
            regions.append(TextRegion((fx1 + offset[0], fy1 + offset[1], fx2 + offset[0], fy2 + offset[1]), score))
        regions.sort(key=lambda r: (r.bbox[1], r.bbox[0]))
        return regions

    @staticmethod
    def _merge_lines(boxes):
        """Merge boxes that overlap vertically and are horizontally close,
        repeating until stable (word boxes are not visited in x order)."""
        merged = list(boxes)
        changed = True
        while changed:
            changed = False
            out: list = []
            for box in sorted(merged, key=lambda b: (b[1], b[0])):
                x1, y1, x2, y2, s = box
                for i, m in enumerate(out):
                    mx1, my1, mx2, my2, ms = m
                    v_overlap = min(y2, my2) - max(y1, my1)
                    min_h = min(y2 - y1, my2 - my1)
                    gap = max(x1 - mx2, mx1 - x2)
                    if v_overlap > 0.5 * min_h and gap < 1.5 * max(y2 - y1, my2 - my1):
                        out[i] = (min(x1, mx1), min(y1, my1), max(x2, mx2), max(y2, my2), max(s, ms))
                        changed = True
                        break
                else:
                    out.append(box)
            merged = out
        return merged
