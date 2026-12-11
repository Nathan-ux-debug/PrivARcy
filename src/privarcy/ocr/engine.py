"""Core OCR logic: TrOCREngine.

Wraps Hugging Face's TrOCR (TrOCRProcessor + VisionEncoderDecoderModel)
so the rest of the pipeline only deals with NumPy crops in, OCRResult
out — no transformers/torch types leak past this module.
"""

import logging
import threading
from typing import Callable, List, Optional, Tuple

import numpy as np

from .exceptions import OCRError
from .models import OCRResult

logger = logging.getLogger(__name__)

PRINTED_MODEL = "microsoft/trocr-base-printed"
HANDWRITTEN_MODEL = "microsoft/trocr-base-handwritten"
DEFAULT_MODEL = PRINTED_MODEL
_PRINTED_FAST_ACCEPT_CONFIDENCE = 0.96
_MIN_OCR_CROP_HEIGHT = 32
_CROP_PAD_PX = 4


def _preprocess_crop(crop: np.ndarray) -> np.ndarray:
    """Pad tight text crops and upscale tiny lines so TrOCR does not clip edge glyphs."""
    out = crop
    h, w = out.shape[:2]
    try:
        import cv2
        if h < _MIN_OCR_CROP_HEIGHT and h > 0 and w > 0:
            scale = _MIN_OCR_CROP_HEIGHT / float(h)
            out = cv2.resize(out, (max(1, int(round(w * scale))), _MIN_OCR_CROP_HEIGHT), interpolation=cv2.INTER_CUBIC)
        out = cv2.copyMakeBorder(
            out, _CROP_PAD_PX, _CROP_PAD_PX, _CROP_PAD_PX, _CROP_PAD_PX, cv2.BORDER_REPLICATE
        )
    except Exception:
        pass
    return out


def _default_loader(model_name: str):
    """Loads a TrOCRProcessor + VisionEncoderDecoderModel pair. Isolated
    as a standalone function so tests can inject a fake loader without
    requiring transformers/torch (and their large model download) to be
    installed."""
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except ImportError as exc:
        raise OCRError(
            "The 'transformers' package (and torch) is not installed. "
            "Install with `pip install transformers torch`."
        ) from exc

    try:
        try:
            processor = TrOCRProcessor.from_pretrained(model_name, local_files_only=True)
            model = VisionEncoderDecoderModel.from_pretrained(model_name, local_files_only=True)
        except Exception:
            processor = TrOCRProcessor.from_pretrained(model_name)
            model = VisionEncoderDecoderModel.from_pretrained(model_name)
    except Exception as exc:
        raise OCRError(f"Failed to load TrOCR model '{model_name}': {exc}") from exc

    return processor, model


def _resolve_device(requested: Optional[str]) -> str:
    if requested:
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception as exc:
        logger.warning("Could not detect a CUDA device (%s); using CPU.", exc)
        return "cpu"


class TrOCREngine:
    """Loads TrOCR once, then runs repeated OCR on cropped regions.

    Parameters:
        model_name: Hugging Face model id. The application uses
                    microsoft/trocr-base-printed and
                    microsoft/trocr-base-handwritten.
        device: "cuda", "cpu", or None to auto-detect.
        _loader: Internal hook for dependency injection in tests. Not
                  intended for normal use.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        use_fp16: Optional[bool] = None,
        _loader: Optional[Callable[[str], tuple]] = None,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(device)
        self.use_fp16 = bool(self.device.startswith("cuda")) if use_fp16 is None else bool(use_fp16)
        self.fp16_active = False

        loader = _loader or _default_loader
        try:
            self.processor, self.model = loader(model_name)
        except OCRError:
            raise
        except Exception as exc:
            raise OCRError(f"Failed to load TrOCR model '{model_name}': {exc}") from exc

        if hasattr(self.model, "to"):
            try:
                self.model.to(self.device)
            except Exception as exc:
                logger.warning("Could not move model to device='%s' (%s); falling back to CPU.", self.device, exc)
                self.device = "cpu"
                try:
                    self.model.to(self.device)
                except Exception as cpu_exc:
                    raise OCRError(f"Could not initialize TrOCR on CPU after device failure: {cpu_exc}") from cpu_exc
        if self.device.startswith("cuda") and self.use_fp16 and hasattr(self.model, "half"):
            try:
                self.model.half()
                self.fp16_active = True
            except Exception as exc:
                logger.warning("Could not enable FP16 for TrOCR '%s' (%s); using FP32.", self.model_name, exc)
                self.fp16_active = False
        if self.device.startswith("cuda"):
            try:
                import torch
                torch.backends.cudnn.benchmark = True
            except Exception:
                pass
        if hasattr(self.model, "eval"):
            try:
                self.model.eval()
            except Exception as exc:
                raise OCRError(f"Could not initialize TrOCR model '{model_name}': {exc}") from exc

        logger.info("TrOCREngine ready | model='%s' device='%s' fp16=%s", self.model_name, self.device, self.fp16_active)

    @staticmethod
    def _is_cuda_oom(exc: BaseException) -> bool:
        return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"

    def _fallback_to_cpu(self, reason: BaseException) -> None:
        logger.warning("TrOCR CUDA OOM (%s); moving '%s' to CPU FP32.", reason, self.model_name)
        self.device = "cpu"
        self.fp16_active = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if hasattr(self.model, "float"):
            self.model.float()
        if hasattr(self.model, "to"):
            self.model.to("cpu")

    def _run_generate(self, pil_images):
        """Run TrOCR processor + generate on 1 or more PIL images with FP16 + OOM CPU fallback."""
        pixel_values = self.processor(images=pil_images, return_tensors="pt").pixel_values
        try:
            import torch
        except ImportError:
            torch = None

        def _invoke(pv):
            if hasattr(pv, "to"):
                if torch is not None and self.fp16_active and self.device.startswith("cuda"):
                    pv = pv.to(self.device, dtype=torch.float16, non_blocking=True)
                else:
                    pv = pv.to(self.device)
            if torch is not None:
                with torch.inference_mode():
                    return self.model.generate(
                        pv,
                        output_scores=True,
                        return_dict_in_generate=True,
                        max_new_tokens=128,
                    )
            return self.model.generate(
                pv,
                output_scores=True,
                return_dict_in_generate=True,
                max_new_tokens=128,
            )

        try:
            return _invoke(pixel_values)
        except Exception as exc:
            if self.device.startswith("cuda") and self._is_cuda_oom(exc):
                self._fallback_to_cpu(exc)
                return _invoke(pixel_values)
            raise

    def read_region(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
        frame_id: Optional[str] = None,
        source_class: Optional[str] = None,
    ) -> OCRResult:
        """Crop `bbox` out of `frame` and run TrOCR on it.

        Raises:
            OCRError: if the frame/bbox is invalid, or inference fails.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise OCRError("read_region() received an empty or invalid frame array.")

        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            raise OCRError(f"bbox {bbox} is degenerate or entirely outside the frame ({width}x{height}).")

        crop = _preprocess_crop(frame[y1:y2, x1:x2])

        try:
            from PIL import Image
            rgb_crop = crop[:, :, ::-1] if crop.ndim == 3 else crop  # BGR -> RGB
            pil_image = Image.fromarray(rgb_crop)
        except Exception as exc:
            raise OCRError(f"Failed to convert crop to an image for TrOCR: {exc}") from exc

        try:
            outputs = self._run_generate(pil_image)
            text = self.processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0]
            confidence = self._score_to_confidence(outputs)
        except Exception as exc:
            raise OCRError(f"TrOCR inference failed: {exc}") from exc

        if self.model_name == PRINTED_MODEL:
            recognition_type = "printed"
        elif self.model_name == HANDWRITTEN_MODEL:
            recognition_type = "handwritten"
        else:
            recognition_type = None
        return OCRResult(
            text=text.strip(), confidence=confidence, bbox=bbox, frame_id=frame_id,
            source_class=source_class, recognition_type=recognition_type,
        )

    def read_regions(
        self,
        frame: np.ndarray,
        regions: List[dict],
        batch_size: int = 8,
    ) -> List[OCRResult]:
        """Batch convenience: run OCR over several candidate regions from the same frame.

        Uses true mini-batch GPU/CPU inference when running on a real PyTorch TrOCR model
        with multiple valid regions, falling back to per-region execution for fakes or errors.
        """
        if not regions:
            return []
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []

        # Attempt batched inference when >=2 regions and running on a real PyTorch TrOCR model.
        can_batch = len(regions) > 1 and hasattr(self.model, "parameters")
        if can_batch:
            try:
                import torch
                from PIL import Image

                height, width = frame.shape[:2]
                valid_meta = []
                pil_batch = []
                for region in regions:
                    bbox = region["bbox"]
                    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if x2 <= x1 or y2 <= y1:
                        logger.warning("Skipping invalid region %s", bbox)
                        continue
                    crop = _preprocess_crop(frame[y1:y2, x1:x2])
                    rgb_crop = crop[:, :, ::-1] if crop.ndim == 3 else crop
                    pil_batch.append(Image.fromarray(rgb_crop))
                    valid_meta.append(region)

                if not valid_meta:
                    return []

                recognition_type = (
                    "printed" if self.model_name == PRINTED_MODEL
                    else ("handwritten" if self.model_name == HANDWRITTEN_MODEL else None)
                )
                batched_results: List[OCRResult] = []
                model_cfg = getattr(self.model, "config", None)
                eos_id = getattr(model_cfg, "eos_token_id", None)
                pad_id = getattr(model_cfg, "pad_token_id", None)
                if eos_id is None:
                    eos_id = getattr(getattr(self.processor, "tokenizer", None), "eos_token_id", None)
                if pad_id is None:
                    pad_id = getattr(getattr(self.processor, "tokenizer", None), "pad_token_id", None)

                step_size = max(1, int(batch_size))
                for start_idx in range(0, len(pil_batch), step_size):
                    sub_imgs = pil_batch[start_idx:start_idx + step_size]
                    sub_meta = valid_meta[start_idx:start_idx + step_size]
                    outputs = self._run_generate(sub_imgs)
                    sequences = outputs.sequences
                    texts = self.processor.batch_decode(sequences, skip_special_tokens=True)
                    scores = getattr(outputs, "scores", None) or []
                    seq_cpu = sequences.detach().cpu().tolist() if torch.is_tensor(sequences) else None
                    for item_idx, (meta, text) in enumerate(zip(sub_meta, texts)):
                        item_probs = []
                        seq_row = seq_cpu[item_idx] if seq_cpu is not None and item_idx < len(seq_cpu) else None
                        for step_idx, step_scores in enumerate(scores):
                            tok_id = None
                            if seq_row is not None and (step_idx + 1) < len(seq_row):
                                tok_id = seq_row[step_idx + 1]
                                if pad_id is not None and tok_id == pad_id and tok_id != eos_id:
                                    continue
                            if torch.is_tensor(step_scores) and step_scores.ndim >= 2 and item_idx < step_scores.shape[0]:
                                item_probs.append(float(torch.softmax(step_scores[item_idx], dim=-1).max()))
                            if eos_id is not None and tok_id == eos_id:
                                break
                        conf = sum(item_probs) / len(item_probs) if item_probs else 0.0
                        batched_results.append(
                            OCRResult(
                                text=text.strip(),
                                confidence=conf,
                                bbox=meta["bbox"],
                                frame_id=meta.get("frame_id"),
                                source_class=meta.get("source_class"),
                                recognition_type=recognition_type,
                            )
                        )
                return batched_results
            except Exception as exc:
                logger.debug("Batched TrOCR failed (%s); falling back to per-region reads.", exc)

        results: List[OCRResult] = []
        for region in regions:
            try:
                result = self.read_region(
                    frame,
                    bbox=region["bbox"],
                    frame_id=region.get("frame_id"),
                    source_class=region.get("source_class"),
                )
                results.append(result)
            except OCRError as exc:
                logger.warning("Skipping region %s: %s", region.get("bbox"), exc)
        return results

    @staticmethod
    def _score_to_confidence(outputs) -> float:
        """Derive a rough [0,1] confidence from TrOCR's per-token
        generation scores: the average of the top (chosen) token's
        softmax probability across all generated tokens. Not a
        calibrated probability of correctness, but a useful relative
        signal — a low value reliably means the model was unsure."""
        scores = getattr(outputs, "scores", None)
        if not scores:
            return 0.0

        torch = None
        if any(not isinstance(step_scores, (list, tuple)) for step_scores in scores):
            try:
                import torch as torch_module
                torch = torch_module
            except ImportError:
                pass

        probs = []
        for step_scores in scores:
            if torch is not None and torch.is_tensor(step_scores):
                step_probs = torch.softmax(step_scores, dim=-1)
                probs.append(float(step_probs.max()))
            elif hasattr(step_scores, "__iter__"):
                vals = [float(v) for v in step_scores]
                if not vals:
                    continue
                if len(vals) == 1:
                    probs.append(max(0.0, min(1.0, vals[0])))
                else:
                    arr = np.asarray(vals, dtype=np.float64)
                    arr -= float(np.max(arr))
                    exp_arr = np.exp(arr)
                    probs.append(float(np.max(exp_arr / np.sum(exp_arr))))
            else:
                probs.append(max(0.0, min(1.0, float(step_scores))))

        return sum(probs) / len(probs) if probs else 0.0


class TrOCRPairEngine:
    """Keep both pretrained recognizers loaded and select the best crop result."""

    def __init__(
        self,
        device: Optional[str] = None,
        use_fp16: Optional[bool] = None,
        _engine_factory: Optional[Callable[..., TrOCREngine]] = None,
    ) -> None:
        factory = _engine_factory or TrOCREngine
        self.engines: dict[str, TrOCREngine] = {}
        self.errors: dict[str, str] = {}
        self._lock = threading.Lock()
        for recognition_type, model_name in (
            ("printed", PRINTED_MODEL),
            ("handwritten", HANDWRITTEN_MODEL),
        ):
            try:
                if _engine_factory is None:
                    self.engines[recognition_type] = factory(model_name=model_name, device=device, use_fp16=use_fp16)
                else:
                    self.engines[recognition_type] = factory(model_name=model_name, device=device)
            except Exception as exc:
                self.errors[recognition_type] = str(exc)
                logger.warning("Could not load %s TrOCR model: %s", recognition_type, exc)
        if not self.engines:
            details = "; ".join(f"{name}: {error}" for name, error in self.errors.items())
            raise OCRError(f"Neither pretrained TrOCR model could be loaded. {details}")

    @staticmethod
    def release_cuda_cache() -> None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def read_region(
        self,
        frame: np.ndarray,
        bbox: Tuple[float, float, float, float],
        frame_id: Optional[str] = None,
        source_class: Optional[str] = None,
    ) -> OCRResult:
        results: List[OCRResult] = []
        errors: List[str] = []
        # Serialize use of shared model instances; callers may have live and offline sessions.
        with self._lock:
            for recognition_type, engine in self.engines.items():
                try:
                    result = engine.read_region(frame, bbox, frame_id, source_class)
                    result.recognition_type = recognition_type
                    results.append(result)
                    # Fast cascade: if printed TrOCR is very confident on non-empty text, skip handwritten.
                    if (
                        recognition_type == "printed"
                        and result.text.strip()
                        and result.confidence >= _PRINTED_FAST_ACCEPT_CONFIDENCE
                    ):
                        break
                except OCRError as exc:
                    errors.append(f"{recognition_type}: {exc}")
        if not results:
            raise OCRError("Both TrOCR models failed on this text region. " + "; ".join(errors))
        nonempty = [result for result in results if result.text.strip()]
        return max(nonempty or results, key=lambda result: result.confidence)

    @staticmethod
    def _bbox_key(bbox: Tuple[float, float, float, float]) -> Tuple[int, int, int, int]:
        return tuple(int(round(v)) for v in bbox)

    @classmethod
    def _align_results(cls, regions: List[dict], results: List[OCRResult]) -> List[Optional[OCRResult]]:
        """Map returned OCRResult objects back to their exact input slot order."""
        from collections import deque

        by_exact: dict[tuple, deque] = {}
        by_rounded: dict[tuple, deque] = {}
        for idx, region in enumerate(regions):
            exact = tuple(region["bbox"])
            rounded = cls._bbox_key(exact)
            by_exact.setdefault(exact, deque()).append(idx)
            by_rounded.setdefault(rounded, deque()).append(idx)

        aligned: List[Optional[OCRResult]] = [None] * len(regions)
        for res in results:
            exact = tuple(res.bbox)
            slot = None
            q = by_exact.get(exact)
            while q:
                cand = q.popleft()
                if aligned[cand] is None:
                    slot = cand
                    break
            if slot is None:
                rq = by_rounded.get(cls._bbox_key(exact))
                while rq:
                    cand = rq.popleft()
                    if aligned[cand] is None:
                        slot = cand
                        break
            if slot is not None:
                aligned[slot] = res
        return aligned

    @staticmethod
    def _call_sub_batch(engine: TrOCREngine, frame: np.ndarray, regions: List[dict], batch_size: int) -> List[OCRResult]:
        if hasattr(engine, "read_regions"):
            try:
                import inspect
                params = inspect.signature(engine.read_regions).parameters
                if "batch_size" in params:
                    return engine.read_regions(frame, regions, batch_size=batch_size)
            except (TypeError, ValueError):
                pass
            return engine.read_regions(frame, regions)
        out: List[OCRResult] = []
        for region in regions:
            try:
                out.append(
                    engine.read_region(
                        frame,
                        bbox=region["bbox"],
                        frame_id=region.get("frame_id"),
                        source_class=region.get("source_class"),
                    )
                )
            except OCRError as exc:
                logger.warning("Skipping region %s: %s", region.get("bbox"), exc)
        return out

    def read_regions(self, frame: np.ndarray, regions: List[dict], batch_size: int = 8) -> List[OCRResult]:
        """Batch-read regions using printed TrOCR first, then selectively batch handwritten."""
        if not regions:
            return []
        if len(regions) == 1:
            region = regions[0]
            try:
                return [
                    self.read_region(
                        frame,
                        bbox=region["bbox"],
                        frame_id=region.get("frame_id"),
                        source_class=region.get("source_class"),
                    )
                ]
            except OCRError as exc:
                logger.warning("Skipping region %s: %s", region.get("bbox"), exc)
                return []

        step_size = max(1, int(batch_size))
        n = len(regions)
        printed_aligned: List[Optional[OCRResult]] = [None] * n
        handwritten_aligned: List[Optional[OCRResult]] = [None] * n

        with self._lock:
            printed_engine = self.engines.get("printed")
            if printed_engine is not None:
                try:
                    p_results = self._call_sub_batch(printed_engine, frame, regions, step_size)
                    for r in p_results:
                        r.recognition_type = "printed"
                    printed_aligned = self._align_results(regions, p_results)
                except Exception as exc:
                    logger.warning("Batched printed TrOCR failed (%s); continuing.", exc)

            handwritten_engine = self.engines.get("handwritten")
            if handwritten_engine is not None:
                hw_indices: List[int] = []
                hw_regions: List[dict] = []
                for idx, region in enumerate(regions):
                    p_res = printed_aligned[idx]
                    if (
                        p_res is None
                        or not p_res.text.strip()
                        or p_res.confidence < _PRINTED_FAST_ACCEPT_CONFIDENCE
                    ):
                        hw_indices.append(idx)
                        hw_regions.append(region)
                if hw_regions:
                    try:
                        h_results = self._call_sub_batch(handwritten_engine, frame, hw_regions, step_size)
                        for r in h_results:
                            r.recognition_type = "handwritten"
                        h_aligned_sub = self._align_results(hw_regions, h_results)
                        for orig_idx, h_res in zip(hw_indices, h_aligned_sub):
                            handwritten_aligned[orig_idx] = h_res
                    except Exception as exc:
                        logger.warning("Batched handwritten TrOCR failed (%s); continuing.", exc)

        ordered_results: List[OCRResult] = []
        for idx in range(n):
            candidates = [r for r in (printed_aligned[idx], handwritten_aligned[idx]) if r is not None]
            if not candidates:
                logger.warning("Both TrOCR models failed on region %s", regions[idx].get("bbox"))
                continue
            nonempty = [r for r in candidates if r.text.strip()]
            ordered_results.append(max(nonempty or candidates, key=lambda r: r.confidence))
        return ordered_results

    def status(self) -> dict:
        return {
            "models": {
                name: {
                    "model": model.model_name,
                    "loaded": True,
                    "device": model.device,
                    "fp16": bool(getattr(model, "fp16_active", False)),
                    "error": "",
                }
                for name, model in self.engines.items()
            } | {
                name: {
                    "model": PRINTED_MODEL if name == "printed" else HANDWRITTEN_MODEL,
                    "loaded": False,
                    "device": None,
                    "fp16": False,
                    "error": error,
                }
                for name, error in self.errors.items()
            }
        }
