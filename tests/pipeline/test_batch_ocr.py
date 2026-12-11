"""Comprehensive regression tests for batched uncached OCR in TextRedactionStage and TrOCRPairEngine."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from privarcy.ocr.engine import TrOCREngine, TrOCRPairEngine
from privarcy.ocr.localizer import TextRegion
from privarcy.ocr.models import OCRResult
from privarcy.pipeline.config import PipelineConfig
from privarcy.pipeline.text_stage import TextRedactionStage, TextStats


class _StaticLocalizer:
    min_height = 8
    detector_status = {"backend": "test", "state": "active"}

    def __init__(self, sequences: list[list[TextRegion]]) -> None:
        self._iter = iter(sequences)

    def locate(self, image, offset=(0, 0)):
        return next(self._iter, [])


class _Provider:
    def __init__(self, engine) -> None:
        self._engine = engine

    def get(self):
        return self._engine


class _BatchSpyOCR:
    """Fake OCR engine implementing both read_region and read_regions to verify batching behavior."""

    def __init__(self, text_by_box: dict[tuple, tuple[str, float]], *, reverse_output: bool = False) -> None:
        self.text_by_box = text_by_box
        self.reverse_output = reverse_output
        self.batch_calls: list[tuple[list[tuple], int]] = []
        self.single_calls: list[tuple] = []

    def read_region(self, frame, bbox, frame_id=None, source_class=None):
        key = tuple(bbox)
        self.single_calls.append(key)
        text, conf = self.text_by_box.get(key, ("", 0.1))
        return OCRResult(text=text, confidence=conf, bbox=key, frame_id=frame_id, source_class=source_class)

    def read_regions(self, frame, regions, batch_size: int = 8):
        boxes = [tuple(r["bbox"]) for r in regions]
        self.batch_calls.append((boxes, batch_size))
        out = []
        for r in regions:
            key = tuple(r["bbox"])
            if key not in self.text_by_box:
                continue
            text, conf = self.text_by_box[key]
            out.append(
                OCRResult(
                    text=text,
                    confidence=conf,
                    bbox=key,
                    frame_id=r.get("frame_id"),
                    source_class=r.get("source_class"),
                )
            )
        if self.reverse_output:
            out.reverse()
        return out


def _blank_frame(h: int = 360, w: int = 640) -> np.ndarray:
    frame = np.full((h, w, 3), 240, np.uint8)
    cv2.putText(frame, "Line A", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(frame, "Line B", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(frame, "Line C", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(frame, "Line D", (20, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.putText(frame, "Line E", (20, 280), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    return frame


def test_empty_ocr_input_makes_zero_calls():
    ocr = _BatchSpyOCR({})
    stage = TextRedactionStage(_Provider(ocr), PipelineConfig(), localizer=_StaticLocalizer([[]]))
    stats = TextStats()

    findings = stage.process(_blank_frame(), (0, 0, 640, 360), "text", 1, "f1", stats=stats)

    assert findings == []
    assert ocr.batch_calls == []
    assert ocr.single_calls == []
    assert stats.lines_found == 0
    assert stats.lines_attempted == 0


def test_single_uncached_region_uses_single_read_without_batch_overhead():
    b1 = (10, 20, 220, 50)
    ocr = _BatchSpyOCR({b1: ("Email: ada@example.com", 0.96)})
    stage = TextRedactionStage(_Provider(ocr), PipelineConfig(), localizer=_StaticLocalizer([[TextRegion(b1, 1.0)]]))
    stats = TextStats()

    findings = stage.process(_blank_frame(), (0, 0, 640, 360), "text", 1, "f1", stats=stats)

    assert len(findings) == 1
    assert findings[0].bbox == (8, 18, 222, 52)
    assert findings[0].patterns == ["email"]
    assert ocr.single_calls == [b1]
    assert ocr.batch_calls == []
    assert stats.lines_read == 1


def test_multiple_uncached_regions_batched_preserving_order_and_alignment():
    b1 = (10, 20, 260, 50)
    b2 = (10, 80, 260, 110)
    b3 = (10, 140, 260, 170)
    b4 = (10, 200, 260, 230)
    b5 = (10, 260, 260, 290)
    regions = [TextRegion(b, 1.0) for b in (b1, b2, b3, b4, b5)]
    ocr = _BatchSpyOCR(
        {
            b1: ("Name: Ada Lovelace", 0.97),
            b2: ("Weekly weather report", 0.98),
            b3: ("4111 1111 1111 1111", 0.97),
            b4: ("ada@example.com", 0.95),
            b5: ("+63 917 123 4567", 0.99),
        },
        reverse_output=True,  # proves bbox alignment does not rely on output order
    )
    cfg = PipelineConfig(ocr_max_new_lines_per_frame=10, ocr_batch_size=3)
    stage = TextRedactionStage(_Provider(ocr), cfg, localizer=_StaticLocalizer([regions, regions]))
    stats = TextStats()
    frame = _blank_frame()

    findings = stage.process(frame, (0, 0, 640, 360), "text", 1, "f1", stats=stats)

    # All 5 uncached regions processed in ONE batch call with configured batch_size=3
    assert len(ocr.batch_calls) == 1
    assert ocr.batch_calls[0] == ([b1, b2, b3, b4, b5], 3)
    assert ocr.single_calls == []

    # Exact detection order preserved (b1, b3, b4, b5; harmless b2 excluded)
    assert [f.bbox for f in findings] == [
        (8, 18, 262, 52),
        (8, 138, 262, 172),
        (8, 198, 262, 232),
        (8, 258, 262, 292),
    ]
    assert [f.patterns[0] for f in findings] == ["name", "credit_card_number", "email", "phone_number"]
    assert all(f.new is True for f in findings)

    # Second frame: all 5 hit cache -> ZERO OCR calls
    findings_cached = stage.process(frame, (0, 0, 640, 360), "text", 2, "f2", stats=stats)
    assert len(ocr.batch_calls) == 1
    assert ocr.single_calls == []
    assert [f.bbox for f in findings_cached] == [f.bbox for f in findings]
    assert all(f.new is False for f in findings_cached)
    assert stats.lines_cached == 5


def test_mixed_cached_and_uncached_batches_only_uncached_and_preserves_order():
    b1 = (10, 20, 260, 50)   # cached on frame 2
    b2 = (10, 80, 260, 110)  # new on frame 2
    b3 = (10, 140, 260, 170) # cached on frame 2
    b4 = (10, 200, 260, 230) # new on frame 2
    frame = _blank_frame()
    ocr = _BatchSpyOCR(
        {
            b1: ("Name: Ada Lovelace", 0.97),
            b2: ("SSN: 123-45-6789", 0.96),
            b3: ("ada@example.com", 0.95),
            b4: ("+63 917 123 4567", 0.99),
        }
    )
    localizer = _StaticLocalizer([
        [TextRegion(b1, 1.0), TextRegion(b3, 1.0)],
        [TextRegion(b1, 1.0), TextRegion(b2, 1.0), TextRegion(b3, 1.0), TextRegion(b4, 1.0)],
    ])
    stage = TextRedactionStage(_Provider(ocr), PipelineConfig(ocr_max_new_lines_per_frame=8), localizer=localizer)
    stats = TextStats()

    stage.process(frame, (0, 0, 640, 360), "text", 1, "f1", stats=stats)
    assert ocr.batch_calls[0][0] == [b1, b3]

    findings2 = stage.process(frame, (0, 0, 640, 360), "text", 2, "f2", stats=stats)
    # Only uncached b2 and b4 were sent to batch OCR
    assert len(ocr.batch_calls) == 2
    assert ocr.batch_calls[1][0] == [b2, b4]
    # Interleaved original order b1 (cached), b2 (new), b3 (cached), b4 (new) preserved!
    assert [f.bbox for f in findings2] == [
        (8, 18, 262, 52),
        (8, 78, 262, 112),
        (8, 138, 262, 172),
        (8, 198, 262, 232),
    ]
    assert [f.new for f in findings2] == [False, True, False, True]
    assert stats.lines_cached == 2


def test_batch_exception_falls_back_to_per_region_and_records_item_errors():
    b1 = (10, 20, 260, 50)
    b2 = (10, 80, 260, 110)
    b3 = (10, 140, 260, 170)

    class _FlakyBatchOCR:
        def __init__(self) -> None:
            self.batch_tried = 0
            self.singles: list[tuple] = []

        def read_regions(self, frame, regions, batch_size: int = 8):
            self.batch_tried += 1
            raise RuntimeError("simulated batch failure")

        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            self.singles.append(tuple(bbox))
            if tuple(bbox) == b2:
                raise RuntimeError("corrupt crop")
            if tuple(bbox) == b1:
                return OCRResult(text="Email: ada@example.com", confidence=0.95, bbox=tuple(bbox))
            return OCRResult(text="+63 917 123 4567", confidence=0.98, bbox=tuple(bbox))

    ocr = _FlakyBatchOCR()
    regions = [TextRegion(b1, 1.0), TextRegion(b2, 1.0), TextRegion(b3, 1.0)]
    stage = TextRedactionStage(_Provider(ocr), PipelineConfig(ocr_max_new_lines_per_frame=8), localizer=_StaticLocalizer([regions]))
    stats = TextStats()

    findings = stage.process(_blank_frame(), (0, 0, 640, 360), "text", 1, "f1", stats=stats)

    assert ocr.batch_tried == 1
    assert ocr.singles == [b1, b2, b3]
    assert stats.ocr_errors == 1
    assert [f.bbox for f in findings] == [(8, 18, 262, 52), (8, 138, 262, 172)]


def test_missing_batch_results_counted_as_errors_without_shifting_alignment():
    b1 = (10, 20, 260, 50)
    b2 = (10, 80, 260, 110)   # missing from batch result -> Paddle fallback should still trigger if present
    b3 = (10, 140, 260, 170)
    # b2 intentionally omitted from OCR dictionary -> batch returns only b1 and b3
    ocr = _BatchSpyOCR({b1: ("Weekly weather report", 0.98), b3: ("4111 1111 1111 1111", 0.97)})
    regions = [
        TextRegion(b1, 1.0),
        TextRegion(b2, 1.0, recognized_text="Email: backup@example.com", recognition_confidence=0.80),
        TextRegion(b3, 1.0),
    ]
    stage = TextRedactionStage(_Provider(ocr), PipelineConfig(ocr_max_new_lines_per_frame=8), localizer=_StaticLocalizer([regions]))
    stats = TextStats()

    findings = stage.process(_blank_frame(), (0, 0, 640, 360), "text", 1, "f1", stats=stats)

    assert stats.ocr_errors == 1
    # b2 kept its Paddle PII finding and b3 stayed aligned to b3 (never shifted onto b2!)
    assert [f.bbox for f in findings] == [(8, 78, 262, 112), (8, 138, 262, 172)]
    assert [f.patterns[0] for f in findings] == ["email", "credit_card_number"]


def test_trocr_pair_engine_batches_printed_then_selectively_batches_handwritten():
    b1 = (10, 20, 260, 50)   # high-conf printed (>=0.96) -> must NOT be sent to handwritten
    b2 = (10, 80, 260, 110)  # low-conf printed (<0.96) -> MUST be batched to handwritten
    b3 = (10, 140, 260, 170) # empty printed -> MUST be batched to handwritten
    b4 = (10, 200, 260, 230) # high-conf printed (>=0.96) -> must NOT be sent to handwritten

    class _FakeSubEngine:
        def __init__(self, model_name: str, responses: dict[tuple, tuple[str, float]]) -> None:
            self.model_name = model_name
            self.device = "cpu"
            self.fp16_active = False
            self.responses = responses
            self.batch_calls: list[tuple[list[tuple], int]] = []

        def read_regions(self, frame, regions, batch_size: int = 8):
            self.batch_calls.append(([tuple(r["bbox"]) for r in regions], batch_size))
            return [
                OCRResult(text=self.responses[tuple(r["bbox"])][0], confidence=self.responses[tuple(r["bbox"])][1], bbox=tuple(r["bbox"]))
                for r in regions
                if tuple(r["bbox"]) in self.responses
            ]

    sub_engines: dict[str, _FakeSubEngine] = {}

    def _factory(model_name, device):
        if "printed" in model_name:
            eng = _FakeSubEngine(
                model_name,
                {
                    b1: ("4111 1111 1111 1111", 0.98),
                    b2: ("Name: Ada", 0.72),
                    b3: ("", 0.10),
                    b4: ("+63 917 123 4567", 0.99),
                },
            )
            sub_engines["printed"] = eng
            return eng
        eng = _FakeSubEngine(
            model_name,
            {
                b2: ("Name: Ada Lovelace", 0.94),
                b3: ("ada@example.com", 0.91),
            },
        )
        sub_engines["handwritten"] = eng
        return eng

    pair = TrOCRPairEngine(device="cpu", _engine_factory=_factory)
    regions = [{"bbox": b, "frame_id": "f1", "source_class": "text"} for b in (b1, b2, b3, b4)]
    results = pair.read_regions(_blank_frame(), regions, batch_size=2)

    # Printed received all 4 regions in one call with batch_size=2; handwritten received ONLY [b2, b3]!
    assert sub_engines["printed"].batch_calls == [([b1, b2, b3, b4], 2)]
    assert sub_engines["handwritten"].batch_calls == [([b2, b3], 2)]

    # Exact input order & best recognizer selected per region
    assert [r.bbox for r in results] == [b1, b2, b3, b4]
    assert [r.text for r in results] == [
        "4111 1111 1111 1111",
        "Name: Ada Lovelace",
        "ada@example.com",
        "+63 917 123 4567",
    ]
    assert [r.recognition_type for r in results] == ["printed", "handwritten", "handwritten", "printed"]


def test_trocr_engine_read_regions_handles_incomplete_batches_on_cpu():
    """Verify real TrOCREngine mini-batch slicing with incomplete final batch (5 regions, batch_size=2)."""
    batch_sizes_seen: list[int] = []

    class _FakeBatchModel:
        config = type("Cfg", (), {"eos_token_id": 2, "pad_token_id": 1})()

        def parameters(self):
            return iter([])

        def to(self, dev):
            return self

        def eval(self):
            return self

        def generate(self, pixel_values, **kwargs):
            bsz = len(pixel_values)
            batch_sizes_seen.append(bsz)
            return type(
                "Out",
                (),
                {
                    "sequences": [[0, 10, 2] for _ in range(bsz)],
                    "scores": None,
                },
            )()

    class _FakeProcessor:
        def __call__(self, images, return_tensors="pt"):
            imgs = images if isinstance(images, list) else [images]
            return type("Batch", (), {"pixel_values": imgs})()

        def batch_decode(self, sequences, skip_special_tokens=True):
            return [f"text-{i}" for i in range(len(sequences))]

    engine = TrOCREngine(device="cpu", use_fp16=True, _loader=lambda _m: (_FakeProcessor(), _FakeBatchModel()))
    assert engine.device == "cpu"
    assert engine.fp16_active is False

    frame = _blank_frame()
    regions = [{"bbox": (10, 20 + i * 50, 220, 50 + i * 50), "frame_id": "f1"} for i in range(5)]
    results = engine.read_regions(frame, regions, batch_size=2)

    assert batch_sizes_seen == [2, 2, 1]
    assert len(results) == 5
    assert [r.bbox for r in results] == [r["bbox"] for r in regions]


def test_real_gpu_fp16_batched_text_stage_if_cuda_available():
    """Smoke-verify real TrOCRPairEngine GPU FP16 batched execution inside TextRedactionStage."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    frame = np.full((340, 600, 3), 255, np.uint8)
    lines_spec = [
        ((30, 25, 420, 75), "Name: Ada Lovelace"),
        ((30, 95, 480, 145), "Weekly Weather Report"),
        ((30, 165, 460, 215), "4111 1111 1111 1111"),
        ((30, 235, 420, 285), "ada@example.com"),
    ]
    for (x1, _y1, _x2, y2), txt in lines_spec:
        cv2.putText(frame, txt, (x1 + 8, y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 15, 15), 2, cv2.LINE_AA)

    pair = TrOCRPairEngine(device="cuda", use_fp16=True)
    assert pair.engines["printed"].fp16_active is True
    localizer = _StaticLocalizer([[TextRegion(box, 1.0) for box, _ in lines_spec]])
    stage = TextRedactionStage(
        _Provider(pair),
        PipelineConfig(ocr_max_new_lines_per_frame=8, ocr_batch_size=8),
        localizer=localizer,
    )
    findings = stage.process(frame, (0, 0, 600, 340), "text", 1, "gpu-f1")
    found_patterns = {p for f in findings for p in f.patterns}
    assert {"name", "credit_card_number", "email"}.issubset(found_patterns)
    assert len(findings) == 3  # harmless "Weekly Weather Report" excluded
    pair.release_cuda_cache()
