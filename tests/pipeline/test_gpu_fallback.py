"""Tests for CUDA/CPU device selection, FP16 configuration, and graceful CUDA OOM fallback."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from privarcy.detection.detector import YOLODetector
from privarcy.ocr.engine import TrOCREngine, TrOCRPairEngine
from privarcy.pipeline.config import PipelineConfig
from privarcy.pipeline.frame_engine import FrameEngine


class _OomOnceYolo:
    """Fake YOLO model that raises CUDA OOM on first CUDA call, then succeeds on CPU."""

    names = {0: "face"}

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def predict(self, **kwargs):
        self.calls.append(dict(kwargs))
        if str(kwargs.get("device", "")).startswith("cuda"):
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        return []

    def __call__(self, frame, **kwargs):
        self.calls.append(dict(kwargs))
        if str(kwargs.get("device", "")).startswith("cuda"):
            raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")
        return [SimpleNamespace(boxes=None)]


def test_frame_engine_explicit_cpu_fallback():
    model = _OomOnceYolo()
    cfg = PipelineConfig(device="cpu", use_fp16=True, ocr_enabled=False)
    engine = FrameEngine(model, cfg)

    assert engine.device == "cpu"
    assert engine.fp16_active is False

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    engine.process(frame, 0, 30.0)
    assert model.calls[-1]["device"] == "cpu"
    assert "half" not in model.calls[-1]
    assert "quantize" not in model.calls[-1]


def test_frame_engine_recovers_from_cuda_oom(monkeypatch):
    monkeypatch.setattr(FrameEngine, "_detect_cuda", staticmethod(lambda: True))
    model = _OomOnceYolo()
    cfg = PipelineConfig(device="cuda:0", use_fp16=True, ocr_enabled=False)
    engine = FrameEngine(model, cfg)

    assert engine.device == "cuda:0"
    assert engine.fp16_active is True

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    engine.process(frame, 0, 30.0)

    assert len(model.calls) == 2
    assert model.calls[0]["device"] == "cuda:0"
    assert model.calls[1]["device"] == "cpu"
    assert "half" not in model.calls[1]
    assert "quantize" not in model.calls[1]
    assert engine.device == "cpu"
    assert engine.fp16_active is False


def test_yolo_detector_recovers_from_cuda_oom():
    model = _OomOnceYolo()
    detector = YOLODetector(model_path="fake.pt", device="cuda:0", half=True, _model_loader=lambda _p: model)

    assert detector.device == "cuda:0"
    assert detector.half is True

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    result = detector.predict(frame)

    assert result.device == "cpu"
    assert detector.device == "cpu"
    assert detector.half is False
    assert len(model.calls) == 2
    assert model.calls[0]["device"] == "cuda:0"
    assert model.calls[1]["device"] == "cpu"
    assert "half" not in model.calls[1]
    assert "quantize" not in model.calls[1]


def test_trocr_explicit_cpu_and_oom_fallback():
    pair = TrOCRPairEngine(
        device="cpu",
        use_fp16=True,
        _engine_factory=lambda model_name, device: TrOCREngine(
            model_name=model_name,
            device=device,
            use_fp16=True,
            _loader=lambda _m: (MagicMock(), MagicMock()),
        ),
    )
    assert pair.engines["printed"].device == "cpu"
    assert pair.engines["printed"].fp16_active is False
    assert pair.engines["handwritten"].device == "cpu"
    assert pair.engines["handwritten"].fp16_active is False

    # Simulate a loaded CUDA TrOCREngine hitting CUDA OOM during generate()
    call_log: list[str] = []

    class _FakeModel:
        def to(self, dev):
            call_log.append(f"to:{dev}")
            return self

        def half(self):
            call_log.append("half")
            return self

        def float(self):
            call_log.append("float")
            return self

        def eval(self):
            return self

        def generate(self, pixel_values, **kwargs):
            call_log.append(f"gen:{engine.device}")
            if engine.device.startswith("cuda"):
                raise RuntimeError("CUDA out of memory")
            return SimpleNamespace(sequences=[[1, 2]], scores=None)

    fake_pixels = MagicMock()
    fake_pixels.to.return_value = fake_pixels
    fake_proc = MagicMock()
    fake_proc.return_value = SimpleNamespace(pixel_values=fake_pixels)
    fake_proc.batch_decode.return_value = ["RECOVERED TEXT"]

    engine = TrOCREngine(
        device="cuda",
        use_fp16=True,
        _loader=lambda _m: (fake_proc, _FakeModel()),
    )
    engine.device = "cuda"
    engine.fp16_active = True

    out = engine._run_generate([MagicMock()])
    assert out.sequences == [[1, 2]]
    assert engine.device == "cpu"
    assert engine.fp16_active is False
    assert "to:cpu" in call_log
    assert "float" in call_log
    assert call_log[-1] == "gen:cpu"
