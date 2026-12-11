"""Regression tests for advanced privacy masking, motion-aware temporal tracking,
UVC fixed-zoom controls, live OCR region gating, and dynamic LiveSession telemetry.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import cv2
import numpy as np

from privarcy.capture.sources import CameraSource
from privarcy.ocr.localizer import TextRegion
from privarcy.ocr.models import OCRResult
from privarcy.pipeline.config import PipelineConfig
from privarcy.pipeline.frame_engine import FrameEngine
from privarcy.pipeline.live_session import LiveSession
from privarcy.pipeline.redact_ops import blur, pixelate, redact_region, solid
from tests.support.fakes import FakeYolo


def _textured_frame(h: int = 480, w: int = 640) -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    # High-contrast text target inside (120, 120, 360, 280)
    cv2.rectangle(frame, (120, 120), (360, 280), (245, 245, 245), -1)
    cv2.putText(frame, "4111 1111", (135, 215), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (10, 10, 10), 3, cv2.LINE_AA)
    return frame


def test_smooth_gaussian_blur_preserves_exterior_and_hides_interior_detail():
    orig = _textured_frame()
    out = orig.copy()
    blur(out, 120, 120, 360, 280)

    # Zero pixel spill outside the target ROI
    assert np.array_equal(out[:120, :], orig[:120, :])
    assert np.array_equal(out[280:, :], orig[280:, :])
    assert np.array_equal(out[:, :120], orig[:, :120])
    assert np.array_equal(out[:, 360:], orig[:, 360:])

    # High-frequency edge energy inside the sensitive core is heavily suppressed
    orig_grad = float(np.abs(cv2.Laplacian(orig[140:260, 140:340], cv2.CV_32F)).mean())
    blur_grad = float(np.abs(cv2.Laplacian(out[140:260, 140:340], cv2.CV_32F)).mean())
    assert blur_grad < orig_grad * 0.15


def test_pixelate_is_coarse_and_clamped_and_solid_is_gap_free():
    orig = _textured_frame()
    pix = orig.copy()
    pixelate(pix, 120, 120, 360, 280)
    # Exterior untouched; interior quantized to coarse unreadable blocks
    assert np.array_equal(pix[:120, :], orig[:120, :])
    orig_grad = float(np.abs(cv2.Laplacian(orig[120:280, 120:360], cv2.CV_32F)).mean())
    pix_grad = float(np.abs(cv2.Laplacian(pix[120:280, 120:360], cv2.CV_32F)).mean())
    assert pix_grad < orig_grad * 0.45
    # Verify uniform pixel blocks inside the pixelated ROI (at least 10x10 px flat blocks)
    block = pix[120:130, 120:130]
    assert np.all(block == block[0, 0])

    sol = orig.copy()
    solid(sol, -20, 120, 360, 999)
    assert np.all(sol[120:, :360] == 0)
    assert np.array_equal(sol[:120, :], orig[:120, :])

    # Overlapping regions with all 3 modes never crash
    mix = orig.copy()
    redact_region(mix, 100, 100, 260, 260, "Blur")
    redact_region(mix, 200, 160, 380, 320, "Pixelate")
    redact_region(mix, 240, 200, 320, 260, "Solid Mask")
    assert np.all(mix[200:260, 240:320] == 0)


def test_motion_aware_tracking_projects_held_mask_and_expires_safely():
    # Moving credit_card across frames 0..2, drops out on frames 3..4 (held), then stays gone through expiry.
    seq = [
        [("credit_card", 0.92, (100, 100, 200, 160))],
        [("credit_card", 0.92, (130, 100, 230, 160))],
        [("credit_card", 0.92, (160, 100, 260, 160))],
        [],  # missed 1 -> held & projected rightward
        [],  # missed 2 -> held & projected rightward
        [],  # missed 3 -> expired (track_max_gap=2)
    ]
    cfg = PipelineConfig(
        redaction_method="Solid Mask",
        box_padding={},
        track_max_gap=2,
        hold_missed_detections=True,
        ocr_enabled=False,
    )
    eng = FrameEngine(FakeYolo(seq), cfg, live=True)
    frame = np.full((400, 640, 3), 200, dtype=np.uint8)

    eng.process(frame.copy(), 0, 30.0)
    tid0 = eng.tracks[0]["track_id"]
    eng.process(frame.copy(), 1, 30.0)
    eng.process(frame.copy(), 2, 30.0)
    assert len(eng.tracks) == 1
    assert eng.tracks[0]["track_id"] == tid0
    assert eng.tracks[0]["vel"][0] > 10.0  # positive rightward motion estimated

    # Frame 3 (missed 1): mask is held AND projected forward beyond old x2
    out3 = eng.process(frame.copy(), 3, 30.0)
    assert out3.held == 1 and out3.redactions == 1
    assert (out3.frame[115:145, 220:255] == 0).all()

    # Frame 4 (missed 2): still held
    out4 = eng.process(frame.copy(), 4, 30.0)
    assert out4.held == 1 and out4.redactions == 1

    # Frame 5 (missed 3 > track_max_gap=2): expired cleanly (never persists indefinitely)
    out5 = eng.process(frame.copy(), 5, 30.0)
    assert out5.held == 0 and out5.redactions == 0
    assert len(eng.tracks) == 0


def test_tracking_never_merges_different_classes():
    seq = [
        [("id_card", 0.92, (100, 100, 220, 180))],
        [("credit_card", 0.92, (102, 100, 222, 180))],
    ]
    cfg = PipelineConfig(redaction_method="Solid Mask", ocr_enabled=False, track_max_gap=3)
    eng = FrameEngine(FakeYolo(seq), cfg, live=True)
    frame = np.full((320, 480, 3), 200, dtype=np.uint8)
    eng.process(frame.copy(), 0, 30.0)
    eng.process(frame.copy(), 1, 30.0)
    assert len(eng.tracks) == 2
    assert {t["label"] for t in eng.tracks} == {"id_card", "credit_card"}
    assert eng.tracks[0]["track_id"] != eng.tracks[1]["track_id"]


def test_uvc_100_zoom_and_live_session_real_telemetry():
    class Uvc100Cap:
        def __init__(self) -> None:
            self.props = {cv2.CAP_PROP_ZOOM: 100.0, cv2.CAP_PROP_PAN: -1.0, cv2.CAP_PROP_TILT: -1.0}
            self.released = False

        def isOpened(self):
            return not self.released

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_ZOOM:
                if value == 100:
                    self.props[prop] = 100.0
                    return True
                return False  # rejects 0 just like EMEET SmartCam C60E 4K
            self.props[prop] = value
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 1280.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 720.0
            if prop == cv2.CAP_PROP_FPS:
                return 30.0
            return self.props.get(prop, -1.0)

        def read(self):
            time.sleep(0.005)
            return True, np.full((720, 1280, 3), 120, dtype=np.uint8)

        def release(self):
            self.released = True

    cap = Uvc100Cap()
    cfg = PipelineConfig(device="cpu", use_fp16=True, ocr_enabled=False, live_ocr_enabled=False)
    model = FakeYolo([[("face", 0.95, (100, 100, 240, 240))]] * 500)
    sess = LiveSession(model, cfg, CameraSource.local(0, "EMEET SmartCam C60E 4K"), 1280, 720, 30.0, capture_factory=lambda _s: cap)
    try:
        assert sess.fixed_zoom_applied is True
        assert sess.camera_controls["zoom_value"] == 100.0
        deadline = time.perf_counter() + 4.0
        while time.perf_counter() < deadline and sess.stats["frames"] < 5:
            time.sleep(0.02)
        st = sess.status()
        assert st["state"] == "live"
        assert st["resolution"][:2] == (1280, 720)
        assert st["device"] == "cpu"
        assert st["cuda_active"] is False
        assert st["fp16_active"] is False
        assert st["detection_active"] is True
        assert st["ocr_active"] is False
        assert st["masking_mode"] == "Blur"
        assert st["capture_ms"] is not None and st["yolo_ms"] is not None and st["masking_ms"] is not None
        assert st["recording_active"] is False

        sess.set_redaction_method("Pixelate")
        assert sess.status()["masking_mode"] == "Pixelate"
    finally:
        sess.stop()
    assert cap.released is True


def test_live_ocr_gates_unnecessary_background_scans_while_keeping_cached_masks():
    class CountingLocalizer:
        min_height = 8
        detector_status = {"backend": "test", "state": "active"}

        def __init__(self) -> None:
            self.calls = 0

        def locate(self, image, offset=(0, 0)):
            self.calls += 1
            return [TextRegion((offset[0] + 20, offset[1] + 20, offset[0] + 220, offset[1] + 50), 1.0)]

    class MockOCR:
        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            return OCRResult(text="Email: ada@example.com", confidence=0.95, bbox=bbox)

    loc = CountingLocalizer()
    prov = SimpleNamespace(get=lambda: MockOCR(), localizer=loc)
    cfg = PipelineConfig(
        redaction_method="Solid Mask",
        ocr_enabled=True,
        live_ocr_enabled=True,
        live_ocr_full_frame_interval=10,
    )
    eng = FrameEngine(FakeYolo([[]] * 20), cfg, ocr_provider=prov, live=True)
    frame = np.full((240, 320, 3), 240, dtype=np.uint8)

    # Frame 1 runs full-frame fallback scan; frames 2..5 reuse cached sensitive box without re-running localizer
    for i in range(5):
        out = eng.process(frame.copy(), i, 30.0)
        assert out.text_redactions == 1
    assert loc.calls == 1
