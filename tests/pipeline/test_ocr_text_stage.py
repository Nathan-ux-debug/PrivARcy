"""OCR localisation tests.

REAL: the text localiser (OpenCV) and coordinate mapping.
MOCK: the TrOCR recogniser (transformers is not available in CI) - it returns
scripted text for the line whose position it is asked to read, which lets us
prove that localised boxes land on the right pixels of the ORIGINAL frame.
"""
from types import SimpleNamespace

import cv2
import numpy as np

from privarcy.ocr.localizer import TextLocalizer, TextRegion
from privarcy.ocr.models import OCRResult
from privarcy.pipeline.config import PipelineConfig
from privarcy.pipeline.frame_engine import FrameEngine
from privarcy.pipeline.job_runner import JobRunner
from privarcy.pipeline.text_stage import TextRedactionStage
from privarcy.pipeline.video_pipeline import VideoPipeline
from privarcy.services.backend import BackendService
from privarcy.storage import StorageManager
from tests.support.fakes import FakeYolo

DOC_ORIGIN = (200, 150)          # document is NOT at (0,0): proves crop offsets are handled
LINES = [  # (text, y-baseline relative to doc, sensitive?)
    ("Name: John Smith", 60, True),
    ("Weather report for the week", 120, False),
    ("Account Number: 1234 5678 9012", 180, True),
]


def make_frame():
    frame = np.full((520, 900, 3), 90, np.uint8)
    x0, y0 = DOC_ORIGIN
    cv2.rectangle(frame, (x0, y0), (x0 + 520, y0 + 260), (245, 245, 245), -1)
    for text, y, _ in LINES:
        cv2.putText(frame, text, (x0 + 24, y0 + y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    return frame


def truth_boxes():
    x0, y0 = DOC_ORIGIN
    out = []
    for text, y, sens in LINES:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        out.append(((x0 + 24, y0 + y - h, x0 + 24 + w, y0 + y + 6), sens, text))
    return out


def iou(a, b):
    from privarcy.pipeline.config import box_iou
    return box_iou(a, b)


class ScriptedOCR:
    """MOCK recogniser: identifies the line by the centre of the box it is asked to read."""
    def __init__(self):
        self.reads = 0

    def read_region(self, frame, bbox, frame_id=None, source_class=None):
        self.reads += 1
        cy = (bbox[1] + bbox[3]) / 2
        for box, _sens, text in truth_boxes():
            if box[1] - 8 <= cy <= box[3] + 8:
                return OCRResult(text=text, confidence=0.93, bbox=bbox)
        return OCRResult(text="", confidence=0.1, bbox=bbox)


class Provider:
    def __init__(self, engine): self.engine = engine
    def get(self): return self.engine
    def status(self): return {"available": True, "loaded": True, "model": "mock", "reason": ""}


def test_localiser_finds_each_text_line_in_original_coordinates():
    frame = make_frame()
    x0, y0 = DOC_ORIGIN
    crop = frame[y0:y0 + 260, x0:x0 + 520]
    regions = TextLocalizer().locate(crop, offset=(x0, y0))
    for box, _s, text in truth_boxes():
        best = max((iou(box, r.bbox) for r in regions), default=0)
        assert best > 0.5, f"line not localised: {text!r} (best IoU {best:.2f})"


def test_localiser_finds_text_inside_bordered_card_or_form():
    frame = np.full((300, 600, 3), 240, np.uint8)
    cv2.rectangle(frame, (40, 40), (560, 260), (255, 255, 255), -1)
    cv2.rectangle(frame, (40, 40), (560, 260), (20, 20, 20), 2)
    cv2.putText(frame, "Email: ada@example.com", (70, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 15, 15), 2, cv2.LINE_AA)
    regions = TextLocalizer(use_paddle=False).locate(frame)
    assert any(r.bbox[0] >= 55 and r.bbox[2] <= 550 and r.bbox[1] >= 100 and r.bbox[3] <= 165 for r in regions)


def test_localiser_empty_and_blank_inputs():
    assert TextLocalizer().locate(np.zeros((0, 0, 3), np.uint8)) == []
    assert TextLocalizer().locate(np.full((100, 200, 3), 128, np.uint8)) == []


def test_paddle_detector_boxes_keep_original_frame_offsets():
    class FakePaddle:
        def ocr(self, image, det, rec, cls):
            return [[[
                [[2, 3], [20, 3], [20, 12], [2, 12]],
                ("name: Jane Doe", 0.99),
            ]]]

    localizer = TextLocalizer()
    localizer._paddle = FakePaddle()
    localizer._paddle_attempted = True
    regions = localizer.locate(np.zeros((40, 60, 3), np.uint8), offset=(100, 50))
    assert [region.bbox for region in regions] == [(102, 53, 120, 62)]
    assert regions[0].recognized_text == "name: Jane Doe"
    assert regions[0].recognition_confidence == 0.99


def test_paddle_fast_path_detects_new_pii_at_a_previously_harmless_box():
    class ChangingLocalizer:
        min_height = 8

        def __init__(self):
            self.texts = iter([
                ("Document title", 0.999),
                ("Document title", 0.5),
                ("Email: alice@example.test", 0.999),
            ])

        def locate(self, image, offset=(0, 0)):
            text, confidence = next(self.texts)
            return [TextRegion((10, 10, 110, 24), 1.0, text, confidence)]

    class CountingOCR:
        def __init__(self):
            self.reads = 0

        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            self.reads += 1
            return OCRResult(text="no sensitive value", confidence=0.99, bbox=bbox)

    ocr = CountingOCR()
    stage = TextRedactionStage(
        Provider(ocr),
        PipelineConfig(ocr_max_new_lines_per_frame=1),
        localizer=ChangingLocalizer(),
    )
    frame = np.zeros((80, 200, 3), np.uint8)
    region = (0, 0, 200, 80)

    assert stage.process(frame, region, "document", 1, "frame-1") == []
    assert stage.process(frame, region, "document", 2, "frame-2") == []
    assert ocr.reads == 1
    stage.config.ocr_max_new_lines_per_frame = 0
    findings = stage.process(frame, region, "document", 3, "frame-3")

    assert ocr.reads == 1
    assert len(findings) == 1
    assert findings[0].patterns == ["email"]
    assert findings[0].bbox == (8, 8, 112, 26)


def test_sensitive_lines_redacted_harmless_line_untouched_and_no_text_stored(tmp_path):
    frame = make_frame()
    x0, y0 = DOC_ORIGIN
    doc = (x0, y0, x0 + 520, y0 + 260)
    cfg = PipelineConfig(redaction_method="Solid Mask", box_padding={}, hold_missed_detections=False)
    ocr = ScriptedOCR()
    eng = FrameEngine(FakeYolo([[("document", 0.9, doc)], [("document", 0.9, doc)]]), cfg, ocr_provider=Provider(ocr))
    out = eng.process(frame.copy(), 1, 30.0)

    for box, sens, text in truth_boxes():
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        region = out.frame[box[1] + 4:box[3] - 4, box[0] + 4:box[2] - 4]
        if sens:
            assert (region == 0).mean() > 0.9, f"sensitive line not covered: {text!r}"
        else:
            assert np.array_equal(region, frame[box[1] + 4:box[3] - 4, box[0] + 4:box[2] - 4]), "harmless line altered"
    assert out.text_redactions == 2
    # the whole document region is NOT blanked
    assert np.array_equal(out.frame[y0 + 240:y0 + 255, x0 + 5:x0 + 500], frame[y0 + 240:y0 + 255, x0 + 5:x0 + 500])

    # no recognised text is persisted in any record
    blob = repr(eng.records)
    assert "John" not in blob and "1234" not in blob
    assert any(r.get("ocr_patterns") for r in eng.records)

    # second frame: cached lines -> no new OCR calls but still redacted
    reads = ocr.reads
    out2 = eng.process(frame.copy(), 2, 30.0)
    assert ocr.reads == reads and out2.text_redactions == 2


def test_full_frame_ocr_redacts_low_confidence_pii_without_yolo_regions():
    class LowConfidenceOCR(ScriptedOCR):
        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            result = super().read_region(frame, bbox, frame_id, source_class)
            result.confidence = 0.1
            return result

    frame = make_frame()
    eng = FrameEngine(
        FakeYolo([[]]),
        PipelineConfig(redaction_method="Solid Mask", box_padding={}, hold_missed_detections=False),
        ocr_provider=Provider(LowConfidenceOCR()),
    )
    out = eng.process(frame.copy(), 1, 30.0)

    assert out.text_redactions == 2
    assert all(record["status"] == "auto_redacted" for record in out.records)
    ocr_summary = eng.summary()["ocr"]
    assert ocr_summary["frames_sent_to_ocr"] == 1
    assert ocr_summary["lines_attempted"] >= 3
    assert ocr_summary["pii_matches"] >= 2
    assert ocr_summary["text_redactions"] == 2
    for box, sensitive, _text in truth_boxes():
        if sensitive:
            assert (out.frame[box[1] + 4:box[3] - 4, box[0] + 4:box[2] - 4] == 0).mean() > 0.9


def test_offline_image_file_uses_the_same_ocr_redaction_pipeline(tmp_path):
    service = object.__new__(BackendService)
    service.pipeline = SimpleNamespace(model=FakeYolo([[]]))
    service.config = PipelineConfig(redaction_method="Solid Mask", box_padding={})
    service.ocr_provider = Provider(ScriptedOCR())
    source = tmp_path / "source.png"
    destination = tmp_path / "output" / "redacted.png"
    cv2.imwrite(str(source), make_frame())

    assert service.process_image_file(source, destination) == destination
    redacted = cv2.imread(str(destination))
    for box, sensitive, _text in truth_boxes():
        if sensitive:
            assert (redacted[box[1] + 4:box[3] - 4, box[0] + 4:box[2] - 4] == 0).mean() > 0.9


def test_offline_image_reads_all_lines_past_live_frame_budget():
    class SensitiveOCR:
        def __init__(self):
            self.reads = 0

        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            self.reads += 1
            return OCRResult(
                text="Account Number: 12345678", confidence=0.4, bbox=bbox,
                frame_id=frame_id, source_class=source_class,
            )

    image = np.full((640, 900, 3), 245, np.uint8)
    for index in range(8):
        cv2.putText(image, f"Document line {index}", (20, 50 + index * 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    ocr = SensitiveOCR()
    service = object.__new__(BackendService)
    service.pipeline = SimpleNamespace(model=FakeYolo([[]]))
    service.config = PipelineConfig(redaction_method="Solid Mask", box_padding={})
    service.ocr_provider = Provider(ocr)

    output = service.process_image(image)

    assert output.text_redactions >= 6
    assert ocr.reads >= 6


def test_offline_video_applies_ocr_redactions_to_output_frames(tmp_path, caplog):
    class SensitiveOCR:
        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            return OCRResult(
                text="Account Number: 12345678", confidence=0.4, bbox=bbox,
                frame_id=frame_id, source_class=source_class,
            )

    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 2, (480, 240))
    for _ in range(2):
        frame = np.full((240, 480, 3), 245, np.uint8)
        cv2.putText(frame, "Account Number: 12345678", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
        writer.write(frame)
    writer.release()

    config = PipelineConfig(redaction_method="Solid Mask", box_padding={}, ocr_max_new_lines_per_frame=8)
    caplog.set_level("INFO", logger="privarcy.pipeline.video_pipeline")
    pipeline = VideoPipeline(
        model=FakeYolo([[]]), config=config, ocr_provider=Provider(SensitiveOCR()),
    )
    result = JobRunner(pipeline, StorageManager(tmp_path / "data")).run(source, config=config)
    capture = cv2.VideoCapture(str(result.output_path))
    ok, output_frame = capture.read()
    capture.release()

    assert result.frames == 2 and ok
    assert output_frame[105:121, 22:338].mean() < 15
    ocr_summary = result.summary["ocr"]
    assert ocr_summary["frames_sent_to_ocr"] == 2
    assert ocr_summary["pii_matches"] >= 1
    assert ocr_summary["text_redactions"] == 2
    assert ocr_summary["text_detector"]["state"] in {"active", "fallback"}
    assert caplog.text.count("OCR completed for source.mp4:") == 1
    assert "frames_sent_to_ocr=2" in caplog.text
    assert "12345678" not in caplog.text


def test_offline_video_respects_new_line_budget_per_frame(tmp_path):
    class FixedLocalizer:
        min_height = 8
        detector_status = {"backend": "test", "state": "active"}

        def locate(self, image, offset=(0, 0)):
            return [
                TextRegion((10, 10, 110, 24), 1.0),
                TextRegion((10, 40, 120, 54), 1.0),
                TextRegion((10, 70, 100, 84), 1.0),
            ]

    class CountingOCR:
        def __init__(self):
            self.reads = 0

        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            self.reads += 1
            return OCRResult(text="Harmless text", confidence=0.9, bbox=bbox)

    source = tmp_path / "budget-source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 2, (320, 140))
    frame = np.full((140, 320, 3), 245, np.uint8)
    for _ in range(2):
        writer.write(frame)
    writer.release()

    ocr = CountingOCR()
    provider = Provider(ocr)
    provider.localizer = FixedLocalizer()
    config = PipelineConfig(ocr_max_new_lines_per_frame=1)
    pipeline = VideoPipeline(model=FakeYolo([[]]), config=config, ocr_provider=provider)

    result = pipeline.process_video(source, tmp_path / "budget-output.mp4", config=config)

    assert ocr.reads == 2
    assert result["summary"]["ocr"]["lines_attempted"] == 2
    assert result["summary"]["ocr"]["lines_deferred"] >= 3


def test_ocr_unavailable_pipeline_keeps_working():
    class Off(Provider):
        def get(self): return None
        def status(self): return {"available": False, "loaded": False, "model": "x", "reason": "no transformers"}
    eng = FrameEngine(FakeYolo([[("credit_card", 0.9, (10, 10, 90, 60))]]), PipelineConfig(), ocr_provider=Off(None))
    out = eng.process(make_frame(), 1, 30.0)
    assert out.redactions == 1 and eng.summary()["ocr"]["available"] is False


def test_screen_policy_ocr_only_redacts_text_not_whole_screen():
    frame = make_frame()
    x0, y0 = DOC_ORIGIN
    scr = (x0, y0, x0 + 520, y0 + 260)
    cfg = PipelineConfig(redaction_method="Solid Mask", box_padding={}, screen_policy="ocr_only")
    eng = FrameEngine(FakeYolo([[("screen", 0.95, scr)]]), cfg, ocr_provider=Provider(ScriptedOCR()))
    out = eng.process(frame.copy(), 1, 30.0)
    assert out.text_redactions == 2 and not (out.frame[y0 + 10:y0 + 250, x0 + 10:x0 + 510] == 0).all()


def test_screen_policy_falls_back_to_redact_all_when_ocr_missing():
    class Off(Provider):
        def get(self): return None
        def status(self): return {"available": False}
    cfg = PipelineConfig(redaction_method="Solid Mask", box_padding={}, screen_policy="ocr_only")
    eng = FrameEngine(FakeYolo([[("screen", 0.95, (10, 10, 100, 80))]]), cfg, ocr_provider=Off(None))
    out = eng.process(make_frame(), 1, 30.0)
    assert out.redactions == 1


def test_pass_through_cache_invalidates_when_box_pixels_change():
    class FixedBoxLocalizer:
        min_height = 8

        def locate(self, image, offset=(0, 0)):
            return [TextRegion((20, 20, 260, 56), 1.0)]

    class DynamicOCR:
        def __init__(self):
            self.reads = 0

        def read_region(self, frame, bbox, frame_id=None, source_class=None):
            self.reads += 1
            text = "Hello world" if self.reads == 1 else "SSN: 123-45-6789"
            return OCRResult(text=text, confidence=0.95, bbox=bbox)

    ocr = DynamicOCR()
    stage = TextRedactionStage(Provider(ocr), PipelineConfig(), localizer=FixedBoxLocalizer())
    frame1 = np.full((100, 300, 3), 245, np.uint8)
    cv2.putText(frame1, "Hello world", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    frame2 = np.full((100, 300, 3), 245, np.uint8)
    cv2.putText(frame2, "SSN: 123-45-6789", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)

    assert stage.process(frame1, (0, 0, 300, 100), "text", 1, "f1") == []
    assert ocr.reads == 1
    # Identical frame hits cache
    assert stage.process(frame1, (0, 0, 300, 100), "text", 2, "f2") == []
    assert ocr.reads == 1
    # Changed text pixels invalidate PASS_THROUGH cache and redact the new PII
    findings = stage.process(frame2, (0, 0, 300, 100), "text", 3, "f3")
    assert ocr.reads == 2
    assert len(findings) == 1 and "ssn" in findings[0].patterns
