# OCR

PrivARcy detects text lines across processed frames, reads each crop with
Microsoft's pretrained TrOCR models, and sends recognized text through the
existing PII rules and redaction pipeline. YOLO continues to detect its
configured object classes independently.

## Processing flow

```text
PaddleOCR text detection (OpenCV fallback)
    -> line crops with original-frame coordinates
    -> microsoft/trocr-base-printed and microsoft/trocr-base-handwritten
    -> PII rules -> existing redaction pipeline
```

Both TrOCR models are loaded once, reused across offline and live processing,
and choose CUDA when available with CPU fallback. When both results are
available, the higher-confidence reading is used. A matching PII rule triggers
automatic text redaction even when the OCR confidence is low; confidence is
not the sensitivity classifier.

When PaddleOCR supplies a high-confidence line reading with no PII-rule match,
PrivARcy skips TrOCR for that line to save CPU time. PII-shaped PaddleOCR
readings are redacted directly even if the per-frame TrOCR budget is exhausted;
otherwise they also proceed to TrOCR. High-confidence non-PII readings are not
cached, so changing text at the same screen location is checked again on the
next frame.

Recorded video limits new TrOCR reads to
`PipelineConfig.ocr_max_new_lines_per_frame` (default: 4) per frame, while
cached lines are reused on subsequent frames. Still images read every detected
line in one pass. This bounds per-frame CPU work without reducing image
coverage.

PaddleOCR is the primary line detector where its runtime is supported. If it
cannot be installed or initialized, the existing OpenCV line localizer runs as
a fallback. The fallback can miss handwriting and low-contrast text.

## Installation and downloads

```powershell
.\scripts\setup.ps1 -WithOcr
.\scripts\run.ps1 -Ocr
```

On Windows, the `-WithOcr` setup creates the side-by-side `.venv-ocr` with
Python 3.12, leaving the default `.venv` untouched. PaddleOCR/PaddlePaddle are
installed only on Python versions before 3.13. Python 3.13 can still run the
application, but its OCR detector uses the clearly reported OpenCV fallback
unless a compatible Paddle runtime is installed. The extra includes
`transformers`, `torch<2.7` on Windows, Pillow, PaddleOCR, and PaddlePaddle;
NumPy is kept below 2 for the PaddlePaddle 2.x runtime. TrOCR checkpoints and PaddleOCR
detector weights download and cache automatically the first time OCR is used;
initial use requires network access and sufficient disk space. No fine-tuning
is performed.

Settings distinguishes an initialized PaddleOCR detector from an uninitialized
detector and from an active OpenCV fallback. Video-job summaries also report
the number of frames sent to OCR, lines found/read, PII matches, text
redactions, and OCR errors without logging recognized text.

## API

```python
from privarcy.ocr import TrOCRPairEngine

engine = TrOCRPairEngine()
result = engine.read_region(frame, bbox=(120, 55, 310, 90), frame_id="frame-42")
print(result.text, result.confidence, result.recognition_type, result.bbox)
```

`bbox` is in the original frame's coordinates. Invalid or fully out-of-frame
boxes raise `OCRError`; `read_regions()` skips an individual invalid region
and continues processing the rest of the batch.

The backend exposes `process_image(image)` and
`process_image_file(input_path, output_path)` for offline images. Offline videos
and live camera sessions use the same `FrameEngine` redaction stages.

## Validation

Unit tests inject small fake model loaders and verify crop handling, model
selection, original-coordinate mapping, OCR-to-PII redaction, and error
handling without downloading the model checkpoints. Real model inference
requires a separate smoke test with network access and sufficient compute.
