# Changelog

## 2.1.0 (Unreleased)
**Privacy & Reliability Fixes**
* Fixed OCR `PASS_THROUGH` cache poisoning when text pixels change inside the same screen region under OpenCV fallback.
* Restored safe per-embedder face-matching thresholds (`0.95 / 0.85` for HOG fallback, `0.55 / 0.40` for ArcFace) and wired `AutoFaceEmbedder` (lazy ArcFace via InsightFace with CUDA/CPU support and automatic HOG fallback) into `BackendService`.
* Capped in-memory `FrameEngine.records` in live sessions to eliminate unbounded RAM growth over long streams.
* Added thread-safe locking (`RLock`), SQLite WAL mode + `busy_timeout`, and clean `close()` on shutdown for `CorrectionLogDB`.
* Hardened Qt worker lifecycles and `shutdown()` cleanup in `VideoPage`, `LivePage`, and `ReviewPage`; added reusable video preview capture for faster scrubbing.
* Prevented silent output file overwrites in `JobRunner` and made `StorageManager.save_review_items()` atomic with mtime-optimized `list_jobs()`.
* Aligned `PreviewEngine` with `screen_policy == "ocr_only"`.

**Real-Time Camera, Privacy Masking & Temporal Tracking**
* Switched local Windows camera capture (`open_capture` & `discover_local_cameras`) to Media Foundation (`CAP_MSMF` with `OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS=0` and `CAP_DSHOW` fallback), MJPG-first 1280×720 negotiation, and `CAP_PROP_BUFFERSIZE=1`, delivering up to 30 FPS sensor capture (16–20 FPS in low-light auto-exposure, ~61 FPS GPU processing headroom) vs ~8–12 FPS under DirectShow.
* Added UVC 1.5 fixed-zoom support (`CAP_PROP_ZOOM=100` wide-angle lock for cameras such as EMEET SmartCam C60E 4K alongside 0-based cameras), pan/tilt neutralization where exposed, and honest `camera_controls` reporting.
* Upgraded privacy masking (`redact_ops.py` & `redactor.py`): fast Snap-Camera-style pyramid Gaussian blur with rounded inner-rim feathering (nearly 2× faster with zero exterior spill), temporally stable `INTER_AREA` pixelation with guaranteed coarse block density, and gap-free clamped solid masking.
* Upgraded `FrameEngine` temporal tracking with stable `track_id`s, smoothed velocity estimation, conservative motion-predicted re-association (same-class + area-ratio guarded), and damped bounded held-mask projection during brief detection interruptions with strict expiry after `track_max_gap`.
* Added region-gated live OCR (defaulting `live_ocr_enabled=False` for 30 FPS camera speed, and gating live OCR to text-bearing YOLO regions or periodic cached fallback when enabled) plus live `Blur / Pixelate / Solid Mask` switching and real backend-driven `Live system status` telemetry in `LivePage`.

**AI Model & Pipeline Optimizations**
* Enabled full NVIDIA CUDA 13.0 / RTX 5060 (Blackwell `sm_120`) GPU acceleration with automatic device selection, Ultralytics 8.4+ `quantize="fp16"` (with legacy `half=True` fallback), vectorized YOLO26 box extraction in `FrameEngine._detect()` and `YOLODetector`, graceful CUDA OOM cache-clearing CPU fallback, and preserved explicit CPU fallback (`device="cpu"`).
* Added CUDA FP16 inference (`model.half()`), `cudnn.benchmark`, `non_blocking=True` transfers, EOS/PAD-masked confidence scoring in mini-batch GPU inference (`TrOCREngine.read_regions` and two-stage printed→handwritten `TrOCRPairEngine.read_regions`), configurable `PipelineConfig.ocr_batch_size` (default `8`), batched uncached OCR integration in `TextRedactionStage.process()` preserving exact cache behavior and bounding-box order, CUDA cache release helper, and graceful OOM CPU FP32 fallback.
* Prioritized OCR lines inside YOLO-detected `document`, `screen`, `id_card`, `credit_card`, and `license_plate` boxes; switched OpenCV classical localizer from `RETR_EXTERNAL` to `RETR_LIST` with inner-contour deduplication so text inside bordered cards, documents, forms, and screens is reliably detected; added crop padding/upscaling, offline `local_files_only=True` TrOCR cache loading, fast printed-TrOCR cascade (`>= 0.96`), fixed logit softmax confidence scoring, and made PaddleOCR resilient to transient per-frame errors.
* Expanded rule-based PII detection (`rules.py`) for Philippine/international phone numbers, national ID formats (SSS/PhilSys/TIN), IBANs, and API secret tokens, plus Luhn validation for ungrouped digit runs.
* Added single-pass batch review redaction (`apply_review_redactions_batch`) honoring `redaction_strength`, and optional `ffmpeg` audio preservation for offline MP4 outputs.

**Application, Windows DPI & Tooling**
* Added Windows fractional DPI `PassThrough` scaling (`QApplication.setHighDpiScaleFactorRoundingPolicy`) and responsive wrapping/sizing across Dashboard, Video Processing, Live Camera, Review Queue, History & Outputs, Settings, and `Banner` so all 7 pages render without horizontal overflow from 1100×700 through 1920×1040.
* Fixed Windows PyQt5 + CUDA PyTorch `c10.dll` (`WinError 1114`) load-order crashes by pre-importing `torch` in `privarcy.app.__init__` and `tests/conftest.py`; eliminated `QThread` lifetime access violations via `_ManagedThread` (`deleteLater()` after thread exit), animation teardown guards in `fx.py`, and serialized OpenCV `VideoCapture` access (`CAPTURE_LOCK`).
* Added Correction Log CRUD (search, decision/class filters, edit note, delete selected, CSV export).
* Shortened splash hold to 1.8 s with click-to-skip and `PRIVARCY_SKIP_SPLASH=1`; fixed Dashboard lazy-model status dots; skipped redundant frame copies in `LivePage._tick()`.
* Fixed stale imports in `redaction/cli.py` and `detection/cli.py`, synced `requirements.txt`, and updated `scripts/test.ps1` to auto-select `.venv-ocr`.

## 2.0.0
**Restructure**
* Single installable package `privarcy` in a `src/` layout (was separate `Backend/` and `Frontend/` folders with path hacks).
* Runtime data moved out of the code tree into one data folder (`data/` or `PRIVARCY_HOME`); models in `models/`.
* Tests moved to `tests/` mirroring the package; `pyproject.toml` replaces ad-hoc setup text.

**Face selection**
* New three-mode face policy (Auto / Selected only / Every face) with per-person tracking, shared by recorded video, live camera and the editor preview.
* One quick scan lists the distinct people in a video; choices persist for the whole video.

**Editor**
* Auto Blur class chips, Manual Blur (regions with time range) and Magic Blur (click an object, follows it) with an instant preview that never re-runs the model.
* Blur strength setting.

**Cameras**
* Camera sources: built-in/USB, phone stream apps, RTSP/HTTP network cameras, with URL validation, credentials kept out of URLs/logs, connection test and timeouts.
* Live session rewritten: capture and inference on separate threads, newest-frame-wins (dropped frames counted), automatic reconnect for streams, fail-closed black frames on model errors.

**Interface**
* Bigger sidebar with icons, status pill, collapse, and hover menus (App Settings, profile).
* Dashboard offers Offline / Realtime.

**Removed**
* Face Registry (consent enrolment), its database, page and API, the registered-face policy, and the unused FastAPI data-store API.
