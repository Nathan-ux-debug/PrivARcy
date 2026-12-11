# PrivARcy

Local-first privacy redaction for **images**, **recorded video** and **live cameras**. It detects faces, ID cards, payment cards, screens,
license plates and (optionally) sensitive text, and blurs them. Everything runs on your computer; nothing is uploaded.

## What you can do

| Area | What it does |
|---|---|
| **Offline** (Video Processing) | Opening a video starts face scanning automatically while the preview plays; pause playback without interrupting the scan. |
| **Offline images** | `BackendService.process_image_file(input_path, output_path)` uses the same YOLO, OCR, and redaction pipeline for still images. |
| **Auto Blur** | Chips for the detector's classes (Face, ID card, Payment card, Screen, License plate, Sensitive text/OCR). Toggle a chip and the preview updates immediately. |
| **Face choices** | **Auto** (blur everyone unless you keep a person visible) or **Selected only**. People are tracked, so a choice holds for the whole video. See [docs/FACE_MODES.md](docs/FACE_MODES.md). |
| **Manual Blur** | Draw rectangles, ellipses, brush strokes or lasso regions; hold the right mouse button and drag to move a region. The numbered drawings list scrolls, and clicking a region selects its entry. |
| **Interface feedback** | Turn button-hover and click sounds on or off independently in Settings. |
| **Live Camera** | Built-in/USB cameras, QR-paired Android/iPhone phone cameras, phone camera apps and network cameras (RTSP / HTTP). Redacted live video is saved when you stop the session. See [docs/CAMERAS.md](docs/CAMERAS.md). |
| **Review Queue / Correction Log** | Uncertain detections (50-80 %) wait for you; bulk confirmation applies redactions in a single pass per video. Every decision is searchable, editable, deletable, and exportable to CSV in the Correction Log. |

## Install and run

Windows (PowerShell):

```powershell
.\scripts\setup.ps1 -WithOcr
# installs OCR; omit -WithOcr for the base-only environment
# copy your trained detector to models\best.pt

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\scripts\run.ps1
```

macOS / Linux: `./scripts/setup.sh && ./scripts/run.sh`.
On Windows, `-WithOcr` creates a separate Python 3.12 environment with
PaddleOCR/PaddlePaddle and the two pretrained TrOCR models, leaving `.venv`
unchanged. When `.venv-ocr` exists, `.\scripts\run.ps1` automatically uses it;
`.\scripts\run.ps1 -Ocr` explicitly selects it. `.\scripts\setup.ps1` without
`-WithOcr` installs only the base application dependencies;
on Python 3.13 the OCR detector reports and uses the OpenCV fallback because
the configured PaddleOCR 2.x packages do not support that runtime. TrOCR model
weights and PaddleOCR detector weights download on first use. See
[OCR setup details](src/privarcy/ocr/README.md).

Run the tests: `.\scripts\test.ps1` (or `python -m pytest`). See [docs/TESTING.md](docs/TESTING.md).

## Project layout

```
privarcy/
├── pyproject.toml            packaging, dependencies, pytest + ruff config
├── src/privarcy/             the application package (src layout)
│   ├── app/                  PyQt5 interface: shell, pages, canvas, hover menus, theme
│   ├── services/backend.py   BackendService: the one facade the UI calls
│   ├── pipeline/             FrameEngine, video pipeline, live session, preview, magic blur, edit plan
│   ├── faces/                detectors, identities (FaceBook), face policy, video scanner
│   ├── capture/              camera sources, URL validation, discovery and connection probe
│   │   └── phone_pairing/    local HTTPS/WebRTC service, browser fallback, and QR dialog
│   ├── detection/            YOLO wrapper
│   ├── decision/  redaction/  ocr/  rules/  storage/
│   └── mlops/                dataset / active-learning / labelling tools (not used by the app)
├── tests/                    unit, integration and UI tests; phone pairing is grouped in tests/phone_pairing/
├── mobile/privarcy_companion/ native Flutter app for Android and iOS
├── models/                   trained weights (git-ignored)
├── data/                     everything the app creates: outputs, jobs, databases (git-ignored)
├── docs/  scripts/
```

Data and model locations: `PRIVARCY_HOME` (data) and `PRIVARCY_MODELS` (weights) override the defaults.
Set separate offline and real-time detector weight paths in **Settings → Models & Engines**. `best.pt` is the offline
default; `best1.pt` is the real-time default when present, otherwise the real-time path falls back to `best.pt`. The app
starts without loading detector weights; each model is loaded in the background when its workflow first needs it.

## Honest limits

* The YOLO model has six classes (`id_card`, `document`, `screen`, `face`, `credit_card`, `license_plate`). It cannot detect
  "head", "full body" or "vehicle", so those are not offered.
* Telling people apart uses ArcFace (`DeepFaceEmbedder` via InsightFace) when installed, with a calibrated HOG fallback (`FaceEmbedder`). Someone who leaves and returns under HOG may be listed twice. The design is safe-by-default: an unrecognised face is blurred in Auto mode. Details in [docs/FACE_MODES.md](docs/FACE_MODES.md).
* Manual Blur covers arbitrary objects or regions outside the detector's six classes (rectangles, ellipses, brush strokes, and lasso shapes with per-region time ranges).
* Camera support depends on the camera: USB/built-in via the OS, traditional phone/network cameras via RTSP or HTTP/MJPEG, and Android/iPhone phone cameras via the native PrivARcy Companion app and local WebRTC. The existing browser pairing page remains available as a fallback. The companion app pins the local CA fingerprint encoded in the scanned QR code; users do not install a certificate manually. There is no automatic network-camera discovery (ONVIF).
* Closing the desktop QR popup only hides it; the phone stream and redaction session continue. Use **Disconnect Phone** or **Stop** to end the session.
* OCR scans text across each processed frame using PaddleOCR when installed, with an OpenCV fallback. It runs both `microsoft/trocr-base-printed` and `microsoft/trocr-base-handwritten` on each detected line and selects the higher-confidence reading. PII rules, not OCR confidence alone, trigger automatic text redaction. The OpenCV fallback is less reliable for handwriting and low-contrast text.
* See [docs/STATUS.md](docs/STATUS.md) for what has and has not been verified, and on what.
