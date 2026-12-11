# PrivARcy - Portfolio Project Overview

## Project at a glance

**Project:** PrivARcy
**Type:** Local-first computer-vision privacy tool
**Primary application:** Python desktop app for Windows, macOS, and Linux
**Companion:** Flutter app for Android and iOS camera streaming
**Audience:** People who need to redact sensitive content from videos or camera feeds without sending footage to a cloud service.

### Short introduction

PrivARcy is a local-first privacy-redaction application for recorded video and live camera feeds. It detects faces and selected sensitive objects, optionally finds personal information in visible text, and produces redacted video locally. Users can inspect a live preview, choose how faces are treated, draw manual regions, and review uncertain detections before finalizing their output.

### Detailed project description

The desktop application combines a PyQt5 editing workspace with a shared computer-vision pipeline. A user can select a video, scrub through frames, configure automatic redaction, and add time-bounded manual masks before processing a separate redacted copy. A review queue routes medium-confidence detections to a human instead of silently treating them as certain.

The same frame engine powers live sessions from built-in/USB cameras, network streams, and a paired phone. A native Flutter companion can securely send a phone camera stream to the desktop over a local network. Processing, previews, recordings, job metadata, and review data are designed to stay on the user's computer; the companion link is also local-network based.

The central engineering idea is a single redaction decision path shared across recorded video, live video, and editor previews. That keeps the preview close to the eventual output while allowing camera capture, video I/O, UI, and pixel-processing logic to remain separate.

## Purpose and users

### Problem it addresses

Faces, ID/payment cards, screens, license plates, and sensitive text can appear incidentally in footage. Manually finding every occurrence across a long recording is tedious, and uploading private footage to a remote service may be unacceptable. PrivARcy automates candidate detection and redaction while preserving local review and manual correction.

### Background and objectives

The supplied project materials describe the product problem and local-first design, but do not include a creator-origin story; this overview does not invent one. The implementation's objectives are to keep media processing on the user's computer, make redactions reviewable and correctable, and support both recorded-video and live-camera workflows through shared processing logic.

### Intended users

- Individuals, creators, and small teams preparing footage for sharing.
- Users who want to redact locally rather than upload source video to a hosted service.
- Users who need live camera masking or want to use a phone as a camera input.
- Reviewers who want to confirm uncertain detections and retain a correction history.

### User experience and key capabilities

1. **Recorded video:** Open or drag in a supported video, inspect its metadata, preview frames, choose redaction options, and process to a new output file.
2. **Automatic redaction:** Toggle detected classes and select blur, pixelation, or a solid mask. The documented detector classes are face, ID card, document, screen, payment card, and license plate; `document` is an OCR region and is not redacted as a whole by default.
3. **Face choices:** Choose Auto (blur people except those kept visible), Selected only, or Every face. Face choices are tracked through a video, subject to the limitations of the HOG-based identity matcher.
4. **Manual redaction:** Draw rectangles, ellipses, brush strokes, or lasso shapes over a frame. Each region can have a time range and be managed in the editor.
5. **Uncertain detections:** Review medium-confidence candidates, confirm redaction or reject a false positive, and inspect decisions in the correction log.
6. **Live camera:** Select a local camera, phone, or supported network stream; test a connection; view redacted frames and session metrics; and save a redacted recording when the session stops.
7. **Local history and settings:** View job results, outputs, storage, model status, OCR status, and configurable redaction settings.

**Backend-only capability:** `BackendService.process_image_file()` can process an individual image using the shared pipeline. The current desktop navigation and editor are video-focused; the README describes image processing through the service API, not a dedicated image-editing screen.

## Application appearance and UI/UX

### Visual design

The desktop app is a PyQt5 workspace with a dark, collapsible left navigation sidebar and a bright off-white content area with subtle lavender surfaces and violet accents. Cards, pills, class chips, face tiles, preview canvases, and status indicators organize the workflows. The dashboard foregrounds two entry points: recorded-video processing and realtime camera use. The desktop design tokens and styling live in [`src/privarcy/app/theme.py`](src/privarcy/app/theme.py).

The companion app uses a matching violet brand palette, a dark gradient header, and Material 3 controls. Its job is intentionally narrower than the desktop app: pairing, camera selection, connection state, and streaming.

### Main screens

| Screen | Purpose |
|---|---|
| Dashboard | Start a video or live-camera workflow; see recent jobs, pipeline status, and pending-review count. |
| Video Processing | Preview and scrub a recording, choose automatic and face policies, add manual regions, choose redaction style, and run processing. |
| Live Camera | Choose and test a source, control the session, inspect redacted preview and performance counters, and manage phone pairings. |
| Review Queue | Inspect uncertain detections and confirm or reject them. |
| Correction Log | Browse past reviewer decisions. |
| History & Outputs | Review job manifests and generated outputs. |
| Settings | Configure redaction style, classes, face mode, camera and OCR options, storage, and model paths; global confidence bands are shown as fixed policy. Sections are jumped to from the settings menu. |
| Phone pairing dialog | Show a time-limited QR and pairing state, regenerate it, inspect connection details, or disconnect. |
| Browser pairing fallback | A local browser-based enrollment/trust page is packaged alongside the desktop service; it has certificate-verification steps distinct from the native companion flow. |
| Companion | On Android/iOS, scan a pairing QR or reconnect to a saved PC, then use the companion camera controls to start/stop streaming. |

### Interaction and workflow design

- Video input can be selected with a file picker or dropped on the dashboard.
- The video editor places the frame canvas and transport controls beside automatic/manual controls.
- Changing automatic options re-renders from cached frame detections instead of repeating inference for every toggle.
- In the face picker, users can click a tile or a face overlay to change its treatment.
- Manual tools are applied directly on the frame; undo, clear, per-region timing, and region deletion are available.
- Live camera capture/inference runs away from the UI thread. The UI periodically paints the newest redacted frame and shows metrics such as FPS, latency, inference time, dropped frames, and redactions.
- The phone flow uses QR enrollment, then can save a pairing for later local-network discovery and authenticated reconnection.

### Visuals worth capturing

No application screenshots were supplied. This analysis generated offscreen renders of the actual desktop splash and Dashboard widgets; it did not launch a normal desktop session or run video processing, live camera, or phone pairing. For additional captures, use clean sample footage with synthetic or consented subjects and non-realistic placeholder sensitive data; do not expose real personal information in portfolio material.

| Recommended image/demo | Caption or explanation |
|---|---|
| Dashboard at startup | "Two local workflows: redact a recording or protect a live camera feed." An empty-state render is available below; use a populated, verified workspace for the portfolio hero if possible. |
| Video editor with detected overlays and face tiles | "Inspect candidate redactions and choose which people remain visible." |
| Automatic controls and blur-style selector | "Choose classes and compare blur, pixelation, and solid masking." |
| Manual lasso/brush/ellipse over a sample frame, with its time range | "Add precise, time-bounded masks when automation is not enough." |
| Review Queue with one uncertain candidate | "Medium-confidence detections are surfaced for a human decision." |
| Before/after frame pair using synthetic sensitive content | "The processed output is a redacted copy; the source remains available." |
| Live Camera screen with status counters | "Live preview and recording use redacted frames; performance is visible during the session." |
| QR pairing on desktop beside the companion's camera screen | "Pair a phone locally and stream its camera into the desktop redaction pipeline." |
| Architecture/pipeline diagram | "Recorded and live inputs converge on one frame-processing engine." |

**Short video ideas (15-30 seconds):**

1. Load a short sample, scrub to a face/card, toggle a class, and show the cached preview updating.
2. Draw a lasso or ellipse, set its time range, scrub outside and inside the range, and process the clip.
3. Show a medium-confidence candidate entering review, confirm it, and display the output change.
4. Scan the pairing QR, start the phone camera, show the redacted desktop preview, then stop and open the saved recording.

## Architecture and internal logic

### Component responsibilities

- [`src/privarcy/app/`](src/privarcy/app/) contains the PyQt5 shell, navigation, pages, frame canvas, manual editor, theme, widgets, and worker wrappers.
- [`src/privarcy/services/backend.py`](src/privarcy/services/backend.py) is the UI-facing `BackendService` facade. It owns configuration, model loading, video/image jobs, previews, review decisions, storage, camera sessions, and pairing.
- [`src/privarcy/pipeline/`](src/privarcy/pipeline/) contains the shared `FrameEngine`, recorded-video pipeline, live session, preview engine, edit plan, and text stage.
- [`src/privarcy/detection/`](src/privarcy/detection/) adapts Ultralytics YOLO results into the application's detection model.
- [`src/privarcy/decision/`](src/privarcy/decision/) routes detections to automatic redaction, human review, or pass-through.
- [`src/privarcy/faces/`](src/privarcy/faces/) scans, tracks, identifies, and applies face policy.
- [`src/privarcy/ocr/`](src/privarcy/ocr/) localizes text, loads OCR providers, and recognizes text when optional OCR dependencies are available.
- [`src/privarcy/redaction/`](src/privarcy/redaction/) and pipeline redaction operations apply blur, pixelation, or solid masks.
- [`src/privarcy/capture/`](src/privarcy/capture/) handles local/stream camera sources and the desktop side of phone pairing.
- [`src/privarcy/storage/`](src/privarcy/storage/) manages job manifests, review artifacts, output paths, and the SQLite correction log.
- [`mobile/privarcy_companion/lib/`](mobile/privarcy_companion/lib/) is the Flutter companion, including QR parsing, secure saved pairings, local discovery, authentication, and WebRTC streaming.
- [`src/privarcy/mlops/`](src/privarcy/mlops/) provides dataset, frame-extraction, and active-learning utilities; these are supporting tools rather than the desktop app's primary user workflow.

### Architecture diagram

```mermaid
flowchart TD
    UI["PyQt5 pages and workers"] --> Facade["BackendService"]
    Facade --> Video["VideoPipeline / JobRunner"]
    Facade --> Live["LiveSession"]
    Facade --> Preview["PreviewEngine"]
    Video --> Engine["Shared FrameEngine"]
    Live --> Engine
    Preview --> Engine
    Engine --> Detector["YOLO detector"]
    Engine --> Face["Face scanner and policy"]
    Engine --> OCR["Text localization and OCR (optional)"]
    Engine --> Decision["Confidence and PII decisions"]
    Engine --> Redact["Redaction operations"]
    Video --> Storage["Local jobs, outputs, review data"]
    Facade --> Storage
    Storage --> Corrections["SQLite correction log and versioned rules"]
    Phone["Flutter companion"] -->|"local HTTPS/WSS signaling; WebRTC video"| Pairing["Phone pairing service"]
    Pairing --> Live
    Camera["USB / network camera"] --> Live
```

### Core data flow

The UI delegates processing to `BackendService`; pixel-processing code does not depend on Qt. `VideoPipeline`, `LiveSession`, and `PreviewEngine` share `FrameEngine` so detector output, thresholds, face policy, OCR findings, and redaction operations are handled consistently. Video and live components own their respective capture/write loops; the preview analyzes a frame and can render option changes from cached detections.

There is no conventional remote application server or hosted API in the main workflow. Persistent data is local: job manifests and review metadata are JSON, outputs are files, correction decisions are SQLite, and rule versions/audit entries are JSON. The phone pairing service is a local-network service, not a cloud relay.

## Processing pipelines

### Recorded video and editor preview

```mermaid
flowchart TD
    Select["Select video"] --> Probe["Validate file and probe metadata"]
    Probe --> Scan["Scan faces for the people picker"]
    Probe --> Preview["Read a frame for editor preview"]
    Preview --> Analyze["Analyze detections once"]
    Analyze --> Rerender["Re-render cached analysis as options change"]
    Scan --> Configure["Set class, face, and manual edit policy"]
    Rerender --> Configure
    Configure --> Run["Run JobRunner and VideoPipeline"]
    Run --> Frames["Decode each frame"]
    Frames --> Engine["FrameEngine"]
    Engine --> Decision["Detect, track/smooth, route confidence, apply face policy"]
    Decision --> OCR["Optional text localization, OCR, and PII rules"]
    OCR --> Edits["Apply time-active manual masks"]
    Edits --> Output["Redact and encode output video"]
    Output --> Review["Persist uncertain candidates for review"]
    Output --> Manifest["Save job result and summary"]
    Review --> Human["Confirm/reject; log decision"]
    Human --> Output
```

1. `BackendService.validate_video()` checks the path/extension and probes the file through OpenCV.
2. The editor reads frames for preview and runs a background face scan for its identity picker.
3. `PreviewEngine.analyze()` runs detection once for the selected frame; `render()` applies current options without a second model call.
4. `JobRunner` creates a job manifest, output path, and temporary review directory, then invokes `VideoPipeline`.
5. `VideoPipeline` decodes frames and calls `FrameEngine.process()` for each one. The engine resolves detector class names (not numeric class IDs), smooths/holds tracks, and evaluates configured thresholds.
6. A high-confidence detection is automatically redacted. A medium-confidence detection is queued for review; a low-confidence detection is counted but is not automatically redacted or reviewed by itself. Defaults are 0.80 and 0.50 respectively and can be configured.
7. Face detections use the selected face policy. OCR, when enabled and available, localizes text lines, recognizes them, checks project PII patterns, and returns matching regions for redaction or review.
8. Active manual regions are applied and the output is encoded. The output is stored separately from the source; job metadata and unresolved review data remain local.
9. A reviewer can confirm (redact the affected output frames) or reject (leave them visible). The decision is logged. Evidence can produce a rule proposal, but a proposal requires validation and explicit approval before becoming an active version.

### Live camera

```mermaid
sequenceDiagram
    participant U as User
    participant UI as PyQt5 Live Camera page
    participant S as BackendService
    participant C as Camera source
    participant L as LiveSession
    participant F as FrameEngine
    participant W as Video writer

    U->>UI: Select source and Start
    UI->>S: Probe/start camera
    S->>C: Open capture
    S->>L: Create session and shared processing engine
    loop Until stopped
        L->>C: Read newest frame (capture thread)
        L->>F: Process newest frame (processing thread)
        F-->>L: Redacted frame
        L-->>UI: Publish latest redacted frame and counters
        L->>W: Write redacted frame
    end
    U->>UI: Stop
    UI->>S: Stop session
    S->>W: Finalize recording
```

The live session uses a latest-frame slot instead of an unbounded queue; if processing falls behind, intermediate frames are dropped and counted. Processing failures are fail-closed: a failed frame is replaced with black, and repeated consecutive failures stop the session. The UI and recording receive redacted frames, not the raw capture frame.

Recording duration is kept aligned with elapsed session time even when inference is slower than capture: the writer fills time gaps with the latest redacted frame. This preserves playback duration without buffering a growing backlog of stale frames.

### Phone pairing and streaming

```mermaid
sequenceDiagram
    participant PC as PrivARcy desktop
    participant QR as Pairing QR
    participant App as Flutter Companion
    participant Cam as Phone camera
    participant WebRTC as Local WebRTC link
    participant Live as Desktop live pipeline

    PC->>QR: Create short-lived enrollment and show QR
    App->>QR: Scan pairing details and CA fingerprint
    App->>PC: Fetch public CA and verify QR-pinned SHA-256
    App->>PC: Connect over HTTPS/WSS and enroll device
    PC-->>App: Accept pairing and save trusted device
    App->>PC: Authenticate saved device on later connection
    App->>Cam: Start camera only after user action
    Cam->>WebRTC: Send video over DTLS-SRTP
    WebRTC->>Live: Deliver decoded frames
    Live-->>PC: Display and record redacted frames
```

The desktop pairing implementation uses short-lived, single-use enrollment tokens, local HTTPS/WSS, QR-pinned certificate verification, and WebRTC for media. The code/docs describe Windows DPAPI protection for the desktop CA key and paired-phone credentials, and Android Keystore/iOS Keychain storage for companion credentials. The documented baseline is same-LAN and has no STUN/TURN relay; restrictive or isolated networks may prevent a direct connection.

### OCR and text redaction

The text stage scans each frame for text lines rather than treating all text as sensitive. PaddleOCR can provide text detection/recognition; an OpenCV-based fallback localizer is available when PaddleOCR cannot initialize. TrOCR printed and handwritten recognizers are optional and loaded lazily. An IoU-matched cache avoids repeating OCR for a line that persists between adjacent processed frames. PII rules, not OCR confidence alone, determine text sensitivity. The processing records pattern names and text length rather than storing recognized text.

## Technology stack

| Category | Technology | Purpose and why it is used | Where it appears |
|---|---|---|---|
| Primary language | Python 3.10+ | Implements the desktop app and processing services, using the established local CV/video ecosystem. | `src/privarcy/`, `tests/`, `pyproject.toml` |
| Desktop UI | PyQt5 | Native desktop shell, pages, canvas, dialogs and worker-thread interactions. | `src/privarcy/app/` |
| Computer vision / arrays | OpenCV, NumPy | Reads/writes video and camera frames, performs image/mask operations and supplies the fallback text localizer. | `pipeline/`, `capture/`, `ocr/localizer.py`, `redaction/` |
| Object detection | Ultralytics YOLO; PyTorch runtime | Runs object detection using configured model weights; these are third-party frameworks, not a claim that the frameworks or weights were developed by this project. | `detection/detector.py`, `pipeline/frame_engine.py`, model paths configured by `BackendService` |
| OCR (optional) | PaddleOCR / PaddlePaddle | Text detection/recognition path when installed and compatible; optional to avoid requiring the heavier OCR stack for base use. | `ocr/localizer.py`, `ocr/provider.py`, `pipeline/text_stage.py` |
| OCR (optional) | Hugging Face Transformers, PyTorch, TrOCR | Recognizes printed and handwritten text lines; pretrained recognizers load when needed. | `ocr/engine.py`, `ocr/provider.py`, `pipeline/text_stage.py` |
| Face identity/policy | Project HOG feature implementation using OpenCV and NumPy | Matches enrolled face appearances for user-selected policies; HOG is a lightweight baseline, not a deep identity model. | `faces/embedder.py`, `faces/identity.py`, `faces/policy.py`, `faces/scanner.py` |
| Local networking/security | aiohttp, aiortc, cryptography, zeroconf, qrcode | Runs local HTTPS/WSS signaling, receives WebRTC video, creates certificate identities, advertises local discovery and renders pairing QR codes. | `capture/phone_pairing/`, `capture/discovery.py` |
| Desktop persistence | SQLite, JSON/JSONL, local video/image files | Keeps correction decisions, job/review metadata, rule versions/audit and generated media on local storage. | `storage/`, `rules/`, `paths.py` |
| Mobile companion | Dart, Flutter, Material 3 | Provides Android/iOS pairing and phone-camera controls; it complements rather than replaces desktop redaction. | `mobile/privarcy_companion/lib/`, `pubspec.yaml` |
| Mobile networking/UI support | `flutter_webrtc`, `mobile_scanner`, `multicast_dns` | WebRTC camera transport, QR scanning and saved-PC discovery. | `mobile/privarcy_companion/lib/`, `pubspec.yaml` |
| Mobile trust/storage support | `crypto`, `flutter_secure_storage` | Certificate/pairing proof and platform-backed storage for saved credentials. | `pairing_client.dart`, `paired_pc.dart`, `pubspec.yaml` |
| Quality tools | pytest, Ruff, Flutter test packages | Automated tests and static linting for maintainability. | `tests/`, `pyproject.toml`, `mobile/privarcy_companion/test/` |

**External dependencies and services:** The desktop app uses locally configured YOLO weights; optional OCR may use PaddleOCR/PaddlePaddle and pretrained TrOCR weights, which may be downloaded on first use. Setup/package downloads and model acquisition can require internet. The processing workflow has no hosted inference API, remote database, or cloud media relay. The phone link is a local-network service. No external SaaS API is required for the described core workflows.

## Technical highlights

1. **One frame engine across three paths.** Recorded jobs, live sessions, and editor previews share the same core decisions and redaction operations, reducing the chance that the editor preview silently diverges from the output.
2. **Confidence-aware review.** The default high/medium/low policy distinguishes automatic redaction from human review and low-confidence warnings. The global policy is displayed as fixed in Settings; per-class automatic thresholds can change only through validated, versioned rule proposals and explicit approval, not silently from reviewer actions.
3. **Temporal coverage.** Detection boxes are matched by IoU and smoothed with an exponential moving average. Previously auto-redacted tracks remain covered across short detection gaps; the raw and smoothed boxes can be unioned to reduce exposure from smoothing lag.
4. **Conservative face handling.** Auto, Selected only, and Every face policies are shared with the preview. Unknown or unidentifiable faces are treated conservatively. The baseline uses HOG appearance signatures, so re-identification is not guaranteed.
5. **Preview without repeated inference.** `PreviewEngine` separates analysis from rendering; option changes reuse cached detections. This improves editor responsiveness and keeps the preview behavior close to the processing logic.
6. **Local-first live pipeline.** Capture and processing use separate threads and a latest-frame slot. Dropped frames are measured rather than accumulated into growing latency. Failed processing masks the frame black instead of publishing raw pixels; the writer holds the latest redacted frame to preserve elapsed recording duration when inference drops frames.
7. **Phone trust bootstrapping.** QR data pins a local CA fingerprint; the companion validates the certificate before trusting HTTPS/WSS, and WebRTC carries the media stream. Saved devices use authenticated reconnection and can be revoked.
8. **Auditable corrections.** Review decisions persist in SQLite. Rule changes require sufficient reviewed evidence, validation, explicit approval, version history, and rollback.
9. **Modular pixel pipeline.** Detector-specific model output is converted into plain application data; face policy, decision routing, OCR, edit plans, redaction, and storage are separable from Qt.
10. **Supporting ML operations tools.** The `mlops` package includes dataset validation/merging/splitting, frame extraction, polygon-to-box conversion, and active-learning export utilities. These are engineering utilities, not claims of a deployed model-training service.

## Project showcase content

### Portfolio-ready copy

**Title:** PrivARcy - Local-First Video Privacy Redaction

**Short description:** A local desktop application that detects and redacts faces, sensitive objects, and optionally PII in video and live camera feeds, with human review and a secure phone-camera companion.

**Overview:**
PrivARcy helps people prepare video for sharing without sending footage to a cloud processing service. Its PyQt5 desktop app supports recorded video and live cameras, including a locally paired Android/iOS companion. A shared computer-vision pipeline combines YOLO detections, face policies, optional OCR/PII rules, and user-drawn masks. High-confidence candidates are redacted automatically; uncertain detections go to a review queue. Users can compare an editor preview, apply blur/pixelation/solid masks, and save a separate redacted output. Local job history and correction records make the process inspectable.

**Key features**

- Local recorded-video processing with preview, scrubbing, progress, cancellation, and resumable jobs.
- Live redaction for built-in/USB cameras, supported RTSP/HTTP streams, and a QR-paired phone companion.
- Selectable detection classes, the project's confidence/review policy, and blur/pixelate/solid-mask output; validated rule proposals can adjust approved per-class automatic thresholds.
- Three face policies and an identity picker using baseline HOG matching.
- Manual brush, lasso, rectangle, and ellipse masks with editable time ranges.
- Optional text localization/OCR and PII-pattern-based text redaction.
- Human review queue, persistent correction log, validated rule proposals, and rule rollback.
- Local job/output history and diagnostics for model, OCR, camera, and storage state.

**Technology stack:** Python, PyQt5, OpenCV, NumPy, Ultralytics YOLO/PyTorch; optional PaddleOCR/PaddlePaddle and Transformers/TrOCR; aiohttp, aiortc, cryptography, zeroconf, qrcode; SQLite; Flutter/Dart, flutter_webrtc, mobile_scanner, multicast_dns, and secure storage.

**Technical highlights:** One shared per-frame engine across offline, live, and preview workflows; confidence-tiered decisions with human review; temporal box smoothing/track holding; local latest-frame camera processing with fail-closed masking; QR-pinned local certificate trust and WebRTC phone streaming; and auditable, validated rule versioning.

### Suggested showcase layout

1. Lead with the recorded-video editor or live-camera preview to make the value immediately visible.
2. Pair a safe synthetic before/after image with a concise explanation of the redaction controls.
3. Show the uncertain-detection review interaction, emphasizing human oversight rather than claiming perfect detection.
4. Add a compact architecture/pipeline diagram to explain that recorded and live frames share one engine.
5. Include the phone pairing demo only if captured on real supported devices; label the local-network requirement.
6. Mention OCR and detector weights as optional/configurable dependencies, and disclose the baseline face-matching limitation.

## Implemented behavior, limitations, and verification notes

### Implemented in the current source

- PyQt5 desktop navigation, dashboard, video editor, live-camera page, review queue, correction log, history, and settings.
- The shared detection/decision/redaction pipeline and local job/output handling.
- Face mode policy and HOG-based identity matching.
- Manual region editing with brush, lasso, rectangle, ellipse, and time bounds.
- Local phone QR pairing and Flutter companion code for Android/iOS camera streaming and saved-device flows.
- Optional OCR paths with explicit dependency/runtime fallbacks.
- Python tests across pipeline, faces, capture, storage, phone pairing, and UI; companion QR parsing has Flutter unit tests.

### Limits and claims to qualify

- Detection quality depends on the configured detector weights; setup expects `models\\best.pt` and supports a separate real-time model. `docs/STATUS.md` says trained weights and OCR models were unavailable during its test run. This overview does not benchmark model accuracy or validate detection on real-world footage.
- Face identity is a baseline HOG appearance matcher, not deep face recognition. Lighting, angle, small faces, and re-entries can produce unreliable identity continuity.
- PaddleOCR 2.x is not supported on Python 3.13 according to the OCR fallback logic; OpenCV text localization is less reliable for handwriting and low-contrast text.
- The detector's documented YOLO classes are limited; there are no detector classes for heads, full bodies, or vehicles.
- Low-confidence (< review floor) candidates are counted but not redacted/reviewed automatically; a warning is recorded. Do not present automation as guaranteed privacy protection.
- Network cameras depend on supported RTSP/HTTP streams. ONVIF discovery is not implemented. Direct phone WebRTC is a same-LAN path with no STUN/TURN relay fallback in the documented configuration.
- Automated tests use mocked YOLO models and camera devices for many paths. Real detector quality, physical-camera behavior, mobile installs/permissions, and streaming on varied networks require device/model-specific validation.
- `BackendService.process_image_file()` exists, but the desktop app does not expose a dedicated image workflow.
- **Magic Blur documentation/source mismatch:** [`README.md`](README.md) advertises Magic Blur, and [`docs/STATUS.md`](docs/STATUS.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) describe GrabCut/MagicTracker behavior. No corresponding Magic Blur/GrabCut implementation was found in the current `src/privarcy` source. The file `tests/pipeline/test_preview_magic.py` tests cached preview rendering and manual regions, not Magic Blur tracking. Do not present Magic Blur as implemented until its source behavior is restored and verified.
- **QR pairing status-doc mismatch:** [`docs/STATUS.md`](docs/STATUS.md) says QR pairing is not implemented, but the current desktop service, Flutter companion, [`docs/CAMERAS.md`](docs/CAMERAS.md), and phone-pairing tests show an implemented local pairing path. Automated tests do not establish physical-device compatibility; verify on target devices before calling it production-validated.

### Implementation status categories

- **Implemented:** desktop dashboard/editor/live/review/history/settings pages; core video and live pipelines; manual masks; confidence routing; local storage/corrections; optional OCR code paths; desktop QR pairing service; Flutter companion source.
- **Implemented but environment-dependent:** using real detector weights, OCR providers/models, local/RTSP cameras, and real Android/iOS phone pairing. Their behavior depends on installed dependencies, model files, hardware, permissions and network configuration.
- **Documented but not currently evidenced in source:** Magic Blur/GrabCut tracking. README and status/architecture docs mention it, but no matching current implementation was found.
- **Not implemented / not evidenced:** a hosted web application, remote/cloud processing, ONVIF discovery, a dedicated image-editing page, guaranteed anonymization, or production performance/accuracy certification.
- **Planned:** no authoritative roadmap was present in the inspected materials, so no additional features are labeled planned. Do not convert known limitations into promises of future work.

## Useful source references

- Desktop shell and navigation: [`src/privarcy/app/shell.py`](src/privarcy/app/shell.py)
- Dashboard: [`src/privarcy/app/pages/dashboard.py`](src/privarcy/app/pages/dashboard.py)
- Video editor: [`src/privarcy/app/pages/video.py`](src/privarcy/app/pages/video.py)
- Live camera UI: [`src/privarcy/app/pages/live.py`](src/privarcy/app/pages/live.py)
- Manual drawing tools: [`src/privarcy/app/manual_blur.py`](src/privarcy/app/manual_blur.py)
- Backend facade: [`src/privarcy/services/backend.py`](src/privarcy/services/backend.py)
- Shared frame logic: [`src/privarcy/pipeline/frame_engine.py`](src/privarcy/pipeline/frame_engine.py)
- Recorded-video jobs: [`src/privarcy/pipeline/video_pipeline.py`](src/privarcy/pipeline/video_pipeline.py) and [`src/privarcy/pipeline/job_runner.py`](src/privarcy/pipeline/job_runner.py)
- Editor preview: [`src/privarcy/pipeline/preview.py`](src/privarcy/pipeline/preview.py)
- Live capture/processing: [`src/privarcy/pipeline/live_session.py`](src/privarcy/pipeline/live_session.py)
- Decision thresholds: [`src/privarcy/decision/engine.py`](src/privarcy/decision/engine.py) and [`src/privarcy/pipeline/config.py`](src/privarcy/pipeline/config.py)
- Face policy and matching: [`src/privarcy/faces/policy.py`](src/privarcy/faces/policy.py) and [`src/privarcy/faces/embedder.py`](src/privarcy/faces/embedder.py)
- OCR localization and text stage: [`src/privarcy/ocr/localizer.py`](src/privarcy/ocr/localizer.py) and [`src/privarcy/pipeline/text_stage.py`](src/privarcy/pipeline/text_stage.py)
- Local phone pairing service: [`src/privarcy/capture/phone_pairing/__init__.py`](src/privarcy/capture/phone_pairing/__init__.py)
- Companion entry point and pairing client: [`mobile/privarcy_companion/lib/main.dart`](mobile/privarcy_companion/lib/main.dart) and [`mobile/privarcy_companion/lib/pairing_client.dart`](mobile/privarcy_companion/lib/pairing_client.dart)
- Storage and corrections: [`src/privarcy/storage/manager.py`](src/privarcy/storage/manager.py) and [`src/privarcy/storage/correction_log.py`](src/privarcy/storage/correction_log.py)
- Testing scope: [`docs/TESTING.md`](docs/TESTING.md)

## Project status, links, and distribution

**Status:** A substantial, locally executable desktop application with an implemented mobile camera companion; best presented as an in-development project or functional prototype, not as a production service. The Python package declares version `2.0.0`, but that alone does not establish a public release. The repository has automated tests for core logic and mocked camera/model workflows. The supplied status and testing notes explicitly leave trained-weight quality, physical-camera behavior, Windows-specific behavior, and mobile device/network combinations unverified.

**Repository:** [github.com/Nathan-ux-debug/PrivARcy](https://github.com/Nathan-ux-debug/PrivARcy) (public).

**Hosted demo / public release:** No hosted application or live demo is part of this desktop/mobile architecture. No GitHub Releases were listed when checked for this overview. Do not claim a download, store listing, or public deployment unless one is published separately.

### Recommended way to distribute or demonstrate it

1. For a portfolio, use a short screen recording with a controlled sample video; this communicates the core workflow without asking visitors to install native dependencies.
2. For hands-on review, link the public repository and its setup instructions. Installation uses the repository scripts and Python environments; detector weights are supplied/configured separately, and optional OCR has additional dependencies and model downloads.
3. If distributing a desktop build later, create and test a separate package for each supported OS. Keep detector/OCR weights optional unless their provenance and redistribution terms are confirmed. Document supported hardware, model setup, local-data paths, and camera/network requirements.
4. Treat the phone companion as a companion build with a same-LAN desktop dependency, not as a standalone hosted product. Validate Android and iOS builds, permissions, pairing, firewalls, reconnects, and real video quality before publishing binaries.

## Screen inventory and visual capture plan

The desktop shell's primary navigation is defined in `src/privarcy/app/shell.py`: Dashboard, Video Processing, Live Camera, Review Queue, Correction Log, History & Outputs, and Settings. Settings is also opened from sidebar shortcut/flyout items. Phone pairing opens a desktop dialog. The mobile app has its own splash and companion home/pairing/camera states. These are source-derived screens, not confirmation that each state was captured during this review.

| Screen / state | What it shows | Capture priority and framing |
|---|---|---|
| Desktop loading scene | Animated viewfinder treatment showing the logo, detection boxes and redaction transition | **Available as a rendered frame:** [privarcy-loading-screen.png](./portfolio_assets/privarcy-loading-screen.png). This was rendered from the actual `SplashScene` widget at 1360×820; it is not a screen capture of a running desktop session. |
| Desktop Dashboard | Local workspace, two entry workflows, recent jobs, pipeline status, pending-review count | **Available:** [privarcy-dashboard-empty.png](./portfolio_assets/privarcy-dashboard-empty.png), a 1600×1000 offscreen render of the real `MainWindow`/Dashboard with an isolated empty data directory. It shows the first-run state, not processed jobs or model inference. For a portfolio hero, add a populated, verified workspace if possible. |
| Video Processing editor | Video preview/canvas, playback controls, detection overlays, class chips, face selection, edit controls | **Essential.** Show an innocuous test clip with a clear face/object overlay and no real personal data. |
| Manual Blur editor state | Brush/lasso/rectangle/ellipse tools, visible drawing and time-bound region controls | **Essential feature close-up.** Show one region on the frame and its timing in the same capture. |
| Before / after output | Same source frame and processed redacted frame | **Essential proof image.** Compose a matched pair from a synthetic/consented clip; make clear the right side is the output. |
| Review Queue | A selected uncertain candidate, crop, class/confidence/time and confirm/reject controls | **Essential.** Use a representative medium-confidence item; do not fabricate detector output or show real sensitive text. |
| Live Camera — stopped | Source picker, connection/test controls, face policies and safety notes | **Useful setup image.** Show source choices without credentials, private URLs, QR secrets or device identifiers. |
| Live Camera — active | Redacted preview, status and FPS/latency/inference/dropped/redaction counters | **Essential if demonstrating live mode.** Use a controlled camera scene and verify the preview is redacted before capture. |
| Connect Phone dialog | QR pairing, trust status, countdown and disconnect/regenerate controls | **Optional technical image.** Use a disposable pairing and obscure/remove the QR before publishing; the QR carries enrollment data. |
| Browser pairing fallback | Local pairing page with certificate fingerprint/trust instructions and browser signaling flow | **Optional.** Capture only if the fallback is part of the demo; never expose a usable pairing link or QR. |
| Companion app | Splash/brand, saved-PC or scan flow, camera selection/stream state; QR scanner is a separate route | **Optional.** Capture on an actual supported phone; avoid implying desktop processing happens on the phone. |
| Settings | Confidence policy, redaction/face mode, classes, model paths, OCR and live camera controls/status | **Appendix-level.** A crop of the relevant settings is more useful than a full long settings page. |
| History & Outputs | Job state, dimensions, frames, processing summary, output access | **Optional supporting image.** Use sample filenames and remove personal paths. |
| Correction Log | Confirmed/rejected decisions in a table | **Optional supporting image.** Prefer Review Queue if space only allows one human-oversight screen. |
| Loading/error or empty state | Startup progress, configuration errors, no-job/no-review states | Usually omit. Include only if explaining installation or setup limitations. |

### Screenshot and asset audit

- **Available:** desktop application logo (`src/privarcy/app/assets/privarcy-main-logo.png`), companion logo and redacted logo under `mobile/privarcy_companion/assets/`, Android/iOS launcher/launch assets, and offscreen renders of the desktop loading scene and Dashboard linked above.
- **Still missing:** captures from a running desktop session, populated editor/review/live screens, a verified sample output gallery, a before/after image, and a portfolio/demo recording. The UI tests can save screenshots to a temporary directory, but none were found in the repository or the checked temporary screenshot patterns.
- **Capture status:** neither offscreen image is a capture of a running desktop session. The loading image is a deterministic render of the real `SplashScene` widget and logo. The Dashboard image renders the actual `MainWindow`/Dashboard with `BackendService` using an isolated temporary empty store; no video, model inference, camera, or phone/network workflow was run. Other screen descriptions come from the current UI implementation; capture fresh images from a running app to show populated behavior.
- **Safe capture checklist:** use synthetic or explicitly consented footage, synthetic card/text values, a clean profile with no private paths, and test devices. Hide credentials, local IPs, pairing tokens, QR enrollment contents, filenames, notifications, and unrelated desktop chrome. Recheck the exported video frame-by-frame around moving subjects.

### Suggested capture order and captions

1. **“Choose how to protect a recording or live camera”** — Dashboard; makes the product purpose clear in one glance.
2. **“Review detections before processing”** — Video Processing editor with one clear overlay and face choice.
3. **“Add a time-bounded mask when detection is not enough”** — Manual Blur tool and a selected time range.
4. **“Compare the original with the redacted output”** — matched synthetic before/after frames; state that the app saves a separate output.
5. **“Human review for uncertain detections”** — Review Queue with confidence shown and confirmation/rejection choices.
6. **“Monitor a redacted live camera session”** — active Live Camera view and measured session counters.
7. **“Pair a phone camera on the local network”** — desktop dialog plus phone screen only if actual-device capture has been validated; never publish an active QR.
8. **“Inspect completed jobs and correction decisions”** — History or Correction Log, if the portfolio needs evidence of the supporting workflow.

## Navigation and local-data diagrams

```mermaid
flowchart LR
    Dashboard --> Video["Video Processing"]
    Dashboard --> Live["Live Camera"]
    Video --> Review["Review Queue"]
    Review --> Corrections["Correction Log"]
    Video --> History["History & Outputs"]
    Live --> History
    Settings["Settings"] -. "opened from navigation / shortcuts" .-> Dashboard
    Live --> Pairing["Connect Phone dialog"]
    Pairing --> Companion["Flutter Companion"]
```

The app's data stores are file-based plus a small local SQLite log; jobs and corrections are not represented by a relational foreign-key schema. A relational ER diagram would therefore misrepresent the implementation. This storage map shows the actual persistence boundaries:

```mermaid
flowchart TD
    Input["Source video (read in place by default)"] --> Job["Job manifest: JSON"]
    Input --> Output["Redacted video: local output file"]
    Job --> Queue["Review metadata / temporary crops"]
    Reviewer["Human review action"] --> Correction["SQLite corrections table"]
    Correction --> Evidence["Evidence for a rule proposal"]
    Evidence --> Approval["Validate and explicitly approve"]
    Approval --> Rules["Versioned rule files + audit history"]
    Live["Live camera session"] --> LiveOutput["Redacted recording / session measurements"]
```

The correction table records a frame identifier, bounding box, decision, predicted class, confidence, context, reviewer and timestamp. The source schema does not declare a foreign key from this table to a job manifest. Job manifests, review items, outputs and rules are stored separately under the local data directory. Raw OCR text is explicitly not persisted; OCR-derived records contain pattern names and text length.

## Development breakdown: choices, challenges, and solutions

| Engineering challenge | Implemented approach | Trade-off / evidence |
|---|---|---|
| Keep editor preview and final processing consistent | `PreviewEngine.analyze()` caches detection results; `render()` applies current options; `VideoPipeline`, `LiveSession`, and preview share `FrameEngine` decisions/redaction code. | Preview toggles avoid re-running inference, as tested in `tests/pipeline/test_preview_magic.py`. Preview and batch processing still differ in temporal context because a one-frame preview cannot reproduce an entire track history. |
| Avoid a growing real-time backlog | Separate capture/processing threads and a latest-frame slot; count overwritten frames; hold the latest redacted frame when encoding elapsed live time. | Preserves responsiveness and recording duration, but does not guarantee every captured frame is processed. See `src/privarcy/pipeline/live_session.py` and `tests/pipeline/test_live_session.py`. |
| Reduce exposure from detector misses and smoothing lag | IoU-matched tracks, EMA box smoothing, temporary held redactions and optional union of raw/smoothed boxes. | Tracking is geometric, not semantic object tracking; extended misses or poor boxes can still fail. |
| Handle uncertain predictions without pretending they are certain | High-confidence detections auto-redact; mid-confidence detections enter review; below-floor detections are counted and warned about. Review decisions are logged and do not silently retrain YOLO. | A missed/low-confidence sensitive object can remain visible; this is not a guarantee of complete anonymization. |
| Let people use their own phone without a cloud relay | Desktop local HTTPS/WSS pairing, QR-pinned certificate identity, expiring enrollment token, saved-device challenge/response, then direct WebRTC media. | Same-LAN/firewall conditions apply; no STUN/TURN relay is configured in the documented baseline. |
| Keep slow OCR optional and avoid storing recognized PII | Optional PaddleOCR/OpenCV text localization, optional TrOCR recognizers, PII-pattern rules, lazy model use and line cache; persist match metadata rather than recognized text. | OCR dependencies/weights may need installation/download and recognition quality depends on text/image quality. |
| Support recoverable long video jobs | `JobRunner` writes a manifest, handles cancel/resume state, cleans partial output on failure and persists review state. | Output remains local; the format and storage implementation are desktop-oriented, not a hosted multi-tenant job service. |

## Code quality and engineering evidence

- **Modular organization:** UI (`app`), facade (`services`), per-frame and I/O orchestration (`pipeline`), and leaf packages for detector, decisions, faces, OCR, capture, redaction, rules and storage. The UI delegates through `BackendService`; pixel-processing code is testable without Qt.
- **Reusable logic:** a shared `FrameEngine` serves three callers; `EditPlan`/`ManualRegion` are UI-independent; camera adapters let phone frames use the live capture path.
- **Input validation:** `validate_video()` checks extension and decodability; stream URL parsing rejects unsupported schemes and local-file access; `process_image()` and `process_image_file()` reject empty/unreadable inputs; correction logging validates decision values and bounding-box length.
- **Explicit failure behavior:** job failures are recorded and partial outputs cleaned; live processing errors produce black frames and stop after repeated failures; camera connection errors and pairing failures are surfaced to the UI. These safeguards reduce accidental raw-frame display but do not prove detector accuracy.
- **Local persistence:** job metadata and review data use JSON/files; corrections use parameterized SQLite queries and indexed decision/frame fields; rule files are versioned and validated. This is straightforward for a single-user local application, not designed as a distributed data tier.
- **Security-relevant implementation:** camera URL credentials are masked from display/logging and kept in memory; pairing validates token/host/origin and QR-pinned fingerprint; paired devices use a nonce/HMAC challenge; Windows persistence uses DPAPI. Certificate/key persistence behavior differs by platform, and live device testing remains necessary.
- **Performance choices:** lazy YOLO model loading, cached preview inference, configurable detection interval for live feeds, bounded latest-frame capture, OCR caching, and measured FPS/latency/drop counters.
- **Testability:** pytest unit/integration/UI tests cover face policy, decision thresholds, tracking, redaction, resumable jobs, camera logic, pairing and UI behavior. Some tests use fake YOLO and fake cameras; the docs describe one end-to-end video/face path. These tests are evidence of exercised behavior, not a benchmark or full-device certification.
- **Scaling boundary:** a single-user desktop process and local disk are the intended context. Multi-user access, central job queues, remote model serving, cloud persistence, and fleet administration are not implemented and should not be advertised.

## Portfolio presentation plan

### Project card (compact)

**PrivARcy — Local-first video privacy redaction**  
Redact faces and selected sensitive content from recorded video or live cameras on your own computer, with manual masks and a human review queue.  
**Tags:** Python · PyQt5 · OpenCV · YOLO · Flutter  
**Links:** [Source code](https://github.com/Nathan-ux-debug/PrivARcy) · **Live demo:** none published.

### Individual project page (recommended order)

1. **Hero:** title, one-sentence value statement, desktop editor screenshot or safe before/after, repository link and status (“local prototype / in development”).
2. **Why it exists:** privacy-sensitive video is tedious to redact manually and may not be suitable for uploading to a hosted processor.
3. **How it works:** a short plain-language summary: local detection, review/edit, separate redacted output.
4. **Feature proof:** editor and before/after first; review queue and manual masking next; live camera/phone as a distinct optional workflow.
5. **Architecture:** include the shared-frame-engine diagram and a short explanation, not every package name.
6. **Engineering decisions:** highlight preview reuse, confidence-aware review, live backpressure/fail-closed behavior, local pairing and persistent correction records.
7. **Stack and boundaries:** group primary stack vs optional OCR and companion libraries. Say explicitly that detector/OCR frameworks and pretrained weights are dependencies, not authored by the project.
8. **Status and caveats:** local execution, public source repository, no hosted demo/release found; detector quality and real-device support need environment-specific validation.

Keep the short preview to title, problem solved, one proof image, three standout features and the repository link. Put OCR provider details, exact thresholds, local storage format, pairing implementation and known limitations on the detail page. Omit repeated lists of every Python package and decorative screenshots that do not demonstrate behavior.

## Recording plan: concise, evidence-based demo

### Main walkthrough (about 60–90 seconds)

1. **Orient (5–8 sec):** show the Dashboard and state that processing is local; open a safe, short sample clip.
2. **Inspect (10–15 sec):** scrub to a frame with synthetic/consented subjects; show the detection overlay and explain selectable classes/face policy.
3. **Adjust (10–15 sec):** switch a class or redaction style and show the preview update. If describing cached inference, narrate that settings re-render the existing frame analysis rather than claiming the full video is re-inferred.
4. **Correct (10–15 sec):** add one manual brush/lasso/rectangle/ellipse region, set a time interval, scrub inside/outside it, and show that the region is time-active.
5. **Process (10–15 sec):** run the job and show completion/progress/result. Avoid inventing an accuracy or speed figure.
6. **Compare (5–10 sec):** open the separate output and compare the same source/output frame; ensure the result is actually redacted.
7. **Human review (optional 10–15 sec):** if a real medium-confidence item exists, confirm or reject it and show the saved correction log. Do not manufacture a queue item for the recording.

### Separate live-camera clip (about 30–45 seconds)

Select a real supported camera, start a session, show only the redacted preview and the measured counters, then stop and open the resulting recording. If demonstrating a phone, show local QR pairing without exposing the QR contents, the companion's actual camera-start action, the desktop's streaming state, and stop/disconnect. State the same-Wi-Fi/firewall requirement.

### Optional focused clips

- **OCR/PII (20–30 sec):** only when OCR is installed and the text is synthetic; show text-region redaction and explain that PII rules—not OCR confidence alone—identify sensitive text.
- **Review and rules (20–30 sec):** show accept/reject, the correction record, and a validated proposal/approval only if one is genuinely available. Emphasize that review does not directly train model weights.
- **Phone pairing (30 sec):** only after physical Android/iOS tests; capture from a disposable pairing and remove enrollment data before sharing.

Avoid separate clips for each blur style or each class toggle; one concise editor sequence can establish those controls without repeating the same interaction.

## Portfolio preparation checklist

### Already available

- [x] Public source repository and setup instructions: [github.com/Nathan-ux-debug/PrivARcy](https://github.com/Nathan-ux-debug/PrivARcy).
- [x] Product and companion logos, app icons and launch assets.
- [x] Rendered desktop loading-scene frame: [privarcy-loading-screen.png](./portfolio_assets/privarcy-loading-screen.png) (actual splash widget rendered offscreen; not a live-app capture).
- [x] Rendered desktop Dashboard: [privarcy-dashboard-empty.png](./portfolio_assets/privarcy-dashboard-empty.png) (actual Dashboard and backend with isolated empty data; no model inference or live session).
- [x] Source-based architecture, navigation, storage and processing descriptions in this overview.
- [x] Editable Mermaid diagrams for architecture, recorded-video/editor flow, live pipeline, phone pairing, navigation and local data.
- [x] Automated Python and Flutter tests in the repository, with test-scope limitations documented.
- [x] Setup scripts and local run instructions for the desktop application.

### Still needs to be created

- [ ] Capture a populated Dashboard and the remaining recommended desktop states (editor, manual mask, before/after, review, live stopped/active, history/log as space permits) using safe sample data.
- [ ] Capture actual Android/iOS companion screens and pairing only after testing on those devices.
- [ ] Record the 60–90 second main walkthrough and the separate live-camera clip if the required hardware works.
- [ ] Produce at least one matched original/redacted sample pair from a verified run; do not mock an output frame.
- [ ] Create a public release/download or store link only if distribution is planned and platform/model licenses are checked.
- [ ] Confirm supported OS/device/model setup and validate model quality before publishing claims about real-world coverage.

### Recommended improvements

- [ ] Resolve the Magic Blur mismatch between README/status/architecture docs and the current source before advertising that feature.
- [ ] Reconcile the stale QR-pairing statement in `docs/STATUS.md` with the current source, tests and camera documentation.
- [ ] Add a release/status page explaining which parts are tested on actual cameras and devices versus mocked.
- [ ] Document model-weight provenance, exact required class mapping, and redistribution terms; provide a small safe sample/model evaluation recipe if appropriate.
- [ ] Add a reproducible screenshot/demo-data recipe that avoids real personal information and local paths.

### Optional materials

- [ ] A clean architecture diagram image exported from the embedded Mermaid source.
- [ ] A one-page technical case study with the confidence routing and fail-closed live behavior.
- [ ] A tiny consented/synthetic sample clip and a verified redacted output, distributed only if size and rights permit.
- [ ] A signed OS-specific installer and companion-store listing, if maintainers choose public distribution.
- [ ] A privacy/data-handling note describing local data locations, retention, optional model downloads, and the precise limits of automated redaction.
