# faces

Face detection and "which person is this".

* `detector.py` - `YoloFaceDetector` (the model's `face` class) and `FaceDetector` (Haar), combined by `build_face_detector`.
* `deep_embedder.py` - `DeepFaceEmbedder`: ArcFace identity embeddings, robust to common lighting and pose changes.
* `embedder.py` - `FaceEmbedder`: HOG fallback when InsightFace is unavailable.
* `identity.py` - `FaceBook`: identities with exemplars and thumbnails; strict/loose thresholds explained at the top.
* `policy.py` - `FaceMode` (auto / selected / every) and `FacePolicy.decide(...)` - the single blur/keep rule.
* `scanner.py` - `scan_faces(video)`: lists the distinct people in a video.

Install the OCR setup (`.\scripts\setup.ps1 -WithOcr`) to include the optional
InsightFace and ONNX Runtime dependencies. ArcFace model weights download on
first use; if initialization fails, PrivARcy reports and uses the HOG fallback.

See `docs/FACE_MODES.md`.
