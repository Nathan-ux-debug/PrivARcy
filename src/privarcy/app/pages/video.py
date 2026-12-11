"""Video Processing: the editor.

Left: the frame with a live preview of exactly what will be redacted. Right: Auto Blur (class chips + face choices)
and Manual Blur (draw regions). Every option change re-renders the preview immediately from
cached detections (see ``privarcy.pipeline.preview``) - no new inference, and the same rules as the real processing pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
from PyQt5.QtCore import QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from privarcy.faces import MODE_HELP, FaceMode
from privarcy.pipeline.plan import EditPlan

from ..canvas import FrameCanvas
from ..icons import make_icon
from ..manual_blur import ManualBlurPanel
from ..widgets import (
    Banner,
    Card,
    FaceTile,
    Page,
    Pill,
    Segmented,
    StatTile,
    bgr_to_pixmap,
    button,
    chip_button,
    clear_layout,
    human_bytes,
    human_duration,
    label,
)
from ..workers import FuncWorker, ProcessingWorker, ScanWorker
from privarcy.faces.scanner import CAPTURE_LOCK

SENSITIVE = [("id_card", "ID card"), ("credit_card", "Payment card"), ("screen", "Screen"), ("license_plate", "License plate")]
FACE_MODES = [("auto", "Auto"), ("selected", "Selected only")]


def read_frame(path: str, index: int):
    with CAPTURE_LOCK:
        cap = cv2.VideoCapture(path)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, index))
            ok, frame = cap.read()
            return frame if ok else None
        finally:
            cap.release()


class VideoPage(Page):
    frame_read_ready = pyqtSignal(int, int, object)
    frame_read_failed = pyqtSignal(int, str)
    frame_read_finished = pyqtSignal(int)

    def __init__(self, app) -> None:
        super().__init__("Edit & preview", "Shape the final result as you watch. The preview moves with the footage "
                                           "and updates instantly as you choose what to hide.")
        self.app = app
        self.video_path: Optional[str] = None
        self.info: Optional[dict] = None
        self.scan = None
        self.policy = None
        self.preview = None
        self.analysis = None
        self.plan = EditPlan()
        self.worker: Optional[ProcessingWorker] = None
        self.scan_worker: Optional[ScanWorker] = None
        self._analyze_worker: Optional[FuncWorker] = None
        self._analyze_token = 0
        self._retired_workers: list = []
        self._preview_cap = None
        self._preview_cap_path: Optional[str] = None
        self._cache: Dict[int, object] = {}
        self._tiles: Dict[str, FaceTile] = {}
        self._loading = False
        self._playing = False
        self._follow_processing = True
        self._last_processing_frame = -1
        self._frame_read_worker: Optional[FuncWorker] = None
        self._frame_read_worker_token: Optional[int] = None
        self._pending_frame_read: Optional[int] = None
        self._frame_read_token = 0
        self._starting_after_preview = False
        self._scan_ids: set = set()
        self._autoplay_pending = False
        self.frame_index = 0
        self.last_result = None
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(220)
        self._debounce.timeout.connect(self._load_frame)
        self._processing_preview_timer = QTimer(self)
        self._processing_preview_timer.setInterval(100)
        self._processing_preview_timer.timeout.connect(self._display_processing_frame)
        self.frame_read_ready.connect(self._processing_frame_loaded)
        self.frame_read_failed.connect(self._processing_frame_failed)
        self.frame_read_finished.connect(self._processing_frame_finished)

        self.choose_btn = button("Choose video…", "", "folder", callback=self.choose)
        self.header_actions.addWidget(self.choose_btn)
        self.banner = Banner()
        self.body.addWidget(self.banner)

        cols = QHBoxLayout()
        cols.setSpacing(18)
        cols.addLayout(self._build_left(), 6)
        cols.addLayout(self._build_right(), 4)
        self.body.addLayout(cols)
        self.body.addWidget(self._build_run_card())
        self.result_card = Card("Result")
        self.result_body = QVBoxLayout()
        self.result_card.add(self.result_body)
        self.result_card.hide()
        self.body.addWidget(self.result_card)
        self.body.addStretch()
        self._load_options()
        self._set_controls_enabled(False)

    # ------------------------------------------------------------------ layout
    def _build_left(self) -> QVBoxLayout:
        left = QVBoxLayout()
        left.setSpacing(12)
        card = Card("")
        card.setMinimumWidth(0)
        card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.canvas = FrameCanvas("No video selected. Choose a video to begin.")
        self.canvas.setMinimumHeight(600)
        self.canvas.clicked.connect(self._canvas_clicked)
        self.canvas.rect_drawn.connect(self._region_drawn)
        self.canvas.stroke_drawn.connect(self._stroke_drawn)
        card.add(self.canvas)
        card.add(self._build_transport())
        self.file_label = label("", "Muted", wrap=True)
        card.add(self.file_label)
        self.meta_label = label("", "Faint", wrap=True)
        card.add(self.meta_label)
        left.addWidget(card)
        self.counts_label = label("", "Muted", wrap=True)
        left.addWidget(self.counts_label)
        left.addStretch()
        return left

    def _build_transport(self) -> QWidget:
        """Player bar under the video: round play button, frame steps, time, and the scrubber."""
        bar = QFrame()
        bar.setObjectName("Transport")
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 8, 16, 8)
        row.setSpacing(8)
        self.play_btn = QPushButton()
        self.play_btn.setObjectName("PlayButton")
        self.play_btn.setFixedSize(42, 42)
        self.play_btn.setIconSize(QSize(20, 20))
        self.play_btn.setCursor(Qt.PointingHandCursor)
        self.play_btn.setToolTip("Play / pause the preview")
        self.play_btn.clicked.connect(self._toggle_play)
        self.back_btn = QToolButton()
        self.fwd_btn = QToolButton()
        for b, name, tip, delta in ((self.back_btn, "step-back", "Previous frame", -1), (self.fwd_btn, "step-forward", "Next frame", 1)):
            b.setObjectName("StepButton")
            b.setFixedSize(34, 34)
            b.setIcon(make_icon(name, "#4A3F8F", 18))
            b.setIconSize(QSize(18, 18))
            b.setToolTip(tip)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, d=delta: self._step(d))
        self.time_label = label("0:00 / 0:00", "TimeLabel")
        self.time_label.setMinimumWidth(84)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._slider_changed)
        self.slider.sliderPressed.connect(self._stop_play)   # dragging the slider pauses
        row.addWidget(self.play_btn)
        row.addWidget(self.back_btn)
        row.addWidget(self.fwd_btn)
        row.addSpacing(6)
        row.addWidget(self.time_label)
        row.addWidget(self.slider, 1)
        self._set_play_icon(False)
        return bar

    def _set_play_icon(self, playing: bool) -> None:
        self.play_btn.setIcon(make_icon("pause" if playing else "play", "#FFFFFF" if self.play_btn.isEnabled() else "#B9B4D6", 20))
        self.play_btn.setToolTip("Pause" if playing else "Play")

    def _step(self, delta: int) -> None:
        self._stop_play()
        self.slider.setValue(max(0, min(self.slider.maximum(), self.slider.value() + delta)))

    def _build_right(self) -> QVBoxLayout:
        right = QVBoxLayout()
        right.setSpacing(12)
        self.tabs = Segmented([("auto", "Auto Blur"), ("manual", "Manual Blur")], "auto")
        self.tabs.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.tabs.changed.connect(self._tab_changed)
        right.addWidget(self.tabs)
        self.stack = QStackedWidget()
        self.stack.setMinimumWidth(0)
        self.stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.stack.addWidget(self._build_auto())
        self.stack.addWidget(self._build_manual())
        right.addWidget(self.stack)

        style = Card("Blur style")
        style.setMinimumWidth(0)
        style.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.method = Segmented([("Blur", "Blur"), ("Pixelate", "Pixelate"), ("Solid Mask", "Solid mask")], "Blur")
        self.method.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.method.changed.connect(self._options_changed)
        style.add(self.method)
        style.add(label("Strength", "Muted"))
        self.strength = QSlider(Qt.Horizontal)
        self.strength.setRange(0, 100)
        self.strength.setValue(50)
        self.strength.valueChanged.connect(self._options_changed)
        style.add(self.strength)
        right.addWidget(style)
        right.addStretch()
        return right

    def _build_auto(self) -> QWidget:
        host = QWidget()
        lay = QVBoxLayout(host)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        card = Card("Auto Blur")
        card.add(label("AI finds and blurs these for you. Pick one or several.", "Muted", wrap=True))
        card.add(label("People", "Faint"))
        self.chips: Dict[str, object] = {}
        row = QHBoxLayout()
        self.chips["face"] = chip_button("Face")
        row.addWidget(self.chips["face"])
        row.addStretch()
        card.add(row)
        card.add(label("Sensitive items", "Faint"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        for i, (key, text) in enumerate(SENSITIVE):
            self.chips[key] = chip_button(text)
            grid.addWidget(self.chips[key], i // 2, i % 2)
        self.ocr_chip = chip_button("Sensitive text · OCR")
        grid.addWidget(self.ocr_chip, 2, 0, 1, 2)
        card.add(grid)
        for chip in (*self.chips.values(), self.ocr_chip):
            chip.toggled.connect(self._options_changed)
        self.ocr_note = label("", "Faint", wrap=True)
        card.add(self.ocr_note)
        lay.addWidget(card)

        faces = Card("Faces")
        self.mode = Segmented(FACE_MODES, "auto")
        self.mode.changed.connect(self._mode_changed)
        faces.add(self.mode)
        self.mode_help = label(MODE_HELP[FaceMode.AUTO], "Faint", wrap=True)
        faces.add(self.mode_help)
        self.scan_row = QHBoxLayout()
        self.scan_label = label("", "Faint", wrap=True)
        self.scan_bar = QProgressBar()
        self.scan_bar.setRange(0, 100)
        self.scan_bar.hide()
        faces.add(self.scan_label)
        faces.add(self.scan_bar)
        self.tiles_grid = QGridLayout()
        self.tiles_grid.setSpacing(8)
        faces.add(self.tiles_grid)
        self.rescan_btn = button("Re-scan faces", "", "refresh", callback=self._start_scan)
        faces.add(self.rescan_btn)
        lay.addWidget(faces)
        return host

    def _build_manual(self) -> QWidget:
        self.manual = ManualBlurPanel(lambda: self.info, self._seconds)
        self.manual.bind_plan(self.plan)
        self.manual.changed.connect(self._render)
        self.manual.mode_changed.connect(self.canvas.set_mode)
        self.manual.brush_changed.connect(self.canvas.set_brush_radius)
        self.canvas.mark_move_started.connect(self._stop_play)
        self.canvas.mark_selected.connect(self._select_manual_region)
        self.canvas.mark_moved.connect(self.manual.move_region)
        return self.manual

    def _build_run_card(self) -> QFrame:
        box = QFrame()
        box.setObjectName("Summary")
        box.setMinimumWidth(0)
        box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(18, 14, 18, 14)
        lay.setSpacing(10)
        top = QHBoxLayout()
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(label("SUMMARY", "Faint"))
        self.summary_label = label("Choose a video to begin.", "SectionTitle", wrap=True)
        text.addWidget(self.summary_label)
        top.addLayout(text, 1)
        self.status_pill = Pill("Idle", "neutral")
        top.addWidget(self.status_pill)
        self.start_btn = button("Start processing", "Primary", "play", callback=self.start)
        self.cancel_btn = button("Cancel", "Danger", "stop", "#D92D20", callback=self.cancel)
        self.follow_btn = button("Follow processing", "", "play", callback=self._follow_latest_processing_frame)
        self.follow_btn.hide()
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        top.addWidget(self.follow_btn)
        top.addWidget(self.start_btn)
        top.addWidget(self.cancel_btn)
        lay.addLayout(top)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        lay.addWidget(self.progress)
        grid = QGridLayout()
        grid.setSpacing(10)
        self.tiles = {k: StatTile(c) for k, c in (("frames", "Frames"), ("detections", "Detections"), ("redactions", "Redactions"),
                                                  ("flagged", "For review"), ("fps", "Speed (fps)"), ("eta", "Time left"))}
        for i, t in enumerate(self.tiles.values()):
            grid.addWidget(t, i // 3, i % 3)
        lay.addLayout(grid)
        self.status_text = label("", "Faint")
        lay.addWidget(self.status_text)
        lay.addWidget(label("Processed locally. Nothing is uploaded.", "Faint"))
        return box

    # ------------------------------------------------------------------ options <-> config
    def _load_options(self) -> None:
        cfg = self.app.service.config
        self._loading = True
        for key, chip in self.chips.items():
            chip.setChecked(key in cfg.enabled_classes)
        ocr = self.app.service.ocr_provider.status()
        self.ocr_chip.setChecked(bool(cfg.ocr_enabled and ocr["available"]))
        self.ocr_chip.setEnabled(bool(ocr["available"]))
        self.ocr_note.setText("PaddleOCR (or the OpenCV fallback) finds text across the frame. Printed and handwritten TrOCR "
                              "models read each line; PII rules decide what is blurred."
                              if ocr["available"] else "OCR is unavailable on this device, so sensitive text cannot be detected yet. " + ocr["reason"])
        self.ocr_note.setStyleSheet("" if ocr["available"] else "color: #C77700;")
        self.method.set_current(cfg.redaction_method, emit=False)
        self.strength.setValue(int(round((cfg.redaction_strength if cfg.redaction_strength is not None else 0.5) * 100)))
        mode = getattr(self.app, "default_face_mode", "auto")
        self.mode.set_current(mode if mode in dict(FACE_MODES) else "auto", emit=False)
        self._loading = False

    def _enabled_classes(self) -> set:
        return {k for k, c in self.chips.items() if c.isChecked()}

    def _options_changed(self, *_args) -> None:
        if self._loading:
            return
        service = self.app.service
        service.update_settings(redaction_method=self.method.current() or "Blur", enabled_classes=self._enabled_classes(),
                                ocr_enabled=self.ocr_chip.isChecked(), redaction_strength=self.strength.value() / 100.0)
        self.app.persist_settings()
        self.app.settings_changed()
        self._refresh_faces()
        self._render()

    def _mode_changed(self, key: str) -> None:
        if self.policy is not None:
            self.policy.set_mode(key)
        self.app.settings.setValue("default_face_mode", key)
        self.app.default_face_mode = key
        self.mode_help.setText(MODE_HELP[FaceMode.parse(key)])
        self._refresh_faces()
        self._render()

    # ------------------------------------------------------------------ source
    def choose(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select a video", "", "Video files (*.mp4 *.mov *.avi *.mkv *.m4v *.webm *.wmv);;All files (*)")
        if path:
            self.set_video(path)

    def set_video(self, path: str) -> None:
        if self.worker is not None:
            self.banner.show_message("A job is running. Wait for it to finish or cancel it first.", "warn")
            return
        self._starting_after_preview = False
        self._frame_read_token += 1
        self._pending_frame_read = None
        self._stop_play()
        self.banner.hide()
        self.result_card.hide()
        info = self.app.service.validate_video(path)
        if not info.get("ok"):
            self.video_path, self.info = None, None
            self.start_btn.setText("Start processing")
            self.canvas.set_frame(None)
            self.canvas.placeholder = "Cannot use this file"
            self.file_label.setText(Path(path).name)
            self.banner.show_message(f"This file can't be processed: {info.get('error')}\nTry re-exporting it as MP4 (H.264), then select it again.", "danger")
            self._set_controls_enabled(False)
            self.start_btn.setEnabled(False)
            self._set_status("Idle", "neutral", "Choose a valid video to begin.")
            return
        self.video_path, self.info = path, info
        self._close_preview_cap()
        self.last_result = None
        self._follow_processing = True
        self._last_processing_frame = -1
        self.start_btn.setText("Start processing")
        self.plan = EditPlan()
        self.manual.bind_plan(self.plan)
        self._cache.clear()
        self.analysis = None
        self.scan = None
        self._scan_ids = set()
        self.file_label.setText(Path(path).name)
        self.meta_label.setText(f"{info['width']}×{info['height']}  ·  {info['fps']:.2f} fps  ·  {info['total_frames']} frames  ·  "
                                f"{human_duration(info['duration'])}  ·  {human_bytes(info['size_bytes'])}")
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, int(info["total_frames"]) - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self._autoplay_pending = True
        self.frame_index = 0
        self._update_time()
        first = self._read_preview_frame(0)
        self.canvas.set_frame(first)
        self._set_controls_enabled(True)
        for t in self.tiles.values():
            t.set_value("—")
        self.progress.setValue(0)
        self._refresh_regions()
        self._set_status("Ready", "accent", "Scanning faces…")
        self._start_scan()

    # ------------------------------------------------------------------ face scan
    def _start_scan(self) -> None:
        if not self.video_path or self.scan_worker is not None:
            return
        self.policy = self.app.service.new_face_policy(self.mode.current() or "auto", book=None)
        self.preview = self.app.service.create_preview(self.policy)
        self._clear_tiles()
        self.scan_label.setText("Face scanning runs in the background while you preview. You can pause playback without interrupting the scan.")
        self.scan_bar.setValue(0)
        self.scan_bar.show()
        self.rescan_btn.setEnabled(False)
        self.canvas.set_busy("People scan is running…")
        self.start_btn.setEnabled(False)
        self._close_preview_cap()
        self.scan_worker = ScanWorker(self.app.service, self.video_path)
        self.scan_worker.progress.connect(lambda d, t: self.scan_bar.setValue(int(d / max(t, 1) * 100)))
        self.scan_worker.done.connect(self._scan_done)
        self.scan_worker.error.connect(self._scan_failed)
        self.scan_worker.finished.connect(self._scan_finished)
        self.scan_worker.start()
        self._load_frame()

    def _scan_done(self, scan) -> None:
        self.app.refresh_status()
        self.scan = scan
        self._scan_ids = {i.face_id for i in scan.identities()}
        self._build_policy(scan.book)
        n = len(scan.identities())
        self.scan_label.setText(
            f"{n} {'person' if n == 1 else 'people'} found. HOG matching is a baseline; returning faces under different "
            f"lighting or pose may be listed separately."
        )

    def _scan_failed(self, message: str) -> None:
        self.scan = None
        self._build_policy(None)
        self.scan_label.setText("")
        self.banner.show_message(f"Could not list faces ({message}). Other detections still work; faces will all be blurred.", "warn")

    def _scan_finished(self) -> None:
        self.scan_worker = None
        self.scan_bar.hide()
        self.rescan_btn.setEnabled(True)
        self.canvas.set_busy("")
        self._load_frame()

    def _build_policy(self, book) -> None:
        self.policy = self.app.service.new_face_policy(self.mode.current() or "auto", book=book)
        self.preview = self.app.service.create_preview(self.policy)
        self._refresh_faces()

    # ------------------------------------------------------------------ frames + instant preview
    def _slider_changed(self, value: int) -> None:
        self.frame_index = value
        if self.worker is not None:
            self._follow_processing = False
        self._update_time()
        self._debounce.start()

    def _update_time(self) -> None:
        if self.info:
            fps = self.info["fps"] or 25.0
            self.time_label.setText(f"{human_duration(self.frame_index / fps)} / {human_duration(self.info['duration'])}")

    # ------------------------------------------------------------------ playback
    def _toggle_play(self) -> None:
        if self._playing:
            self._stop_play()
        else:
            self._start_play()

    def _start_play(self) -> None:
        if not self.info or self.preview is None:
            return
        if self.frame_index >= self.slider.maximum():
            self.slider.setValue(0)
            self._debounce.stop()
        self._playing = True
        self._set_play_icon(True)
        self._load_frame()

    def _stop_play(self) -> None:
        self._playing = False
        self._set_play_icon(False)

    def _after_frame_shown(self) -> None:
        if self._playing:
            QTimer.singleShot(0, self._advance)

    def _advance(self) -> None:
        if not self._playing or not self.info:
            return
        step = max(1, round((self.info["fps"] or 25.0) / 6))   # about 6 preview frames per second of video
        nxt = self.frame_index + step
        if nxt > self.slider.maximum():
            self._stop_play()
            return
        self.slider.setValue(nxt)
        self._debounce.stop()      # skip the 220 ms scrub delay
        self._load_frame()

    # ------------------------------------------------------------------ frame analysis
    def _close_preview_cap(self) -> None:
        if self._preview_cap is not None:
            with CAPTURE_LOCK:
                try:
                    self._preview_cap.release()
                except Exception:
                    pass
            self._preview_cap = None
            self._preview_cap_path = None

    def _read_preview_frame(self, index: int):
        if not self.video_path:
            return None
        with CAPTURE_LOCK:
            if self._preview_cap is None or self._preview_cap_path != self.video_path or not self._preview_cap.isOpened():
                self._close_preview_cap()
                self._preview_cap = cv2.VideoCapture(self.video_path)
                self._preview_cap_path = self.video_path
            self._preview_cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, index))
            ok, frame = self._preview_cap.read()
            if ok and frame is not None:
                return frame
        return read_frame(self.video_path, index)

    def _retire_worker(self, worker) -> None:
        if worker is None:
            return
        if worker.isRunning():
            self._retired_workers.append(worker)
            worker.finished.connect(lambda w=worker: self._retired_workers.remove(w) if w in self._retired_workers else None)

    def _load_frame(self) -> None:
        """Analyse the chosen frame once (slow: runs the detector) then render instantly."""
        if not self.video_path or self.preview is None:
            return
        if self.worker is not None and self._follow_processing:
            return
        if self.scan_worker is not None:
            # Avoid holding a second long-lived FFmpeg VideoCapture while ScanWorker reads the file.
            self._close_preview_cap()
            frame = read_frame(self.video_path, self.frame_index)
            if frame is None:
                self._stop_play()
                return
            self.canvas.set_frame(frame)
            self.canvas.set_busy("")
            if self._autoplay_pending:
                self._autoplay_pending = False
                self._start_play()
            else:
                self._after_frame_shown()
            return
        if self.frame_index in self._cache:
            self.analysis = self._cache[self.frame_index]
            self._refresh_faces()
            self._render()
            self._after_frame_shown()
            return
        if self.worker is not None:
            self.canvas.set_busy("Preparing a redacted preview…")
            self._request_processing_frame(self.frame_index)
            return
        frame = self._read_preview_frame(self.frame_index)
        if frame is None:
            self._stop_play()
            return
        self.canvas.set_frame(frame)
        self.canvas.set_busy("Analysing frame…")
        self._retire_worker(self._analyze_worker)
        self._analyze_token += 1
        token = self._analyze_token
        index, preview = self.frame_index, self.preview
        worker = FuncWorker(preview.analyze, frame, index)
        self._analyze_worker = worker
        worker.done.connect(lambda a, i=index, t=token: t == self._analyze_token and self._analysis_ready(i, a))
        worker.error.connect(lambda m, t=token: t == self._analyze_token and self._analysis_failed(m))
        worker.finished.connect(lambda w=worker: setattr(self, "_analyze_worker", None) if self._analyze_worker is w else None)
        worker.start()

    def _request_processing_frame(self, index: int) -> None:
        if self._frame_read_worker is not None:
            self._pending_frame_read = index
            return
        self._pending_frame_read = None
        self._frame_read_token += 1
        token = self._frame_read_token
        worker = FuncWorker(read_frame, self.video_path, index)
        self._frame_read_worker = worker
        self._frame_read_worker_token = token
        worker.done.connect(lambda frame, t=token, i=index: self.frame_read_ready.emit(t, i, frame))
        worker.error.connect(lambda message, t=token: self.frame_read_failed.emit(t, message))
        worker.finished.connect(lambda t=token: self.frame_read_finished.emit(t))
        worker.start()

    def _processing_frame_loaded(self, token: int, index: int, frame) -> None:
        if token != self._frame_read_token:
            return
        pending = self._pending_frame_read
        if pending is not None and pending != index:
            return
        if pending == index:
            self._pending_frame_read = None
        if index != self.frame_index or self.worker is None:
            return
        if frame is None:
            self._processing_frame_failed(token, "Could not decode the selected frame.")
            return
        self.worker.request_preview(frame, index)
        self.canvas.set_busy("Waiting for redacted preview…")
        self._after_frame_shown()

    def _processing_frame_failed(self, token: int, message: str) -> None:
        if token != self._frame_read_token:
            return
        self.canvas.set_busy("")
        self.banner.show_message(f"Could not load a preview frame: {message}", "danger")

    def _processing_frame_finished(self, token: int) -> None:
        if token != self._frame_read_worker_token:
            return
        self._frame_read_worker = None
        self._frame_read_worker_token = None
        pending, self._pending_frame_read = self._pending_frame_read, None
        if pending is not None and self.worker is not None:
            self._request_processing_frame(pending)

    def _processing_preview_ready(self, index: int, analysis) -> None:
        self._cache[index] = analysis
        if len(self._cache) > 12:
            self._cache.pop(next(iter(self._cache)))
        if index == self.frame_index and not self._follow_processing:
            self.analysis = analysis
            self.canvas.set_busy("")
            self._refresh_faces()
            self._render()

    def _processing_preview_failed(self, index: int, message: str) -> None:
        if index == self.frame_index and not self._follow_processing:
            self.canvas.set_busy("")
            self.banner.show_message(f"Could not prepare the redacted preview: {message}", "danger")

    def _display_processing_frame(self, force: bool = False) -> None:
        if self.worker is None:
            return
        frame_number, frame = self.worker.latest_processed_frame()
        if frame is None or (not force and frame_number <= self._last_processing_frame):
            return
        self._last_processing_frame = max(self._last_processing_frame, frame_number)
        if not self._follow_processing:
            return
        self.frame_index = max(0, frame_number - 1)
        self.slider.blockSignals(True)
        self.slider.setValue(min(self.frame_index, self.slider.maximum()))
        self.slider.blockSignals(False)
        self._update_time()
        self.canvas.set_busy("")
        self.canvas.set_frame(frame)

    def _follow_latest_processing_frame(self) -> None:
        if self.worker is None:
            return
        self._follow_processing = True
        self._stop_play()
        self._display_processing_frame(force=True)

    def _analysis_ready(self, index: int, analysis) -> None:
        self._cache[index] = analysis
        if len(self._cache) > 12:
            self._cache.pop(next(iter(self._cache)))
        self.canvas.set_busy("")
        if index != self.frame_index:
            return
        self.analysis = analysis
        self._refresh_faces()
        self._render()
        if self.worker is None:
            self.start_btn.setEnabled(True)
            self._set_status("Ready", "accent", "Ready to process.")
        if self._autoplay_pending:
            self._autoplay_pending = False
            self._start_play()
        else:
            self._after_frame_shown()

    def _analysis_failed(self, message: str) -> None:
        self._stop_play()
        self.canvas.set_busy("")
        self.banner.show_message(f"Could not analyse this frame: {message}", "danger")

    def _seconds(self) -> float:
        fps = (self.info or {}).get("fps") or 25.0
        return self.frame_index / fps

    def _render(self) -> None:
        """Instant: no model call. Draws what the output will look like for the current options."""
        if self.preview is None or self.analysis is None:
            self._update_summary()
            return
        result = self.preview.render(self.analysis, self.plan, self._seconds())
        self.canvas.set_frame(result.image, [o for o in result.overlays if o.kind != "region"])   # drawings get their own outlines
        self.canvas.set_marks(self.manual.marks(self._seconds()))
        self._update_counts(result)
        self._update_summary()

    def _update_counts(self, result) -> None:
        faces = [o for o in result.overlays if o.kind == "face"]
        blurred = sum(1 for o in faces if o.state == "blurred")
        parts = [f"{blurred} face{'s' if blurred != 1 else ''} blurred"]
        kept = sum(1 for o in faces if o.state == "visible")
        if kept:
            parts.append(f"{kept} visible")
        objs = sum(1 for o in result.overlays if o.kind == "object")
        if objs:
            parts.append(f"{objs} sensitive item{'s' if objs != 1 else ''} blurred")
        review = sum(1 for o in result.overlays if o.kind == "review")
        if review:
            parts.append(f"{review} need review")
        self.counts_label.setText("This frame: " + "  ·  ".join(parts))

    # ------------------------------------------------------------------ face tiles
    def _clear_tiles(self) -> None:
        clear_layout(self.tiles_grid)
        self._tiles.clear()
        
    def _identities(self):
        if self.policy is None:
            return []
        idents = self.policy.book.identities()
        if self._scan_ids:
            idents = [i for i in idents if i.face_id in self._scan_ids]
        return idents

    def _refresh_faces(self) -> None:
        if self.policy is None:
            return
        idents = self._identities()
        if set(self._tiles) != {i.face_id for i in idents}:
            self._clear_tiles()
            for n, ident in enumerate(idents):
                thumb = bgr_to_pixmap(ident.thumbnail) if ident.thumbnail is not None else None
                tile = FaceTile(ident.face_id, ident.label, thumb)
                tile.clicked.connect(self._tile_clicked)
                self._tiles[ident.face_id] = tile
                self.tiles_grid.addWidget(tile, n // 2, n % 2)
        mode = FaceMode.parse(self.mode.current())
        face_on = self.chips["face"].isChecked()
        for fid, tile in self._tiles.items():
            blur, _ = self.policy.decide(fid)
            if not face_on:
                tile.set_state("", "Faces are turned off", False)
            elif mode == FaceMode.AUTO:
                tile.set_state("blurred" if blur else "visible", "Will be blurred" if blur else "Kept visible")
            else:
                tile.set_state("blurred" if blur else "", "Will be blurred" if blur else "Stays visible")

    def _tile_clicked(self, face_id: str) -> None:
        if self.policy is not None and self.worker is None:
            self.policy.toggle(face_id)
            self._refresh_faces()
            self._render()

    # ------------------------------------------------------------------ canvas interaction
    def _canvas_clicked(self, x: float, y: float) -> None:
        if self.worker is not None:
            return
        tab = self.tabs.current()
        if tab == "auto" and self.policy is not None:
            overlay = self.canvas.overlay_at(x, y)
            if overlay is not None and overlay.kind == "face" and overlay.face_id:
                self._tile_clicked(overlay.face_id)

    def _tab_changed(self, key: str) -> None:
        self.stack.setCurrentIndex({"auto": 0, "manual": 1}[key])
        self.manual.activate(key == "manual")
        self.canvas.set_mode(self.manual.canvas_mode() if key == "manual" else "select")

    def _select_manual_region(self, region) -> None:
        self._stop_play()
        self.manual.select_region(region)

    def _region_drawn(self, x1: float, y1: float, x2: float, y2: float) -> None:
        if self.info:
            self.manual.add_box(x1, y1, x2, y2)

    def _stroke_drawn(self, points) -> None:
        if self.info:
            self.manual.add_stroke(points)

    # ------------------------------------------------------------------ regions
    def _refresh_regions(self) -> None:
        self.manual.refresh()

    # ------------------------------------------------------------------ summary
    def _update_summary(self) -> None:
        if not self.video_path:
            self.summary_label.setText("Choose a video to begin.")
            return
        mode = FaceMode.parse(self.mode.current())
        parts = []
        if self.chips["face"].isChecked():
            total = len(self._identities())
            if mode == FaceMode.AUTO:
                kept = len(self.policy.keep_visible) if self.policy else 0
                parts.append(f"Auto blur: {max(total - kept, 0)} faces blurred, {kept} kept visible, new faces blurred")
            else:
                sel = len(self.policy.selected) if self.policy else 0
                parts.append(f"Blur selected: {sel} of {total} faces")
        names = [text for key, text in SENSITIVE if self.chips[key].isChecked()]
        if self.ocr_chip.isChecked():
            names.append("sensitive text")
        if names:
            parts.append(", ".join(names))
        if self.plan.manual:
            parts.append(f"{len(self.plan.manual)} manual region{'s' if len(self.plan.manual) != 1 else ''}")
        parts.append(self.method.current() or "Blur")
        self.summary_label.setText("  ·  ".join(parts) if parts else "Nothing selected to blur.")

    # --------------------------------------------------------------------- run
    def _set_controls_enabled(self, enabled: bool) -> None:
        self.canvas.setAttribute(Qt.WA_TransparentForMouseEvents, not enabled)
        for w in (*self.chips.values(), self.mode, self.method, self.strength, self.tabs, self.manual, self.rescan_btn):
            w.setEnabled(enabled)
        for tile in self._tiles.values():
            tile.setEnabled(enabled)
        for w in (self.slider, self.play_btn, self.back_btn, self.fwd_btn):
            w.setEnabled(enabled or self.worker is not None)
        for w in (self.choose_btn,):
            w.setEnabled(enabled or w is self.choose_btn)
        self.follow_btn.setVisible(not enabled and self.worker is not None)
        self._set_play_icon(self._playing)
        if enabled:
            self._load_options()

    def _set_status(self, text: str, kind: str, detail: str) -> None:
        self.status_pill.set(text, kind)
        self.status_text.setText(detail)

    def start(self) -> None:
        if not self.video_path or self.worker is not None:
            return
        if self._analyze_worker is not None and self._analyze_worker.isRunning():
            if not self._starting_after_preview:
                self._starting_after_preview = True
                self._stop_play()
                self.start_btn.setEnabled(False)
                QTimer.singleShot(40, self._wait_for_preview_before_start)
            return
        self._starting_after_preview = False
        self._stop_play()
        self.banner.hide()
        self.result_card.hide()
        self._options_changed()
        self.last_result = None
        self._follow_processing = True
        self._last_processing_frame = -1
        preview_policy = self.policy.copy_for_preview() if self.policy is not None else None
        processing_preview = self.app.service.create_preview(preview_policy)
        self.worker = ProcessingWorker(
            self.app.service, self.video_path, plan=self.plan, face_policy=self.policy,
            preview_engine=processing_preview,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.preview_ready.connect(self._processing_preview_ready)
        self.worker.preview_failed.connect(self._processing_preview_failed)
        self.worker.completed.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self._on_finished)
        self._set_controls_enabled(False)
        self.cancel_btn.setEnabled(True)
        self.start_btn.setEnabled(False)
        self.canvas.set_busy("Waiting for redacted output…")
        self._set_status("Running", "info", "Loading models and processing frames…")
        self.app.set_busy(True)
        self.worker.start()
        self._processing_preview_timer.start()

    def _wait_for_preview_before_start(self) -> None:
        if not self._starting_after_preview:
            return
        if self._analyze_worker is not None and self._analyze_worker.isRunning():
            QTimer.singleShot(40, self._wait_for_preview_before_start)
            return
        self._starting_after_preview = False
        self.start()

    def cancel(self) -> None:
        if self.worker:
            self.cancel_btn.setEnabled(False)
            self._set_status("Cancelling", "warn", "Finishing the current frame…")
            self.worker.cancel()

    def _on_progress(self, p: dict) -> None:
        total = max(p["total"], 1)
        self.progress.setValue(int(p["current"] / total * 1000))
        self.tiles["frames"].set_value(f"{p['current']}/{p['total']}")
        self.tiles["detections"].set_value(str(p["detections"]))
        self.tiles["redactions"].set_value(str(p["redactions"]))
        self.tiles["flagged"].set_value(str(p["flagged"]))
        self.tiles["fps"].set_value(f"{p['fps']:.1f}")
        self.tiles["eta"].set_value(human_duration(p["eta"]))
        self.status_text.setText(f"Processing frame {p['current']} of {p['total']}")

    def _on_done(self, result) -> None:
        self.last_result = result
        self._display_processing_frame()
        if result.cancelled:
            self.start_btn.setText("Continue processing")
            self._set_status("Cancelled", "warn", f"Stopped at frame {result.frames}. Preview the partial output, then continue when ready.")
        else:
            self.start_btn.setText("Completed")
            self._set_status("Completed", "ok", f"Finished in {human_duration(result.processing_time)} ({result.avg_fps:.1f} fps average).")
            self.progress.setValue(1000)
        self._show_result(result)

    def _on_failed(self, message: str) -> None:
        self.last_result = None
        self.canvas.set_busy("")
        self._set_status("Failed", "danger", "Processing stopped.")
        self.banner.show_message(f"Processing failed: {message}\nNo partial file was kept. Check the video plays in another player, "
                                 "free some disk space, or try a different file.", "danger")

    def _on_finished(self) -> None:
        self.worker = None
        self._processing_preview_timer.stop()
        self.canvas.set_busy("")
        self._set_controls_enabled(self.video_path is not None)
        can_start = self.video_path is not None and self.preview is not None
        if self.last_result is not None and not self.last_result.cancelled:
            can_start = False
        self.start_btn.setEnabled(can_start)
        self.cancel_btn.setEnabled(False)
        self.follow_btn.hide()
        self.app.set_busy(False)
        self.app.refresh_badges()
        self.app.refresh_status()

    def _show_result(self, r) -> None:
        clear_layout(self.result_body)
        self.result_card.show()
        pending = sum(1 for d in r.detections if d.get("status") == "pending")
        self.result_body.addWidget(label(f"{r.frames} frames written  ·  {r.redactions} redaction operations  ·  {pending} item(s) need review", "", wrap=True))
        summary = r.summary
        extra = []
        if summary.get("held_redactions"):
            extra.append(f"{summary['held_redactions']} redactions came from held tracks (object missed for ≤5 frames)")
        if summary.get("text_redactions"):
            extra.append(f"{summary['text_redactions']} sensitive-text redactions")
        if extra:
            self.result_body.addWidget(label("  ·  ".join(extra), "Faint", wrap=True))
        for w in r.warnings:
            b = Banner()
            b.show_message(w, "warn")
            self.result_body.addWidget(b)
        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(8)
        if Path(r.output_path).is_file():
            title = "Preview partial output" if r.cancelled else "Open redacted video"
            grid.addWidget(button(title, "Primary", callback=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(r.output_path))), 0, 0)
        else:
            grid.addWidget(label("No frames were processed, so there is no partial video to preview.", "Faint", wrap=True), 0, 0)
        grid.addWidget(button("Show in folder", "", "folder", callback=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(r.output_path).parent)))), 0, 1)
        if pending:
            grid.addWidget(button(f"Review {pending} item(s)", "Danger", "review", callback=lambda: self.app.navigate("Review Queue")), 1, 0)
        grid.setColumnStretch(2, 1)
        w = QWidget()
        w.setLayout(grid)
        self.result_body.addWidget(w)

    def on_show(self) -> None:
        if self.worker is not None:
            self._processing_preview_timer.start()
            self._display_processing_frame()
        elif self.video_path:
            self._load_options()
            self._render()

    def on_hide(self) -> None:
        self._stop_play()
        self._processing_preview_timer.stop()

    def shutdown(self) -> None:
        self._stop_play()
        self._starting_after_preview = False
        self._processing_preview_timer.stop()
        self._close_preview_cap()
        for w in (self.worker, self.scan_worker):
            if w is not None:
                w.cancel()
                w.wait(5000)
        for w in (self._analyze_worker, self._frame_read_worker, *list(self._retired_workers)):
            if w is not None and w.isRunning():
                w.wait(3000)
        self._retired_workers.clear()