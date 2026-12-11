"""Live Camera: pick a source (built-in/USB, phone, network camera), choose who to blur, watch REDACTED frames only.

Nothing slow runs here: the camera opens in a worker, inference runs in the session's own threads and this page only
paints the newest redacted frame on a timer. Camera passwords live in the password field and in memory only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices, QKeySequence
from PyQt5.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QShortcut,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from privarcy.capture import PHONE_PRESETS, CameraSource, StreamURLError, validate_stream_url
from privarcy.capture.phone_pairing.dialog import PAIRING_STATES, PhonePairingDialog
from privarcy.capture.security import mask_url
from privarcy.faces import MODE_HELP, FaceMode
from privarcy.pipeline.preview import Overlay

from .. import fx
from ..canvas import FrameCanvas
from ..icons import make_pixmap
from ..widgets import (
    MAX_CONTENT_WIDTH, Banner, Card, FaceTile, Page, Pill, Segmented, StatTile, StatusDot, ToggleSwitch, bgr_to_pixmap,
    button, clear_layout, label,
)
from ..workers import FuncWorker

RESOLUTIONS = [("640 × 480", 640, 480), ("1280 × 720", 1280, 720), ("1920 × 1080", 1920, 1080)]
FACE_MODES = [("auto", "Auto"), ("selected", "Selected only")]


class _FitStack(QWidget):
    """Panel switcher where hidden tabs contribute zero layout height."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(0)
        self._pages: list[QWidget] = []
        self._index = 0

    def addWidget(self, widget: QWidget) -> int:
        idx = len(self._pages)
        self._pages.append(widget)
        self._lay.addWidget(widget)
        widget.setVisible(idx == self._index)
        return idx

    def setCurrentIndex(self, index: int) -> None:
        self._index = index
        for i, w in enumerate(self._pages):
            w.setVisible(i == index)
        self.updateGeometry()

class LivePage(Page):
    def __init__(self, app) -> None:
        super().__init__("Live Camera", "Choose a camera, then choose who to blur. Only redacted frames are ever shown or recorded.")
        self.app = app
        self.scroll.column.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.session = None
        self.scan_worker: Optional[FuncWorker] = None
        self.start_worker: Optional[FuncWorker] = None
        self.probe_worker: Optional[FuncWorker] = None
        self.pairing_worker: Optional[FuncWorker] = None
        self._pairing = None
        self.pairing_dialog: Optional[PhonePairingDialog] = None
        self._tiles: Dict[str, FaceTile] = {}
        self._tile_sig = None
        self._last_frame_seq = 0
        self._device_refresh_tick = 0
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self._tick)
        self._status_tick = 0
        self.pairing_timer = QTimer(self)
        self.pairing_timer.setInterval(300)
        self.pairing_timer.timeout.connect(self._poll_phone_pairing)

        self.banner = Banner()
        self.body.addWidget(self.banner)
        self.body.setSpacing(12)
        cols = QHBoxLayout()
        cols.setSpacing(12)
        cols.addLayout(self._build_left(), 7)
        right = self._build_right()
        right.setContentsMargins(0, 0, 0, 0)
        self.right_host = QWidget()                      # wrapped so full view can hide the whole side panel at once
        self.right_host.setMinimumWidth(0)
        self.right_host.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.right_host.setLayout(right)
        cols.addWidget(self.right_host, 3)
        self.body.addLayout(cols)
        self._full = False
        self._fullscreen = False
        self._body_spacing = self.body.spacing()
        self.mode.changed.connect(lambda k: self.focus_mode.set_current(k, emit=False))
        self.focus_mode.changed.connect(lambda k: self.mode.set_current(k))
        self.focus_mode.set_current(self.mode.current() or 'auto', emit=False)
        self._esc = QShortcut(QKeySequence(Qt.Key_Escape), self, activated=lambda: self.set_full_view(False))
        self._esc.setEnabled(False)
        self._label_buttons()
        self._set_running(False)
        self._refresh_system_status()
        self._refresh_paired_devices()
        restored_pairing = getattr(self.app.service, "phone_pairing", None)
        if restored_pairing is not None:
            self._pairing = restored_pairing
            self.pair_button.setText("Show Phone QR")
            self.pairing_timer.start()

    # ------------------------------------------------------------------ layout
    def _build_left(self) -> QVBoxLayout:
        left = QVBoxLayout()
        left.setSpacing(12)
        self._left_layout = left
        card = Card("")
        card.setMinimumWidth(0)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.canvas = FrameCanvas("Camera is off")
        self.canvas.setMinimumHeight(400)
        self.canvas.setMaximumHeight(520)
        self.canvas.clicked.connect(self._canvas_clicked)
        card.add(self.canvas, 1)
        row = QHBoxLayout()
        self.status_pill = Pill("Stopped", "neutral")
        row.addWidget(self.status_pill)
        self.status_text = label("Pick a source and press Start.", "Muted", wrap=True)
        row.addWidget(self.status_text, 1)
        self.fullscreen_btn = button("Fullscreen", "", "expand", callback=lambda: self.set_full_view(True, fullscreen=True))
        row.addWidget(self.fullscreen_btn)
        card.add(row)
        self.preview_card = card
        self.focus_bar = QFrame()
        self.focus_bar.setObjectName("FocusBar")
        self.focus_bar.setMinimumWidth(0)
        self.focus_bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        fb = QHBoxLayout(self.focus_bar)
        fb.setContentsMargins(12, 8, 12, 8)
        fb.setSpacing(10)
        self.f_start = button("Start", "Primary", "play", callback=lambda: self.start_btn.click())
        self.f_stop = button("Stop", "Danger", "stop", "#D92D20", callback=lambda: self.stop_btn.click())
        fb.addWidget(self.f_start)
        fb.addWidget(self.f_stop)
        self.focus_mode = Segmented(FACE_MODES, "auto")
        fb.addWidget(self.focus_mode)
        fb.addStretch(1)
        self.focus_stats = label("", "Muted")
        self.focus_stats.setMinimumWidth(0)
        self.focus_stats.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        fb.addWidget(self.focus_stats)
        self.focus_bar.hide()
        card.add(self.focus_bar)
        left.addWidget(card, 0)
        grid = QGridLayout()
        grid.setSpacing(8)
        self.stats = {k: StatTile(c) for k, c in (("fps", "FPS"), ("latency", "Latency (ms)"), ("inference", "Inference (ms)"),
                                                   ("dropped", "Dropped"), ("redactions", "Redactions"))}
        for tile in self.stats.values():
            tile.caption_label.setWordWrap(True)
        for i, tile in enumerate(self.stats.values()):
            grid.addWidget(tile, 0, i)
        left.addLayout(grid)
        self.system_status_card = Card("Live system status")
        self.system_status_card.setMinimumWidth(0)
        self.system_status_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        status_grid = QGridLayout()
        status_grid.setHorizontalSpacing(18)
        status_grid.setVerticalSpacing(6)
        self._status_rows: Dict[str, tuple] = {}
        for idx, (key, title) in enumerate((
            ("camera", "Camera & FOV"),
            ("detection", "Detection & Model"),
            ("gpu", "GPU / CUDA"),
            ("ocr", "OCR"),
            ("privacy", "Privacy & Masking"),
            ("processing", "Processing"),
        )):
            r = QHBoxLayout()
            r.setContentsMargins(0, 0, 0, 0)
            r.setSpacing(8)
            dot = StatusDot("neutral")
            name_lbl = label(title)
            val_lbl = label("Inactive", "Faint", wrap=True)
            val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            val_lbl.setMinimumWidth(0)
            r.addWidget(dot)
            r.addWidget(name_lbl)
            r.addWidget(val_lbl, 1)
            row_w = QWidget()
            row_w.setMinimumWidth(0)
            row_w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            row_w.setLayout(r)
            status_grid.addWidget(row_w, idx // 2, idx % 2)
            self._status_rows[key] = (dot, val_lbl)
        self.system_status_card.add(status_grid)
        left.addWidget(self.system_status_card)
        self.verify = Card("Verification on this computer")
        self.verify_text = label("", "Faint", wrap=True)
        self.verify.add(self.verify_text)
        self.open_rec_btn = button("Open last recording", "", "folder", callback=self._open_recording)
        self.open_rec_btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.verify.add(self.open_rec_btn)
        left.addWidget(self.verify)
        left.addStretch(1)
        return left

    def _build_right(self) -> QVBoxLayout:
        right = QVBoxLayout()
        right.setSpacing(12)
        src = Card("Camera source")
        src.setMinimumWidth(0)
        src.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.kind = Segmented([("local", "Built-in/USB"), ("phone", "Phone"), ("network", "IP camera")], "local")
        self.kind.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.kind.changed.connect(self._source_kind_changed)
        src.add(self.kind)
        self.source_stack = _FitStack()
        self.source_stack.setMinimumWidth(0)
        self.source_stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.source_stack.addWidget(self._build_local())
        self.source_stack.addWidget(self._build_phone())
        self.source_stack.addWidget(self._build_network())
        src.add(self.source_stack)
        self.pair_button = button("Connect Phone with QR", "Primary", "camera", callback=self._connect_phone)
        self.pair_button.setMinimumHeight(44)
        self.pair_button.setVisible(False)              # shown with the Phone tab (see kind.changed)
        src.add(self.pair_button)
        self.test_label = label("", "Faint", wrap=True)
        src.add(self.test_label)
        self.test_btn = button("Test connection", "", "check", callback=self.test_connection)
        self.start_btn = button("Start", "Primary", "play", callback=self.start)
        self.stop_btn = button("Stop", "Danger", "stop", "#D92D20", callback=self.stop)
        btns = QVBoxLayout()
        btns.addWidget(self.test_btn)
        run_btns = QHBoxLayout()
        for b in (self.start_btn, self.stop_btn):
            run_btns.addWidget(b)
        btns.addLayout(run_btns)
        src.add(btns)
        right.addWidget(src)

        devices = Card("Trusted phones")
        self.paired_device_combo = QComboBox()
        self.paired_device_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.paired_device_combo.setMinimumContentsLength(14)
        devices.add(self.paired_device_combo)
        self.paired_device_status = label("Pair a phone to save it for future connections.", "Faint", wrap=True)
        devices.add(self.paired_device_status)
        self.revoke_device_btn = button(
            "Revoke selected phone", "Danger", "stop", "#D92D20", callback=self._revoke_selected_phone
        )
        devices.add(self.revoke_device_btn)
        right.addWidget(devices)
        self.trusted_phones_card = devices
        self.trusted_phones_card.setVisible(self.kind.current() == "phone")
        self.kind.changed.connect(lambda k: self.trusted_phones_card.setVisible(k == "phone"))

        faces = Card("Faces")
        self.mode = Segmented(FACE_MODES, getattr(self.app, "default_face_mode", "auto") if getattr(self.app, "default_face_mode", "auto") in dict(FACE_MODES) else "auto")
        self.mode.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.mode.changed.connect(self._mode_changed)
        faces.add(self.mode)
        self.mode_help = label(MODE_HELP[FaceMode.parse(self.mode.current())], "Faint", wrap=True)
        faces.add(self.mode_help)
        self.tiles_grid = QGridLayout()
        self.tiles_grid.setSpacing(8)
        faces.add(self.tiles_grid)
        self.no_faces = label("Faces will appear here when the camera sees them. Click a face in the video or a tile to change it.", "Faint", wrap=True)
        faces.add(self.no_faces)
        right.addWidget(faces)

        opts = Card("Safeguards & Masking")
        opts.setMinimumWidth(0)
        opts.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        cur_method = getattr(getattr(self.app.service, "config", None), "redaction_method", "Blur") or "Blur"
        if cur_method not in ("Blur", "Pixelate", "Solid Mask"):
            cur_method = "Blur"
        self.mask_mode = Segmented([("Blur", "Blur"), ("Pixelate", "Pixelate"), ("Solid Mask", "Solid")], cur_method)
        self.mask_mode.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.mask_mode.changed.connect(self._mask_method_changed)
        opts.add(self.mask_mode)
        self.ocr_box = ToggleSwitch("Read text (OCR): slower")
        self.ocr_box.setChecked(self.app.service.config.live_ocr_enabled)
        self.ocr_box.toggled.connect(self._ocr_toggled)
        opts.add(self.ocr_box)
        opts.add(label("If detection fails, the frame is replaced by black, never shown unredacted. Dropped frames are counted. "
                       "Network cameras reconnect automatically a few times before the session stops.", "Faint", wrap=True))
        right.addWidget(opts)
        right.addStretch(1)
        return right

    def _source_kind_changed(self, kind: str) -> None:
        idx = {"local": 0, "phone": 1, "network": 2}[kind]
        self.source_stack.setCurrentIndex(idx)
        self.pair_button.setVisible(kind == "phone")

    def _build_local(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 8, 0, 0); lay.setSpacing(8)
        row = QHBoxLayout()
        self.camera_combo = QComboBox(); self.camera_combo.setMinimumWidth(100); self.camera_combo.addItem("Scanning for cameras…")
        self.camera_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.camera_combo.setMinimumContentsLength(12)
        self.res_combo = QComboBox()
        for text, *_ in RESOLUTIONS:
            self.res_combo.addItem(text)
        self.res_combo.setCurrentIndex(1)               # default to 1280 x 720 HD
        self.rescan_btn = button("", "", "refresh", callback=self.scan)
        self.rescan_btn.setToolTip("Refresh the camera list")
        row.addWidget(self.camera_combo, 1); row.addWidget(self.rescan_btn)
        lay.addLayout(row)
        lay.addWidget(self.res_combo)
        lay.addWidget(label("If your camera is missing, close other apps that use it and allow camera access for desktop apps in "
                            "Windows Settings → Privacy & security → Camera.", "Faint", wrap=True))
        return w

    def _build_phone(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 8, 0, 0); lay.setSpacing(10)
        card = QFrame()
        card.setObjectName("PhonePairingCard")
        card.setMinimumWidth(0)
        card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        phone_lay = QVBoxLayout(card)
        phone_lay.setContentsMargins(16, 16, 16, 16)
        phone_lay.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(12)
        badge = QLabel()
        badge.setFixedSize(44, 44)
        badge.setAlignment(Qt.AlignCenter)
        badge.setPixmap(make_pixmap("phone", "#FFFFFF", 22))
        badge.setStyleSheet("background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #8A6CFF, stop:1 #5B3DF5); border-radius: 14px;")
        head.addWidget(badge, 0, Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(2)
        text.addWidget(label("Your phone, now a private camera", "SectionTitle", wrap=True))
        text.addWidget(label(
            "A direct camera link. Your footage stays on this computer.",
            "Faint", wrap=True,
        ))
        head.addLayout(text, 1)
        phone_lay.addLayout(head)
        for n, step in enumerate(("Open PrivARcy Companion on the phone (same Wi-Fi).",
                                  "Choose “Connect Phone with QR” and scan the code.",
                                  "Tap Start Camera. Redacted video appears here."), 1):
            r = QHBoxLayout()
            r.setSpacing(10)
            num = QLabel(str(n))
            num.setFixedSize(22, 22)
            num.setAlignment(Qt.AlignCenter)
            num.setObjectName("StepNum")
            r.addWidget(num, 0, Qt.AlignTop)
            r.addWidget(label(step, "Muted", wrap=True), 1)
            phone_lay.addLayout(r)
        trust_note = QLabel("NO CERTIFICATE INSTALL · COMPANION VERIFIES THIS PC AUTOMATICALLY")
        trust_note.setWordWrap(True)
        trust_note.setStyleSheet(
            "color: #5944C8; background: #EEEAFE; border: 1px solid #DDD5FF; "
            "border-radius: 10px; padding: 9px 10px; font-size: 9px; font-weight: 700;"
        )
        phone_lay.addWidget(trust_note)
        card.setStyleSheet(
            "QFrame#PhonePairingCard { background: qlineargradient(x1:0,y1:0,x2:1,y2:1, "
            "stop:0 #FBFAFF, stop:1 #F1EDFF); border: 1px solid #E3DCFF; border-radius: 18px; }"
        )
        lay.addWidget(card)

        self.phone_adv_btn = QPushButton("Use another phone camera app instead")
        self.phone_adv_btn.setObjectName("Ghost")
        self.phone_adv_btn.setCheckable(True)
        self.phone_adv_btn.setCursor(Qt.PointingHandCursor)
        lay.addWidget(self.phone_adv_btn)
        self.phone_advanced = QWidget()
        adv = QVBoxLayout(self.phone_advanced)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.setSpacing(8)
        adv.addWidget(label("Existing phone camera app stream (optional)", "SectionTitle", wrap=True))
        self.phone_preset = QComboBox()
        self.phone_preset.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.phone_preset.setMinimumContentsLength(14)
        for key, info in PHONE_PRESETS.items():
            self.phone_preset.addItem(info["title"], key)
        self.phone_preset.currentIndexChanged.connect(self._phone_changed)
        adv.addWidget(self.phone_preset)
        row = QHBoxLayout()
        self.phone_host = QLineEdit(); self.phone_host.setPlaceholderText("Phone IP, e.g. 192.168.1.50")
        self.phone_port = QSpinBox(); self.phone_port.setRange(1, 65535); self.phone_port.setMaximumWidth(90)
        row.addWidget(self.phone_host, 1); row.addWidget(self.phone_port)
        adv.addLayout(row)
        self.phone_hint = label("", "Faint", wrap=True)
        adv.addWidget(self.phone_hint)
        adv.addWidget(label(
            "These fields are only for existing camera apps that provide a video stream; QR pairing does not use them.",
            "Faint", wrap=True,
        ))
        self.phone_advanced.hide()
        lay.addWidget(self.phone_advanced)
        self.phone_adv_btn.toggled.connect(self._toggle_phone_advanced)
        self._phone_changed()
        return w

    def _toggle_phone_advanced(self, on: bool) -> None:
        self.phone_advanced.setVisible(on)
        self.phone_adv_btn.setText("Hide the other-app fields" if on else "Use another phone camera app instead")

    def _build_network(self) -> QWidget:
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(0, 8, 0, 0); lay.setSpacing(8)
        self.net_url = QLineEdit(); self.net_url.setPlaceholderText("rtsp://192.168.1.20:554/stream1")
        self.net_user = QLineEdit(); self.net_user.setPlaceholderText("Username (optional)")
        self.net_pass = QLineEdit(); self.net_pass.setPlaceholderText("Password (optional)"); self.net_pass.setEchoMode(QLineEdit.Password)
        for f in (self.net_url, self.net_user, self.net_pass):
            lay.addWidget(f)
        lay.addWidget(label("Works with cameras that offer an RTSP (H.264) or HTTP/MJPEG stream. Not every camera does, and automatic "
                            "camera discovery (ONVIF) is not supported. The password is kept in memory only and is never saved or logged.",
                            "Faint", wrap=True))
        return w

    def _phone_changed(self) -> None:
        key = self.phone_preset.currentData()
        info = PHONE_PRESETS.get(key)
        if info:
            self.phone_port.setValue(info["port"])
            self.phone_hint.setText(info["hint"])

    # ------------------------------------------------------------------ cameras
    def scan(self) -> None:
        if self.scan_worker is not None:
            return
        self.camera_combo.clear()
        self.camera_combo.addItem("Scanning for cameras…")
        self.rescan_btn.setEnabled(False)
        self.scan_worker = FuncWorker(self.app.service.discover_cameras)
        self.scan_worker.done.connect(self._scan_done)
        self.scan_worker.error.connect(lambda m: self._scan_done([]))
        self.scan_worker.finished.connect(self._scan_finished)
        self.scan_worker.start()

    def _scan_done(self, cams: list) -> None:
        self.camera_combo.clear()
        if not cams:
            self.camera_combo.addItem("No camera found")
            self.camera_combo.setItemData(0, None)
            return
        for cam in cams:
            self.camera_combo.addItem(cam["label"], cam["index"])

    def _scan_finished(self) -> None:
        self.scan_worker = None
        self.rescan_btn.setEnabled(self.session is None)

    def _build_source(self):
        """Returns (CameraSource, width, height) or raises ValueError with a message for the user."""
        kind = self.kind.current()
        _, w, h = RESOLUTIONS[self.res_combo.currentIndex()]
        if kind == "local":
            index = self.camera_combo.currentData()
            if index is None:
                raise ValueError("No camera selected. Plug one in and press refresh.")
            return CameraSource.local(int(index), self.camera_combo.currentText()), w, h
        try:
            if kind == "phone":
                host = self.phone_host.text().strip()
                if not host:
                    raise ValueError("Enter the phone's IP address shown in the camera app.")
                url = self.app.service.phone_stream_url(self.phone_preset.currentData(), host, self.phone_port.value())
                return CameraSource.stream(url, name=f"Phone {host}"), w, h
            url = validate_stream_url(self.net_url.text())
            return CameraSource.stream(url, self.net_user.text().strip(), self.net_pass.text()), w, h
        except StreamURLError as exc:
            raise ValueError(str(exc)) from None

    def test_connection(self) -> None:
        if self.probe_worker is not None or self.session is not None:
            return
        try:
            source, *_ = self._build_source()
        except ValueError as exc:
            self.test_label.setText(str(exc)); self.test_label.setStyleSheet("color: #D92D20;")
            return
        self.test_label.setText("Testing…"); self.test_label.setStyleSheet("")
        self.test_btn.setEnabled(False)
        self.probe_worker = FuncWorker(self.app.service.probe_camera, source)
        self.probe_worker.done.connect(self._probe_done)
        self.probe_worker.error.connect(lambda m: self._probe_done(None, m))
        self.probe_worker.finished.connect(lambda: (setattr(self, "probe_worker", None), self.test_btn.setEnabled(self.session is None)))
        self.probe_worker.start()

    def _probe_done(self, result, error: str = "") -> None:
        ok = bool(result and result.ok)
        self.test_label.setText(mask_url(error or result.message))
        self.test_label.setStyleSheet("color: #12A150;" if ok else "color: #D92D20;")

    # ------------------------------------------------------------------ run
    def start(self) -> None:
        if self.session is not None or self.start_worker is not None:
            return
        if self.kind.current() == "phone" and self._pairing is not None:
            if self._pairing.frame_received:
                self._start_phone_capture(self._pairing)
            else:
                self.banner.show_message("Start the camera in the PrivARcy Companion app to connect the phone.", "info")
            return
        try:
            source, w, h = self._build_source()
        except ValueError as exc:
            self.banner.show_message(str(exc), "warn")
            return
        self.banner.hide()
        self._set_status("Starting", "info", f"Loading the real-time model and opening {source.display}…")
        self._set_running(True)
        mode = self.mode.current() or "auto"
        self.start_worker = FuncWorker(self.app.service.start_live, source, w, h, 30.0, mode)
        self.start_worker.done.connect(self._started)
        self.start_worker.error.connect(self._start_failed)
        self.start_worker.finished.connect(lambda: setattr(self, "start_worker", None))
        self.start_worker.start()

    def _started(self, session) -> None:
        self.session = session
        self.app.refresh_status()
        if session.state == "error":
            self.banner.show_message(mask_url(session.error or "Could not start the camera."), "danger")
            self.stop(silent=True)
            return
        self.app.set_busy(True)
        self._set_status("Live", "ok", f"{session.source.display} · redacted frames only")
        if session.fixed_zoom_applied is False:
            self.banner.show_message(
                "This camera could not disable automatic zoom. Turn off auto-framing in the camera or Windows settings.",
                "warn",
            )
        if self.pairing_dialog is not None and session.source.kind == "phone":
            self.pairing_dialog.update_status("streaming")
        self._tile_sig = None
        self._last_frame_seq = 0
        self._update_status(session)
        self.timer.start()

    def _start_failed(self, message: str) -> None:
        self.banner.show_message(f"Could not start the camera: {mask_url(message)}", "danger")
        self._set_running(False)
        self._set_status("Error", "danger", "The camera did not start.")
        if self._pairing is not None:
            trusted_devices = (
                self.app.service.paired_phone_devices()
                if hasattr(self.app.service, "paired_phone_devices")
                else []
            )
            if trusted_devices and self.kind.current() == "phone":
                self.app.service.disconnect_phone_devices()
                self._set_status(
                    "Waiting for phone",
                    "info",
                    "The camera stopped. The trusted phone can reconnect without a new QR scan.",
                )
            elif not trusted_devices:
                self._end_phone_pairing()

    def stop(self, silent: bool = False) -> None:
        self.timer.stop()
        had = self.session is not None
        stopped_source = self.session.source.kind if had else None
        recording = self.app.service.stop_live() if had else None
        trusted_devices = (
            self.app.service.paired_phone_devices()
            if hasattr(self.app.service, "paired_phone_devices")
            else []
        )
        preserve_pairing = self._pairing is not None and bool(trusted_devices)
        end_pairing = (
            self._pairing is not None
            and (not had or stopped_source == "phone")
            and not preserve_pairing
        )
        if had and stopped_source == "phone" and preserve_pairing:
            self.app.service.disconnect_phone_devices()
        if end_pairing:
            self.app.service.stop_phone_pairing()
            self._pairing = None
            self.pairing_timer.stop()
        if end_pairing and self.pairing_dialog is not None:
            dialog, self.pairing_dialog = self.pairing_dialog, None
            dialog.close_silently()
        self.pair_button.setEnabled(True)
        self.pair_button.setText("Show Phone QR" if self._pairing is not None else "Connect Phone with QR")
        self.session = None
        if had:
            self.app.set_busy(False)
        self._set_running(False)
        self.canvas.set_frame(None)
        self.canvas.placeholder = "Camera is off"
        self.canvas.update()
        self._clear_tiles()
        self._refresh_paired_devices()
        if not silent:
            self._set_status("Stopped", "neutral", "Stopped." + (" The redacted recording was saved." if recording else ""))
        self._refresh_system_status()
        self._refresh_verification()

    def _set_running(self, running: bool) -> None:
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.f_start.setEnabled(not running)
        self.f_stop.setEnabled(running)
        self.test_btn.setEnabled(not running)
        self.rescan_btn.setEnabled(not running and self.scan_worker is None)
        self.kind.setEnabled(not running)
        self.source_stack.setEnabled(not running)
        if hasattr(self, "pair_button"):
            self.pair_button.setEnabled(
                self._pairing is not None or (not running and self.pairing_worker is None)
            )

    def _set_status(self, text: str, kind: str, detail: str) -> None:
        self.status_pill.set(text, kind)
        self.status_text.setText(detail)

    def _open_recording(self) -> None:
        path = self.app.service.last_live_recording
        if path and Path(path).exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))
        else:
            self.banner.show_message("There is no recording from this run yet.", "info")

    # ------------------------------------------------------------------ live loop
    def _mask_method_changed(self, method: str) -> None:
        if hasattr(self.app.service, "update_settings"):
            self.app.service.update_settings(redaction_method=method)
        if hasattr(self.app, "persist_settings"):
            self.app.persist_settings()
        if hasattr(self.app, "settings_changed"):
            self.app.settings_changed()
        if self.session is not None and hasattr(self.session, "set_redaction_method"):
            self.session.set_redaction_method(method)
        self._refresh_system_status()

    def _ocr_toggled(self, enabled: bool) -> None:
        self.app.service.update_settings(live_ocr_enabled=enabled)
        self.app.persist_settings()
        if self.session is not None and hasattr(self.session, "set_live_ocr_enabled"):
            self.session.set_live_ocr_enabled(enabled)
        self._refresh_system_status()

    def _tick(self) -> None:
        s = self.session
        if s is None:
            return
        if hasattr(s, "latest_frame_if_newer"):
            self._last_frame_seq, frame = s.latest_frame_if_newer(self._last_frame_seq)
        else:
            frame = s.latest_frame()
        faces = s.faces()
        if frame is not None:
            overlays = [Overlay("face", f["bbox"], f["label"], "blurred" if f["blurred"] else "visible", f["face_id"]) for f in faces]
            self.canvas.set_frame(frame, overlays)
        self._refresh_tiles(s)
        self._status_tick += 1
        self._device_refresh_tick += 1
        if self._device_refresh_tick % 25 == 0:
            self._refresh_paired_devices()
        if self._status_tick % 15 == 0:
            self._update_status(s)
        if s.state == "error":
            self.banner.show_message(mask_url(s.error or "The camera session ended."), "danger")
            self.stop(silent=True)
            self._set_status("Error", "danger", "The session stopped. See the message above.")
            self._refresh_system_status(error_text=s.error or "Camera error")

    def _set_status_row(self, key: str, kind: str, text: str) -> None:
        row = self._status_rows.get(key)
        if row is None:
            return
        dot, lbl = row
        dot.set(kind)
        lbl.setText(text)

    def _refresh_system_status(self, st: Optional[dict] = None, error_text: str = "") -> None:
        svc = getattr(self.app, "service", None)
        cfg = getattr(svc, "config", None)
        diag = svc.diagnostics() if (svc is not None and hasattr(svc, "diagnostics")) else {}
        det_diag = diag.get("detector", {})
        ocr_diag = diag.get("ocr", {})
        rt_model_path = (diag.get("models", {}).get("realtime", {}) or {}).get("path", "")
        rt_model_name = Path(rt_model_path).name if rt_model_path else "best1.pt"
        privacy_mode = self.mode.current() if hasattr(self, "mode") else "auto"
        mask_mode = getattr(cfg, "redaction_method", "Blur") if cfg is not None else "Blur"
        if hasattr(self, "mask_mode") and self.mask_mode.current() != mask_mode and mask_mode in ("Blur", "Pixelate", "Solid Mask"):
            self.mask_mode.set_current(mask_mode, emit=False)

        if st is None:
            if error_text:
                self._set_status_row("camera", "danger", f"Error · {mask_url(error_text)}")
            else:
                self._set_status_row("camera", "neutral", "Inactive · Resolution N/A · FPS N/A")
            self._set_status_row("detection", "neutral", f"Inactive · Model: {rt_model_name}")
            dev_str = det_diag.get("device") or "N/A"
            cuda_ready = str(dev_str).startswith("cuda")
            self._set_status_row(
                "gpu", "neutral",
                f"Inactive · Ready: {'CUDA GPU' if cuda_ready else dev_str.upper()}",
            )
            ocr_avail = ocr_diag.get("available")
            if cfg is not None and not getattr(cfg, "live_ocr_enabled", False):
                self._set_status_row("ocr", "neutral", "Inactive (live OCR off)")
            elif ocr_avail is False:
                self._set_status_row("ocr", "warn", f"Unavailable ({ocr_diag.get('reason', 'missing dependencies')})")
            else:
                self._set_status_row("ocr", "neutral", "Inactive (starts with camera)")
            self._set_status_row("privacy", "neutral", f"{privacy_mode.capitalize()} · {mask_mode}")
            self._set_status_row("processing", "neutral", "Inactive · Recording off")
            return

        state = st.get("state", "stopped")
        res = st.get("resolution")
        res_str = f"{res[0]}×{res[1]}" if (res and len(res) >= 2 and res[0] and res[1]) else "N/A"
        fps_val = st.get("fps")
        min_fps = st.get("min_fps")
        fps_str = f"{fps_val:.1f} FPS" if (fps_val is not None and st.get("frames", 0) >= 2) else "N/A"
        if min_fps is not None and st.get("frames", 0) >= 4:
            fps_str += f" (min {min_fps:.1f})"
        cam_ctrl = st.get("camera_controls") or {}
        if cam_ctrl.get("fixed_zoom_applied"):
            fov_note = f" · Zoom fixed ({cam_ctrl.get('zoom_value', 0):.0f})"
        elif cam_ctrl:
            fov_note = " · Auto-zoom driver-controlled"
        else:
            fov_note = ""
        cam_kind = "ok" if state == "live" else ("warn" if state == "reconnecting" else ("danger" if state == "error" else "neutral"))
        self._set_status_row("camera", cam_kind, f"{state.capitalize()} · {res_str} · {fps_str}{fov_note}")

        det_active = bool(st.get("detection_active", False))
        model_name = st.get("model_name") or rt_model_name
        tracks_n = int(st.get("active_tracks", 0))
        held_n = int(st.get("held_tracks", 0))
        if state == "error" or st.get("masked_frames", 0) > 0 and not det_active:
            self._set_status_row("detection", "danger", f"Failed · {model_name}")
        elif det_active:
            held_txt = f", {held_n} held" if held_n else ""
            self._set_status_row("detection", "ok", f"Active · {model_name} · {tracks_n} track(s){held_txt}")
        else:
            self._set_status_row("detection", "neutral", f"Starting · {model_name}")

        device = str(st.get("device") or "N/A")
        cuda_on = bool(st.get("cuda_active", False))
        fp16_on = bool(st.get("fp16_active", False))
        prec = "FP16" if fp16_on else "FP32"
        if state == "live":
            if cuda_on:
                self._set_status_row("gpu", "ok", f"CUDA Active ({device} · {prec})")
            else:
                self._set_status_row("gpu", "warn", f"CPU Fallback ({device} · {prec})")
        else:
            self._set_status_row("gpu", "neutral", f"Inactive ({device})")

        if st.get("ocr_active"):
            self._set_status_row("ocr", "ok", "Active (region-gated)")
        elif not st.get("ocr_enabled"):
            self._set_status_row("ocr", "neutral", "Inactive (off for live speed)")
        else:
            self._set_status_row("ocr", "warn", "Unavailable")

        self._set_status_row(
            "privacy", "ok" if state == "live" else "neutral",
            f"{str(st.get('privacy_mode', privacy_mode)).capitalize()} · {st.get('masking_mode', mask_mode)}",
        )

        yolo_ms = st.get("yolo_ms")
        mask_ms = st.get("masking_ms")
        rec_on = bool(st.get("recording_active", False))
        timing = []
        if yolo_ms is not None:
            timing.append(f"YOLO {yolo_ms:.1f} ms")
        if mask_ms is not None:
            timing.append(f"Mask {mask_ms:.1f} ms")
        proc_txt = ("Active" if state == "live" else state.capitalize())
        if timing:
            proc_txt += " · " + " · ".join(timing)
        proc_txt += " · Recording" if rec_on else " · Not recording"
        self._set_status_row("processing", "ok" if state == "live" else "neutral", proc_txt)

    def _update_status(self, s) -> None:
        st = s.status()
        self.stats["fps"].set_value(f"{st['fps']:.1f}" if st.get("frames", 0) >= 2 else "N/A")
        self.stats["latency"].set_value("N/A" if st["latency_ms"] is None else f"{st['latency_ms']:.0f}")
        self.stats["inference"].set_value("N/A" if st["inference_ms"] is None else f"{st['inference_ms']:.0f}")
        self.stats["dropped"].set_value(str(st["dropped_frames"]))
        self.stats["redactions"].set_value(str(s.stats["redacted"]))
        self.focus_stats.setText(f"{st['fps']:.1f} FPS  ·  {'N/A' if st['latency_ms'] is None else format(st['latency_ms'], '.0f')} ms  ·  {st['dropped_frames']} dropped")
        self._refresh_system_status(st)
        if st["state"] == "reconnecting":
            self._set_status("Reconnecting", "warn", "The stream dropped. Trying to reconnect…")
        elif st["state"] == "live":
            extra = f" · {st['masked_frames']} frames masked after errors" if st["masked_frames"] else ""
            self._set_status("Live", "ok", f"{st['source']} · redacted frames only{extra}")

    # ------------------------------------------------------------------ faces
    def _mode_changed(self, key: str) -> None:
        self.mode_help.setText(MODE_HELP[FaceMode.parse(key)])
        self.app.settings.setValue("default_face_mode", key)
        self.app.default_face_mode = key
        if self.session is not None:
            self.session.set_face_mode(key)
            self._tile_sig = None
        self._refresh_system_status(self.session.status() if self.session is not None else None)

    def _canvas_clicked(self, x: float, y: float) -> None:
        if self.session is None:
            return
        overlay = self.canvas.overlay_at(x, y)
        if overlay is not None and overlay.face_id:
            self.session.toggle_face(overlay.face_id)

    def _tile_clicked(self, face_id: str) -> None:
        if self.session is not None:
            self.session.toggle_face(face_id)
            self._tile_sig = None

    def _clear_tiles(self) -> None:
        clear_layout(self.tiles_grid)
        self._tiles.clear()
        self._tile_sig = None
        self.no_faces.show()

    def _refresh_tiles(self, session) -> None:
        policy = session.face_policy
        if policy is None:
            return
        idents = policy.book.identities()
        sig = (tuple(i.face_id for i in idents), tuple(policy.decide(i.face_id)[0] for i in idents), policy.mode)
        if sig == self._tile_sig:
            return
        self._tile_sig = sig
        if [i.face_id for i in idents] != list(self._tiles):
            clear_layout(self.tiles_grid)
            self._tiles.clear()
            thumbs = session.face_thumbnails()
            for n, ident in enumerate(idents):
                tile = FaceTile(ident.face_id, ident.label, bgr_to_pixmap(thumbs[ident.face_id]) if ident.face_id in thumbs else None)
                tile.clicked.connect(self._tile_clicked)
                self._tiles[ident.face_id] = tile
                self.tiles_grid.addWidget(tile, n // 2, n % 2)
        self.no_faces.setVisible(not idents)
        mode = policy.mode
        for fid, tile in self._tiles.items():
            blur, _ = policy.decide(fid)
            if mode == FaceMode.AUTO:
                tile.set_state("blurred" if blur else "visible", "Will be blurred" if blur else "Kept visible")
            else:
                tile.set_state("blurred" if blur else "", "Will be blurred" if blur else "Stays visible")

    # ------------------------------------------------------------------ verification
    def _refresh_verification(self) -> None:
        data = self.app.service.live_measurements()
        if data:
            m = data[-1]

            resolution = m.get("resolution", [0, 0])

            if resolution is None:
                resolution = [0, 0]
            elif isinstance(resolution, dict):
                w = resolution.get("width", 0)
                h = resolution.get("height", 0)
            else:
                if hasattr(resolution, "ravel"):
                    resolution = resolution.ravel().tolist()

                try:
                    w, h = list(resolution)[:2]
                except (TypeError, ValueError):
                    w, h = 0, 0
                    
            self.verify_text.setText(f"Last measured session: {m['when']}  ·  {m['frames']} frames at {w}×{h}  ·  {m['avg_fps']} FPS  ·  "
                                     f"{m['latency_ms']} ms latency  ·  OCR {'on' if m.get('ocr') else 'off'}")
        else:
            self.verify_text.setText("No measured session yet. Run the camera for a few seconds; real numbers are recorded here.")
        self.open_rec_btn.setEnabled(bool(self.app.service.last_live_recording))

    def _connect_phone(self) -> None:
        if self.pairing_worker is not None:
            return
        if self._pairing is not None:
            if self.session is None:
                self.kind.set_current("phone")
            self._show_phone_pairing_dialog(self._pairing)
            return
        if self.session is not None:
            return
        self.kind.set_current("phone")
        self.banner.hide()
        self.pair_button.setEnabled(False)
        self._set_status("Starting", "info", "Starting the secure local pairing service…")
        self.pairing_worker = FuncWorker(self.app.service.start_phone_pairing)
        self.pairing_worker.done.connect(self._phone_pairing_ready)
        self.pairing_worker.error.connect(self._phone_pairing_failed)
        self.pairing_worker.finished.connect(lambda: setattr(self, "pairing_worker", None))
        self.pairing_worker.start()

    def _phone_pairing_ready(self, pairing) -> None:
        self._pairing = pairing
        self._show_phone_pairing_dialog(pairing)
        self.pairing_timer.start()
        self.pair_button.setText("Show Phone QR")
        self.pair_button.setEnabled(True)
        title, kind, detail = PAIRING_STATES["waiting_for_phone"]
        self._set_status(title, kind, detail)
        self._refresh_paired_devices()

    def _show_phone_pairing_dialog(self, pairing) -> None:
        if self.pairing_dialog is None:
            self.pairing_dialog = PhonePairingDialog(pairing, self)
            self.pairing_dialog.regenerate.connect(self._regenerate_phone_pairing)
            self.pairing_dialog.disconnect_requested.connect(self._end_phone_pairing)
        else:
            self.pairing_dialog.set_pairing(pairing)
        self.pairing_dialog.show()
        self.pairing_dialog.raise_()
        self.pairing_dialog.activateWindow()

    def _phone_pairing_failed(self, message: str) -> None:
        self.pair_button.setEnabled(True)
        self.pair_button.setText("Connect Phone with QR")
        self.banner.show_message(f"Could not start phone pairing: {message}", "danger")
        self._set_status("Error", "danger", "The local phone-pairing service did not start.")

    def _regenerate_phone_pairing(self) -> None:
        if self.session is not None:
            self.stop(silent=True)
        else:
            self.app.service.stop_phone_pairing()
            self._pairing = None
        self.pairing_timer.stop()
        self._connect_phone()

    def _poll_phone_pairing(self) -> None:
        pairing = self._pairing
        if pairing is None:
            self.pairing_timer.stop()
            return
        state = pairing.status
        if self.pairing_dialog is not None:
            self.pairing_dialog.update_status(state)
        if (pairing.frame_received and self.kind.current() == "phone"
                and self.session is None and self.start_worker is None):
            self._start_phone_capture(pairing)
        if (state in ("phone_connected", "permission_required", "camera_ready")
                and (self.session is None or self.session.source.kind == "phone")):
            title, kind, detail = PAIRING_STATES[state]
            self._set_status(title, kind, detail)
        elif (state == "streaming" and self.kind.current() == "phone"
                and self.session is None and self.start_worker is None):
            self._set_status("Streaming", "ok", "Phone video is arriving; starting local redaction…")
        elif state == "waiting_for_phone":
            if self.session is not None and self.session.source.kind == "phone":
                self.stop(silent=True)
            trusted_devices = (
                self.app.service.paired_phone_devices()
                if hasattr(self.app.service, "paired_phone_devices")
                else []
            )
            if trusted_devices:
                self.pair_button.setText("Show Phone QR")
                self.pair_button.setEnabled(True)
                if self.session is None or self.session.source.kind == "phone":
                    self._set_status(
                        "Waiting for phone",
                        "info",
                        "Connect the trusted phone and tap Start Camera when ready.",
                    )
        elif state in ("connection_lost", "pairing_expired", "disconnected", "connection_error"):
            title, kind, detail = PAIRING_STATES[state]
            trusted_devices = (
                self.app.service.paired_phone_devices()
                if hasattr(self.app.service, "paired_phone_devices")
                else []
            )
            if trusted_devices:
                if self.session is not None and self.session.source.kind == "phone":
                    self.stop(silent=True)
                self.pair_button.setText("Show Phone QR")
                self.pair_button.setEnabled(True)
                if self.session is None or self.session.source.kind == "phone":
                    self._set_status(
                        "Waiting for phone",
                        "info",
                        "The trusted phone can reconnect securely; no new QR scan is required.",
                    )
                self._refresh_paired_devices()
                return
            if self.session is not None and self.session.source.kind == "phone":
                self.stop(silent=True)
            else:
                self.app.service.stop_phone_pairing()
                self._pairing = None
                self.pairing_timer.stop()
                self.pair_button.setEnabled(True)
                self.pair_button.setText("Connect Phone with QR")
            if self.pairing_dialog is not None:
                self.pairing_dialog.update_status(state)
            if state in ("connection_lost", "connection_error"):
                self.banner.show_message(detail, "danger")
            if self.session is None or self.session.source.kind == "phone":
                self._set_status(title, kind, detail)

    def _start_phone_capture(self, pairing) -> None:
        self._set_running(True)
        mode = self.mode.current() or "auto"
        source = CameraSource(kind="phone", name="Phone camera")
        _, width, height = RESOLUTIONS[self.res_combo.currentIndex()]
        self.start_worker = FuncWorker(
            self.app.service.start_live, source, width, height, 30.0, mode,
            capture_factory=lambda _source: pairing.capture,
        )
        self.start_worker.done.connect(self._started)
        self.start_worker.error.connect(self._start_failed)
        self.start_worker.finished.connect(lambda: setattr(self, "start_worker", None))
        self.start_worker.start()

    def _end_phone_pairing(self) -> None:
        if self._pairing is None:
            return
        trusted_devices = (
            self.app.service.paired_phone_devices()
            if hasattr(self.app.service, "paired_phone_devices")
            else []
        )
        if self.session is not None and self.session.source.kind == "phone":
            self.stop(silent=True)
        elif trusted_devices:
            self.app.service.disconnect_phone_devices()
        if not trusted_devices:
            self.app.service.stop_phone_pairing()
            self._pairing = None
            self.pairing_timer.stop()
        if self.pairing_dialog is not None:
            self.pairing_dialog = None
        self.pair_button.setEnabled(True)
        self.pair_button.setText(
            "Show Phone QR" if trusted_devices else "Connect Phone with QR"
        )
        if self.session is not None and self.session.source.kind != "phone":
            self._set_status("Live", "ok", f"{self.session.source.display} · redacted frames only")
        elif trusted_devices:
            self._set_status(
                "Disconnected",
                "neutral",
                "Phone disconnected. Trusted phones can reconnect without scanning a new QR code.",
            )
        else:
            self._set_status(
                "Disconnected",
                "neutral",
                "Phone disconnected. Trusted phones can reconnect without scanning a new QR code.",
            )
        self._refresh_paired_devices()

    def _refresh_paired_devices(self) -> None:
        service = self.app.service
        if not hasattr(service, "paired_phone_devices"):
            return
        devices = service.paired_phone_devices()
        selected_id = self.paired_device_combo.currentData()
        self.paired_device_combo.blockSignals(True)
        self.paired_device_combo.clear()
        for device in devices:
            state = "Connected" if device["connected"] else "Paired"
            self.paired_device_combo.addItem(
                f"{device['name']} · {state}", device["device_id"]
            )
        if selected_id:
            index = self.paired_device_combo.findData(selected_id)
            if index >= 0:
                self.paired_device_combo.setCurrentIndex(index)
        self.paired_device_combo.blockSignals(False)
        self.revoke_device_btn.setEnabled(bool(devices))
        self.paired_device_status.setText(
            f"{len(devices)} trusted phone{'s' if len(devices) != 1 else ''}. "
            "Only one phone video stream can be active at a time."
            if devices
            else "Pair a phone to save it for future connections."
        )

    def _revoke_selected_phone(self) -> None:
        device_id = self.paired_device_combo.currentData()
        if not device_id:
            return
        if self.session is not None and self.session.source.kind == "phone":
            self.stop(silent=True)
        try:
            if not self.app.service.revoke_phone_device(device_id):
                self.banner.show_message("That phone pairing was already removed.", "info")
        except (OSError, RuntimeError, ValueError) as exc:
            self.banner.show_message(f"Could not revoke the phone pairing: {exc}", "danger")
        self._refresh_paired_devices()
        self._set_status("Disconnected", "neutral", "The selected phone pairing was revoked.")

    # ------------------------------------------------------------------ full view (layout only)
    def _fit_canvas(self) -> None:
        """Picture height follows the window: generous by default, as large as fits (controls still visible) in full view."""
        vp = self.scroll.viewport().height()
        if self._full:
            self.canvas.setMinimumHeight(max(380, vp - (175 if self._fullscreen else 290)))
            self.canvas.setMaximumHeight(16777215)
        else:
            self.canvas.setMinimumHeight(400)
            self.canvas.setMaximumHeight(max(560, min(760, int(vp * 0.58))))

    def set_full_view(self, on: bool, fullscreen: bool = False) -> None:
        """Give the picture the whole page (and optionally the whole screen). The session itself is untouched."""
        if on == self._full and (not on or fullscreen == self._fullscreen):
            return
        self._full, self._fullscreen = on, bool(on and fullscreen)
        if self._fullscreen:
            self.scroll.column.setMaximumWidth(16777215)
            self.scroll.outer_layout.setContentsMargins(0, 0, 0, 0)
            self.body.setSpacing(0)
            self.preview_card.layout.setContentsMargins(0, 0, 0, 0)
            self.preview_card.setObjectName("LiveFullscreenCard")
        else:
            self.scroll.column.setMaximumWidth(MAX_CONTENT_WIDTH)
            self.scroll.outer_layout.setContentsMargins(32, 28, 32, 32)
            self.body.setSpacing(self._body_spacing)
            self.preview_card.layout.setContentsMargins(18, 16, 18, 18)
            self.preview_card.setObjectName("Card")
        self.canvas.set_cover(self._fullscreen)
        self.preview_card.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Expanding if on else QSizePolicy.Preferred,
        )
        self._left_layout.setStretchFactor(self.preview_card, 1 if on else 0)
        self.right_host.setVisible(not on)
        for w in (*self.stats.values(), self.system_status_card, self.verify):
            w.setVisible(not on)
        header = []
        fx._collect(self.header_row, header)
        for w in header:
            w.setVisible(not (on and self._fullscreen))
        self.focus_bar.setVisible(on)
        self.fullscreen_btn.setVisible(not on)
        self._label_buttons()
        self._esc.setEnabled(on)
        self.app.set_focus_window(self._fullscreen)
        self._fit_canvas()
        if on:
            fx.fade_in(self.canvas, 260)

    def _label_buttons(self) -> None:
        """Icon-only on narrow windows (so nothing overflows), labelled when there is room."""
        wide = self.width() >= 1500
        self.fullscreen_btn.setText("Fullscreen" if wide else "")
        self.fullscreen_btn.setToolTip("Fullscreen: fill the whole screen (Esc to exit)")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._label_buttons()
        self._fit_canvas()

    def hideEvent(self, event) -> None:
        if getattr(self, "_full", False):
            self.set_full_view(False)
        super().hideEvent(event)

    def on_show(self) -> None:
        self._refresh_system_status(self.session.status() if self.session is not None else None)
        self._refresh_verification()
        self._refresh_paired_devices()
        if self.session is None and self.camera_combo.count() <= 1:
            self.scan()

    def shutdown(self) -> None:
        self.stop(silent=True)
        self.pairing_timer.stop()
        for w in (self.scan_worker, self.start_worker, self.probe_worker, self.pairing_worker):
            if w is not None and w.isRunning():
                w.wait(3000)
