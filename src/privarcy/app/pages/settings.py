"""Settings: only options that actually change backend behaviour, plus real system status."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import theme
from ..sound_feedback import saved_sound_volume
from ..widgets import Banner, Card, Page, Pill, StatusDot, ToggleSwitch, button, clear_layout, human_bytes, label


def row(title: str, widget, hint: str = "") -> QWidget:
    w = QWidget()
    w.setMinimumWidth(0)
    w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 4, 0, 4)
    col = QVBoxLayout()
    col.setSpacing(1)
    col.addWidget(label(title, wrap=True))
    if hint:
        col.addWidget(label(hint, "Faint", wrap=True))
    lay.addLayout(col, 1)
    lay.addWidget(widget)
    return w


class SettingsPage(Page):
    def __init__(self, app) -> None:
        super().__init__("Settings", "Interface, processing and privacy preferences.")
        self.app = app
        self.banner = Banner()
        self.body.addWidget(self.banner)

        # ---- policy (read only)
        pol = Card("Confidence policy")
        pol.add(label("HIGH ≥ 0.80 → redacted automatically   ·   MEDIUM 0.50–0.80 → human review   ·   LOW < 0.50 → not redacted on its own "
                      "(counted and reported as an uncertainty warning).", "Muted", wrap=True))
        pol.add(label("These thresholds are fixed project policy. Review decisions are logged for history and do not change thresholds or model weights.", "Faint", wrap=True))
        self.body.addWidget(pol)

        # ---- redaction & privacy
        priv = Card("Redaction and privacy")
        self.method = QComboBox()
        self.method.addItems(["Blur", "Pixelate", "Solid Mask"])
        priv.add(row("Default redaction style", self.method))
        self.face_mode = QComboBox()
        self.face_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.face_mode.setMinimumContentsLength(42)
        self.face_mode.setMaximumWidth(520)
        self.face_mode.addItem("Auto blur: everyone, you keep chosen faces visible", "auto")
        self.face_mode.addItem("Blur selected faces only", "selected")
        priv.add(row("Default face mode", self.face_mode, "Used when you open a video or the live camera. You can change it on each screen."))
        self.screen_policy = QComboBox()
        self.screen_policy.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.screen_policy.setMinimumContentsLength(42)
        self.screen_policy.setMaximumWidth(520)
        self.screen_policy.addItem("Redact the whole screen (conservative)", "redact_all")
        self.screen_policy.addItem("Redact only sensitive text on screens (needs OCR)", "ocr_only")
        priv.add(row("Screens", self.screen_policy, "Text-only mode falls back to redacting the whole screen if OCR is unavailable."))
        self.hold = ToggleSwitch()
        priv.add(row("Keep redacting briefly if a detection is missed", self.hold, "A redacted object stays covered for up to 5 missed frames (track lifetime) so one missed detection does not expose it."))
        self.smooth = QSlider(Qt.Horizontal)
        self.smooth.setRange(1, 15)
        self.smooth.setFixedWidth(180)
        self.smooth_val = label("")
        self.smooth.valueChanged.connect(lambda v: self.smooth_val.setText(f"{v} frames"))
        sw = QWidget()
        sl = QHBoxLayout(sw)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.addWidget(self.smooth)
        sl.addWidget(self.smooth_val)
        priv.add(row("Temporal smoothing (EMA window)", sw, "Steadies boxes between frames. Tracks match at IoU ≥ 0.50."))
        self.body.addWidget(priv)

        # ---- interface feedback
        feedback = Card("Interface feedback")
        self.hover_sounds = ToggleSwitch()
        self.click_sounds = ToggleSwitch()
        self.hover_sounds.toggled.connect(self._hover_sounds_changed)
        self.click_sounds.toggled.connect(self._click_sounds_changed)
        feedback.add(row("Button hover sounds", self.hover_sounds, "Turn hover sounds on or off."))
        feedback.add(row("Button click sounds", self.click_sounds, "Turn click sounds on or off."))
        self.body.addWidget(feedback)

        # ---- detection classes
        cls = Card("Detection classes")
        self.class_boxes = {}
        for key, text in (("face", "Faces"), ("id_card", "ID cards"), ("credit_card", "Payment cards"), ("screen", "Screens"),
                          ("license_plate", "License plates")):
            cb = ToggleSwitch()
            self.class_boxes[key] = cb
            cls.add(row(text, cb))
        cls.add(label("Sensitive text is controlled by the OCR switch below. A class that is off is neither detected nor redacted.", "Faint", wrap=True))
        self.body.addWidget(cls)
        self.sections = {"classes": cls, "redaction": priv, "thresholds": pol, "interface": feedback}

        # ---- detection models
        models = Card("Detection models")
        self.offline_model = QLineEdit()
        models.add(row("Offline video and image model", self._model_picker(self.offline_model),
                       "Used for recorded videos and still images. Weights load only when that workflow starts."))
        self.realtime_model = QLineEdit()
        models.add(row("Real-time camera model", self._model_picker(self.realtime_model),
                       "Used for live camera sessions. Choose a smaller model for higher preview speed if needed."))
        self.body.addWidget(models)
        self.sections["models"] = models

        # ---- text / OCR
        ocr = Card("Sensitive text (OCR)")
        self.ocr_enabled = ToggleSwitch()
        ocr.add(row("Enable printed and handwritten text OCR", self.ocr_enabled))
        self.printed_status = label("", "Muted", wrap=True)
        ocr.add(self.printed_status)
        self.handwritten_status = label("", "Muted", wrap=True)
        ocr.add(self.handwritten_status)
        self.ocr_status = label("", "Muted", wrap=True)
        ocr.add(self.ocr_status)
        ocr.add(label("Text detection: PaddleOCR when installed; otherwise the OpenCV line detector. "
                      "Text regions are scanned across the frame, not only inside YOLO objects.", "Faint", wrap=True))
        self.body.addWidget(ocr)

        # ---- live
        live = Card("Live camera")
        self.interval = QSpinBox()
        self.interval.setRange(1, 10)
        live.add(row("Run detection every N frames", self.interval, "Higher = faster but boxes are held between detections. 1 = every frame."))
        self.live_ocr = ToggleSwitch()
        live.add(row("Read sensitive text in live video", self.live_ocr, "OCR runs off the UI thread and may reduce preview FPS on CPU."))
        self.body.addWidget(live)
        self.sections["camera"] = live

        row_btn = QHBoxLayout()
        self.save_btn = button("Save settings", "Primary", callback=self.save)
        row_btn.addWidget(self.save_btn)
        row_btn.addStretch()
        w = QWidget()
        w.setLayout(row_btn)
        self.body.addWidget(w)

        # ---- storage
        self.storage_card = Card("Storage")
        self.storage_box = QVBoxLayout()
        self.storage_card.add(self.storage_box)
        self.body.addWidget(self.storage_card)
        self.sections["storage"] = self.storage_card

        # ---- system status
        self.sys_card = Card("System status")
        self.sys_box = QVBoxLayout()
        self.sys_box.setSpacing(8)
        self.sys_card.add(self.sys_box)
        self.body.addWidget(self.sys_card)
        self.sections["engines"] = models

        # ---- capabilities
        cap = Card("Capabilities and known limits")
        for text, kind, state in (
            ("Signature detection", "neutral", "Unavailable — not a model class and not in project scope."),
            ("Moving / blurred faces", "warn", "Detected by YOLO; very small or heavily blurred faces can still be missed. Evaluate on your footage."),
            ("Recognising the same person", "warn", "Uses ArcFace (InsightFace) when installed, with a HOG baseline fallback. In Auto mode an unrecognised face is blurred (the safe side)."),
            ("Camera support", "warn", "USB/built-in cameras and phone or network cameras that offer RTSP or HTTP/MJPEG streams. Not every camera is compatible."),
            ("Text outside YOLO regions", "neutral", "Scanned by the OCR text detector across each processed frame."),
            ("Model retraining from corrections", "neutral", "Not performed automatically. Corrections are logged in SQLite for auditing and future evaluation."),
        ):
            r = QHBoxLayout()
            r.addWidget(Pill("limit" if kind == "warn" else "n/a", kind))
            r.addWidget(label(f"{text}: {state}", "Muted", wrap=True), 1)
            holder = QWidget()
            holder.setLayout(r)
            cap.add(holder)
        self.body.addWidget(cap)
        self.sections["privacy"] = cap
        self.body.addStretch()
        self._load()

    # --------------------------------------------------------------- load/save
    def _load(self) -> None:
        c = self.app.service.config
        self.offline_model.setText(self.app.service.model_paths["offline"])
        self.realtime_model.setText(self.app.service.model_paths["realtime"])
        hover_volume = saved_sound_volume(
            self.app.settings, "hover_sound_volume", "hover_sound_enabled", "hover_sounds", 12
        )
        self.hover_sounds.blockSignals(True)
        self.hover_sounds.setChecked(hover_volume > 0)
        self.hover_sounds.blockSignals(False)
        self._apply_hover_volume(hover_volume)
        click_volume = saved_sound_volume(
            self.app.settings, "click_sound_volume", "click_sound_enabled", "click_sounds", 16
        )
        self.click_sounds.blockSignals(True)
        self.click_sounds.setChecked(click_volume > 0)
        self.click_sounds.blockSignals(False)
        self._apply_click_volume(click_volume)
        self.method.setCurrentText(c.redaction_method)
        self.face_mode.setCurrentIndex(max(0, self.face_mode.findData(getattr(self.app, "default_face_mode", "auto"))))
        for key, cb in self.class_boxes.items():
            cb.setChecked(key in c.enabled_classes)
        self.screen_policy.setCurrentIndex(max(0, self.screen_policy.findData(c.screen_policy)))
        self.hold.setChecked(c.hold_missed_detections)
        self.smooth.setValue(c.temporal_smoothing)
        self.smooth_val.setText(f"{c.temporal_smoothing} frames")
        self.ocr_enabled.setChecked(c.ocr_enabled)
        self.interval.setValue(c.detection_interval)
        self.live_ocr.setChecked(c.live_ocr_enabled)

    def _hover_sounds_changed(self, enabled: bool) -> None:
        self.app.settings.setValue("hover_sound_enabled", enabled)
        volume = saved_sound_volume(
            self.app.settings, "hover_sound_volume", "hover_sound_enabled", "hover_sounds", 12
        )
        self._apply_hover_volume(volume)

    def _apply_hover_volume(self, volume: int) -> None:
        feedback = getattr(self.app, "sound_feedback", None)
        if feedback is not None:
            feedback.set_hover_volume(volume)

    def _click_sounds_changed(self, enabled: bool) -> None:
        self.app.settings.setValue("click_sound_enabled", enabled)
        volume = saved_sound_volume(
            self.app.settings, "click_sound_volume", "click_sound_enabled", "click_sounds", 16
        )
        self._apply_click_volume(volume)

    def _apply_click_volume(self, volume: int) -> None:
        feedback = getattr(self.app, "sound_feedback", None)
        if feedback is not None:
            feedback.set_click_volume(volume)

    def save(self) -> None:
        try:
            offline_model = self.offline_model.text().strip()
            realtime_model = self.realtime_model.text().strip()
            self.app.service.configure_models(offline_model, realtime_model)
        except ValueError as exc:
            self.banner.show_message(str(exc), "danger")
            return
        self.app.settings.setValue("offline_model_path", offline_model)
        self.app.settings.setValue("realtime_model_path", realtime_model)
        self.app.service.update_settings(
            redaction_method=self.method.currentText(), enabled_classes={k for k, cb in self.class_boxes.items() if cb.isChecked()},
            screen_policy=self.screen_policy.currentData(), hold_missed_detections=self.hold.isChecked(),
            temporal_smoothing=self.smooth.value(), ocr_enabled=self.ocr_enabled.isChecked(),
            detection_interval=self.interval.value(), live_ocr_enabled=self.live_ocr.isChecked(),
        )
        self.app.default_face_mode = self.face_mode.currentData()
        self.app.settings.setValue("default_face_mode", self.app.default_face_mode)
        self.app.persist_settings()
        self.app.settings_changed()
        self.banner.show_message("Settings saved.", "ok")
        self._status()

    @staticmethod
    def _model_picker(edit: QLineEdit) -> QWidget:
        holder = QWidget()
        layout = QHBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(edit, 1)
        layout.addWidget(button("Browse", "", callback=lambda: SettingsPage._browse_model(edit)))
        return holder

    @staticmethod
    def _browse_model(edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(
            edit, "Select detection model weights", edit.text(), "Model weights (*.pt);;All files (*)"
        )
        if path:
            edit.setText(path)

    def focus_section(self, key: str) -> None:
        card = self.sections.get(key)
        if card is not None:
            self.scroll.ensureWidgetVisible(card, 0, 40)

    # ------------------------------------------------------------------ status
    def on_show(self) -> None:
        self._load()
        self._status()

    def _clear_d3(self) -> None:
        st = self.app.service.storage
        freed = 0
        for job in st.list_jobs(1000):
            if job.pending_review == 0 and st.release_job_frames(job.job_id):
                freed += 1
        self.banner.show_message(f"Cleared temporary frames for {freed} finished job(s). Frames still awaiting review were kept.", "ok")
        self._status()

    def _status(self) -> None:
        svc = self.app.service
        diag = svc.diagnostics()
        ocr = diag["ocr"]
        status = "disabled" if not svc.config.ocr_enabled else (
            "ready" if ocr["loaded"] else "ready to load on first use" if ocr["available"] else "unavailable"
        )
        text_detector = ocr.get("text_detector", {})
        detector_detail = text_detector.get("state", "unknown")
        if text_detector.get("reason"):
            detector_detail += f": {text_detector['reason']}"
        self.ocr_status.setText(
            f"OCR processing status: {status} · text detector: {diag['ocr']['localizer']} ({detector_detail})"
            + (f" · {ocr['reason']}" if not ocr["available"] else "")
        )
        self.ocr_status.setStyleSheet(
            f"color: {theme.OK if svc.config.ocr_enabled and ocr['available'] else theme.WARN};"
        )
        recognizers = ocr.get("recognizers", {})
        for name, display, widget in (
            ("printed", "Printed text recognition", self.printed_status),
            ("handwritten", "Handwritten text recognition", self.handwritten_status),
        ):
            model = recognizers.get(name, {})
            if model.get("loaded"):
                model_state = "loaded"
            elif model.get("error"):
                model_state = "unavailable: " + model["error"]
            else:
                model_state = "loads on first use" if ocr["available"] else "unavailable"
            widget.setText(f"{display}: {model_state} · {model.get('model', 'model status unavailable')}")

        clear_layout(self.storage_box)
        for k, v in diag["storage"].items():
            mono = label(f"{k}:  {v}", "Mono", wrap=True)
            mono.setMinimumWidth(0)
            mono.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            self.storage_box.addWidget(mono)
        usage = svc.storage.d3_usage_bytes()
        r = QHBoxLayout()
        r.addWidget(label(f"Temporary frames (D3) in use: {human_bytes(usage)}. Deleted automatically after review or {svc.storage.d3_retention_days:.0f} days.", "Muted", wrap=True), 1)
        r.addWidget(button("Clear finished", "", callback=self._clear_d3))
        w = QWidget()
        w.setMinimumWidth(0)
        w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        w.setLayout(r)
        self.storage_box.addWidget(w)

        clear_layout(self.sys_box)
        det, fr, cv = diag["detector"], diag["face_recognition"], diag["opencv"]
        offline_model, realtime_model = diag["models"]["offline"], diag["models"]["realtime"]
        lines = [
            ("ok" if offline_model["loaded"] else "warn", "Offline YOLO", "loaded" if offline_model["loaded"] else "loads when an offline job starts"),
            ("ok" if realtime_model["loaded"] else "warn", "Real-time YOLO", "loaded" if realtime_model["loaded"] else "loads when a camera session starts"),
            ("ok" if det["loaded"] else "warn", "Offline detector classes", f"{', '.join(det['classes'].values()) or 'not loaded'} · device: {det['device']}"),
            ("ok" if ocr["available"] else "warn", "OCR", ocr["model"] + ("" if ocr["available"] else f" — {ocr['reason']}")),
            ("ok" if fr["loaded"] else "neutral", "Face detection", (", ".join(fr["backends"]) if fr["loaded"] else "loads with detector") + f" · embedding: {fr.get('embedding', 'HOG')}"),
            ("ok" if cv["has_cascade"] else "warn", "OpenCV", f"{cv['version']}  ·  Haar cascade {'available' if cv['has_cascade'] else 'NOT available (YOLO face boxes are used instead)'}"),
            ("ok", "Rules", f"active version v{diag['rules']['active_version']}"),
        ]
        for kind, name, detail in lines:
            rr = QHBoxLayout()
            rr.addWidget(StatusDot(kind))
            rr.addWidget(label(name))
            rr.addWidget(label(detail, "Faint", wrap=True), 1)
            holder = QWidget()
            holder.setMinimumWidth(0)
            holder.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            holder.setLayout(rr)
            self.sys_box.addWidget(holder)
        for w_ in det["warnings"] + fr["notes"]:
            b = Banner()
            b.show_message(w_, "warn")
            self.sys_box.addWidget(b)
