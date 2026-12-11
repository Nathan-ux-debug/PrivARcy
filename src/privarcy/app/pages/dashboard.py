"""Dashboard: hero + upload action, quick actions, real status, recent jobs, pending review."""

from __future__ import annotations

import time

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .. import fx, theme
from ..icons import make_pixmap
from ..widgets import Card, EmptyState, Page, Pill, StatusDot, button, clear_layout, hline, label


class ClickableFrame(QFrame):
    """A frame that behaves like a big button: hover highlight + clicked signal."""
    clicked = pyqtSignal()

    def __init__(self, name: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName(name)
        self.setCursor(Qt.PointingHandCursor)
        self.setProperty("hot", False)

    def _hot(self, on: bool) -> None:
        self.setProperty("hot", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def enterEvent(self, e) -> None:
        self._hot(True)
        super().enterEvent(e)

    def leaveEvent(self, e) -> None:
        self._hot(False)
        super().leaveEvent(e)

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and self.rect().contains(e.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)


def icon_badge(name: str, size: int = 56, glyph: int = 28) -> QLabel:
    badge = QLabel()
    badge.setFixedSize(size, size)
    badge.setAlignment(Qt.AlignCenter)
    badge.setPixmap(make_pixmap(name, "#FFFFFF", glyph))
    badge.setStyleSheet(f"background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #8A6CFF, stop:1 #5B3DF5); border-radius: {size // 3}px;")
    return badge


class DashboardPage(Page):
    def __init__(self, app) -> None:
        super().__init__("", "")
        self.app = app
        # Dashboard replaces the standard header with a centred hero (like the reference).
        clear_layout(self.header_row)
        self.body.removeItem(self.header_row)
        self.body.setSpacing(22)

        hero = QVBoxLayout()
        hero.setSpacing(8)
        hero.setContentsMargins(0, 18, 0, 0)
        title = label("How do you want to protect privacy?", "HeroTitle", wrap=True)
        title.setAlignment(Qt.AlignCenter)
        title.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        sub_row = QHBoxLayout()
        sub_row.setContentsMargins(0, 0, 0, 0)
        sub_row.addStretch(1)
        sub = label("Detect and redact faces, ID and payment cards, screens, plates and sensitive text in recorded "
                    "video or a live camera. Everything runs locally.", "HeroSub", wrap=True)
        sub.setAlignment(Qt.AlignCenter)
        sub.setMaximumWidth(640)
        sub.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        sub_row.addWidget(sub, 8)
        sub_row.addStretch(1)
        hero.addWidget(title)
        hero.addLayout(sub_row)
        self.body.addLayout(hero)

        modes = QHBoxLayout()
        modes.setSpacing(20)
        modes.addWidget(self._mode_card(
            "Offline · Recorded video", "Pick a video file, choose who to blur, preview the result, then process it into a redacted copy.",
            self._offline_body(), "Browse files", "folder", self._browse), 1)
        modes.addWidget(self._mode_card(
            "Realtime · Live camera", "Use a webcam, a phone or a network camera. Only redacted frames are shown or recorded.",
            self._realtime_body(), "Choose camera source", "camera", lambda: app.navigate("Live Camera")), 1)
        mode_host = QWidget()
        mode_host.setLayout(modes)
        mode_host.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.body.addWidget(mode_host, 1)                  # the two mode cards take all spare height
        self.setAcceptDrops(True)

        # lower panel: recent jobs | status
        panel = Card(padding=22)
        panel.setMinimumWidth(0)
        panel.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        cols = QHBoxLayout()
        cols.setSpacing(24)
        left = QVBoxLayout()
        lh = QHBoxLayout()
        lh.addWidget(label("Recent jobs", "SectionTitle"))
        lh.addStretch()
        lh.addWidget(button("See all", "Ghost", callback=lambda: app.navigate("History & Outputs")))
        left.addLayout(lh)
        self.jobs_box = QVBoxLayout()
        self.jobs_box.setSpacing(0)
        left.addLayout(self.jobs_box)
        left.addStretch()
        cols.addLayout(left, 3)
        div = QFrame()
        div.setObjectName("VDivider")
        cols.addWidget(div)
        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(label("Pipeline status", "SectionTitle"))
        self.status_box = QVBoxLayout()
        self.status_box.setSpacing(9)
        right.addLayout(self.status_box)
        right.addSpacing(6)
        right.addWidget(hline())
        right.addSpacing(2)
        rh = QHBoxLayout()
        rh.addWidget(label("Pending review", "SectionTitle"))
        rh.addStretch()
        rh.addWidget(button("Open", "Ghost", callback=lambda: app.navigate("Review Queue")))
        right.addLayout(rh)
        self.review_label = label("", "Muted", wrap=True)
        right.addWidget(self.review_label)
        right.addStretch()
        cols.addLayout(right, 2)
        panel.add(cols)
        self.body.addWidget(panel)
        self.body.addStretch()

    # ------------------------------------------------------------------
    def _mode_card(self, title: str, desc: str, body: QWidget, button_text: str, icon: str, callback) -> QWidget:
        card = Card(padding=22)
        card.setMinimumWidth(0)
        card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)       # both mode cards share one height and fit high-DPI widths
        head = QHBoxLayout()
        head.setSpacing(14)
        head.addWidget(icon_badge(icon), 0, Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(4)
        text.addWidget(label(title, "ModeTitle", wrap=True))
        text.addWidget(label(desc, "ModeDesc", wrap=True))
        head.addLayout(text, 1)
        card.add(head)
        card.layout.addSpacing(6)
        card.add(body, 1)
        big = button(button_text, "Primary", icon, callback=callback)
        big.setMinimumHeight(46)
        card.add(big)
        fx.lift(card)                                                          # soft shadow that deepens on hover
        holder = QWidget()                                                     # room around the card for its shadow
        holder.setMinimumWidth(0)
        holder.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(4, 2, 4, 22)
        hl.addWidget(card)
        return holder

    def _offline_body(self) -> QWidget:
        zone = ClickableFrame("DropZone")
        zone.setMinimumWidth(0)
        zone.setMinimumHeight(210)
        zone.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        zone.clicked.connect(self._browse)
        lay = QVBoxLayout(zone)
        lay.setContentsMargins(20, 24, 20, 24)
        lay.setSpacing(8)
        lay.addStretch(1)
        ic = QLabel()
        ic.setPixmap(make_pixmap("video", theme.ACCENT, 46))
        ic.setAlignment(Qt.AlignCenter)
        lay.addWidget(ic)
        head = label("Drop a video here", "DropTitle", wrap=True)
        head.setAlignment(Qt.AlignCenter)
        lay.addWidget(head)
        sub = label("or click to browse  ·  MP4, MOV, AVI, MKV, M4V, WEBM, WMV", "Muted", wrap=True)
        sub.setAlignment(Qt.AlignCenter)
        lay.addWidget(sub)
        lay.addStretch(1)
        return zone

    def _realtime_body(self) -> QWidget:
        host = QWidget()
        host.setMinimumWidth(0)
        host.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)
        for key, icon, title, desc in (("local", "camera", "Built-in / USB", "Webcam or capture card"),
                                       ("phone", "phone", "Phone", "Use it as a camera over Wi-Fi"),
                                       ("network", "network", "IP camera", "RTSP or HTTP stream")):
            tile = ClickableFrame("SourceTile")
            tile.setMinimumWidth(0)
            tile.setMinimumHeight(210)
            tile.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
            tile.clicked.connect(lambda k=key: self._open_live(k))
            tl = QVBoxLayout(tile)
            tl.setContentsMargins(8, 20, 8, 20)
            tl.setSpacing(8)
            tl.addStretch(1)
            ic = QLabel()
            ic.setPixmap(make_pixmap(icon, theme.ACCENT, 40))
            ic.setAlignment(Qt.AlignCenter)
            tl.addWidget(ic)
            name = label(title, "TileTitle", wrap=True)
            name.setAlignment(Qt.AlignCenter)
            tl.addWidget(name)
            sub = label(desc, "Faint", wrap=True)
            sub.setAlignment(Qt.AlignCenter)
            tl.addWidget(sub)
            tl.addStretch(1)
            row.addWidget(tile, 1)
        return host

    def _open_live(self, kind: str) -> None:
        live = self.app.pages.get("Live Camera")
        if live is not None and hasattr(live, "kind"):
            live.kind.set_current(kind)
        self.app.navigate("Live Camera")

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.app.open_video(urls[0])

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select a video", "",
                                              "Video files (*.mp4 *.mov *.avi *.mkv *.m4v *.webm *.wmv);;All files (*)")
        if path:
            self.app.open_video(path)

    def on_show(self) -> None:
        svc = self.app.service
        # ---- recent jobs (real manifests)
        clear_layout(self.jobs_box)
        jobs = svc.get_history(5)
        if not jobs:
            self.jobs_box.addWidget(EmptyState("video", "No jobs yet", "Process a video and it will appear here with its real results."))
        for job in jobs:
            row = QFrame()
            row.setObjectName("Row")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(0, 9, 0, 9)
            col = QVBoxLayout()
            col.setSpacing(1)
            name = label(job.source_name, wrap=True)
            name.setStyleSheet("font-weight: 500;")
            col.addWidget(name)
            when = time.strftime("%b %d, %H:%M", time.localtime(job.created_at))
            col.addWidget(label(f"{when}  ·  {job.frames_processed} frames  ·  {job.redactions} redactions", "Faint", wrap=True))
            rl.addLayout(col, 1)
            rl.addWidget(Pill(job.status.capitalize(), theme.STATUS_KIND.get(job.status, "neutral")))
            self.jobs_box.addWidget(row)

        # ---- real status from diagnostics
        diag = svc.diagnostics()
        clear_layout(self.status_box)
        det, ocr, face, red = diag["detector"], diag["ocr"], diag["face_recognition"], diag["redaction"]
        det_ready = det["loaded"] or det.get("realtime_loaded", False)
        det_detail = f"{len(det['classes'])} classes · {det['device']}" if det["loaded"] else "loads on first use"
        face_detail = (
            ", ".join(b.replace("FaceDetector", "").replace("Yolo", "YOLO") or "Haar" for b in face["backends"])
            if face["loaded"]
            else "loads with detector"
        )
        rows = [
            ("YOLO detector", "ok" if det_ready else "neutral", det_detail),
            ("OCR (TrOCR)", "ok" if ocr["available"] else "warn", ("ready" if ocr["loaded"] else "loads on first use") if ocr["available"] else "unavailable"),
            ("Face detection", "ok" if face["loaded"] else "neutral", face_detail),
            ("Redaction", "ok", red["active"]),
        ]
        for name, kind, detail in rows:
            r = QHBoxLayout()
            r.setSpacing(8)
            r.addWidget(StatusDot(kind))
            r.addWidget(label(name))
            r.addStretch()
            detail_lbl = label(detail, "Faint", wrap=True)
            detail_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            r.addWidget(detail_lbl)
            w = QWidget()
            w.setLayout(r)
            self.status_box.addWidget(w)

        ov = svc.overview()
        if ov["pending_review"]:
            self.review_label.setText(f"{ov['pending_review']} detection(s) between 50% and 80% confidence are waiting for a decision.")
        else:
            self.review_label.setText("Nothing waiting. Uncertain detections from your jobs will appear here.")
