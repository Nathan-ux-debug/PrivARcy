"""Review Queue: inspect uncertain (50–80%) detections, confirm or reject.

Confirm = redact this in the output video. Reject = false positive, leave visible.
Both are written to the correction log. Decisions do NOT retrain the detector.
"""

from __future__ import annotations

from PyQt5.QtCore import QSize, Qt, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..widgets import Banner, Card, EmptyState, ImageLabel, Page, Pill, button, clear_layout, label
from ..workers import FuncWorker

CLASS_TEXT = {"face": "Face", "id_card": "ID card", "credit_card": "Payment card", "screen": "Screen",
              "license_plate": "License plate", "sensitive_text": "Sensitive text"}


class ReviewPage(Page):
    def __init__(self, app) -> None:
        super().__init__("Review Queue", "A final human check for the moments that need a second look. Confirm to redact, or dismiss a false alarm.")
        self.app = app
        self.items: list[dict] = []
        self.current: dict | None = None
        self.worker = None
        self._selected_ids: set[str] = set()
        self._review_checks: dict[str, QCheckBox] = {}

        self.banner = Banner()
        self.body.addWidget(self.banner)
        top = QHBoxLayout()
        top.setContentsMargins(2, 0, 2, 4)
        top.setSpacing(10)
        self.job_filter = QComboBox()
        self.job_filter.setMinimumWidth(220)
        self.job_filter.setMinimumHeight(40)
        self.job_filter.setObjectName("ReviewFilter")
        self.job_filter.currentIndexChanged.connect(self._populate)
        top.addWidget(label("FOOTAGE", "Faint"))
        top.addWidget(self.job_filter)
        top.addStretch()
        self.count_pill = Pill("0 pending", "neutral")
        top.addWidget(self.count_pill)
        self.body.addLayout(top)
        selection = QHBoxLayout()
        self.select_all_btn = button("Select all", "", callback=self._toggle_select_all)
        self.confirm_selected_btn = button("Confirm selected", "Primary", callback=lambda: self._decide_selected("confirmed"))
        self.reject_selected_btn = button("Reject selected", "Danger", callback=lambda: self._decide_selected("rejected"))
        for control in (self.select_all_btn, self.confirm_selected_btn, self.reject_selected_btn):
            control.setMinimumWidth(0)
            control.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            selection.addWidget(control)
            control.setVisible(False)
        selection.addStretch()
        self.body.addLayout(selection)

        cols = QHBoxLayout()
        cols.setSpacing(18)
        self.list_card = Card("Pending", padding=14)
        self.list_card.setMinimumWidth(0)
        self.list_card.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.list_card.setFixedHeight(600)
        self.list = QListWidget()
        self.list.setObjectName("ReviewList")
        self.list.setIconSize(QSize(64, 48))
        self.list.setMinimumHeight(0)
        self.list.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.list.setSpacing(6)
        self.list.currentRowChanged.connect(self._select)
        self.list_card.add(self.list, 1)
        self.empty = EmptyState("review", "Nothing to review", "When a video produces detections between 50% and 80% confidence, they appear here.")
        self.list_card.add(self.empty, 1)
        cols.addWidget(self.list_card, 4, Qt.AlignTop)

        self.detail = Card("Detection", padding=18)
        self.detail.setMinimumWidth(0)
        self.detail.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.detail.setMinimumHeight(600)
        self.crop = ImageLabel("Select an item")
        self.crop.setMinimumHeight(260)
        self.crop.setObjectName("ReviewCrop")
        self.detail.add(self.crop, 1)
        self.fields_host = QWidget()                               # a real widget so the layout always reserves its height
        self.fields_host.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.fields = QVBoxLayout(self.fields_host)
        self.fields.setContentsMargins(0, 0, 0, 0)
        self.fields.setSpacing(4)
        self.detail.add(self.fields_host)
        self.note = QLineEdit()
        self.note.setPlaceholderText("Optional note for the correction log")
        self.detail.add(self.note)
        row = QHBoxLayout()
        self.confirm_btn = button("Confirm — redact", "Primary", "check", callback=lambda: self._decide("confirmed"))
        self.reject_btn = button("Reject — leave visible", "Danger", "x", callback=lambda: self._decide("rejected"))
        self.skip_btn = button("Skip", "Ghost", callback=self._skip)
        for btn in (self.confirm_btn, self.reject_btn):
            btn.setMinimumWidth(0)
            btn.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        row.addWidget(self.confirm_btn, 1)
        row.addWidget(self.reject_btn, 1)
        row.addWidget(self.skip_btn)
        self.detail.add(row)
        self.detail.add(label("Your decision is saved to the correction log. It guides future review without retraining the detector.", "Faint", wrap=True))
        cols.addWidget(self.detail, 6, Qt.AlignTop)
        self.body.addLayout(cols)
        self.body.addStretch()
        self._set_actions(False)

    # ----------------------------------------------------------------- data
    def on_show(self) -> None:
        if self.worker is not None:
            return
        self.items = self.app.service.pending_review_items()
        jobs = sorted({(i["job_id"], i["job_name"]) for i in self.items}, key=lambda t: t[1])
        keep = self.job_filter.currentData()
        self.job_filter.blockSignals(True)
        self.job_filter.clear()
        self.job_filter.addItem("All videos", None)
        for jid, name in jobs:
            self.job_filter.addItem(name, jid)
        idx = self.job_filter.findData(keep)
        self.job_filter.setCurrentIndex(max(0, idx))
        self.job_filter.blockSignals(False)
        self._populate()

    def _visible_items(self) -> list:
        jid = self.job_filter.currentData()
        return [i for i in self.items if jid is None or i["job_id"] == jid]

    def _populate(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        self._selected_ids.clear()
        self._review_checks.clear()
        visible = self._visible_items()
        for it in visible:
            row = QListWidgetItem()
            row.setData(Qt.UserRole, it["id"])
            widget = self._row_widget(it)
            row.setSizeHint(widget.sizeHint())
            self.list.addItem(row)
            self.list.setItemWidget(row, widget)
        self.list.blockSignals(False)
        self.empty.setVisible(not visible)
        self.list.setVisible(bool(visible))
        self.count_pill.set(f"{len(self.items)} pending", "warn" if self.items else "neutral")
        if visible:
            self.list.setCurrentRow(0)
            self._select(0)
        else:
            self.current = None
            self._show_item(None)
        self._selection_changed()

    def _selection_changed(self, _checked=None) -> None:
        total = self.list.count()
        selected = len(self._selected_ids)
        has_items = total > 0
        self.select_all_btn.setVisible(has_items)
        self.confirm_selected_btn.setVisible(has_items)
        self.reject_selected_btn.setVisible(has_items)
        self.select_all_btn.setText("Deselect all" if has_items and selected == total else "Select all")
        self.confirm_selected_btn.setText(f"Confirm selected ({selected})")
        self.reject_selected_btn.setText(f"Reject selected ({selected})")
        self.confirm_selected_btn.setEnabled(selected > 0 and self.worker is None)
        self.reject_selected_btn.setEnabled(selected > 0 and self.worker is None)

    def _toggle_select_all(self) -> None:
        visible_ids = {item["id"] for item in self._visible_items()}
        select = not visible_ids.issubset(self._selected_ids)
        self._selected_ids = visible_ids if select else set()
        for item_id, check in self._review_checks.items():
            check.blockSignals(True)
            check.setChecked(item_id in self._selected_ids)
            check.blockSignals(False)
        self._selection_changed()

    def _selected_items(self) -> list[dict]:
        items_by_id = {item["id"]: item for item in self._visible_items()}
        return [item for item_id, item in items_by_id.items() if item_id in self._selected_ids]

    def _decide_selected(self, decision: str) -> None:
        selected = self._selected_items()
        if not selected or self.worker is not None:
            return
        verb = "confirm and redact" if decision == "confirmed" else "reject and leave visible"
        answer = QMessageBox.question(
            self,
            f"{verb.title()} selected detections",
            f"{verb.capitalize()} {len(selected)} selected detection(s)?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        self._set_actions(False)
        self.banner.show_message(f"Processing {len(selected)} selected decision(s)…", "info")
        self.worker = FuncWorker(self._resolve_selected, selected, decision)
        self.worker.done.connect(lambda completed: self._selected_decided(decision, completed))
        self.worker.error.connect(self._selected_failed)
        self.worker.finished.connect(self._selected_finished)
        self._selection_changed()
        self.worker.start()

    def _resolve_selected(self, items: list[dict], decision: str) -> int:
        if hasattr(self.app.service, "resolve_review_items"):
            return self.app.service.resolve_review_items(items, decision)
        completed = 0
        for item in items:
            self.app.service.resolve_review_item(item, decision)
            completed += 1
        return completed

    def _selected_decided(self, decision: str, completed: int) -> None:
        result = "confirmed and redacted" if decision == "confirmed" else "rejected"
        self.banner.show_message(f"{completed} selected detection(s) {result}.", "ok")
        self.app.refresh_badges()

    def _selected_failed(self, message: str) -> None:
        self.banner.show_message(
            f"Could not finish the selected decisions: {message}. Earlier decisions may have completed; the queue will refresh.",
            "danger",
        )

    def _selected_finished(self) -> None:
        self.worker = None
        self.on_show()
        self._set_actions(self.current is not None)
        self._selection_changed()

    def _row_widget(self, it: dict) -> QWidget:
        w = QWidget()
        w.setObjectName("ReviewItem")
        lay = QHBoxLayout(w)
        lay.setContentsMargins(10, 9, 10, 9)
        lay.setSpacing(12)
        check = QCheckBox()
        check.setAccessibleName(f"Select {it['label']} in frame {it['frame']}")
        check.toggled.connect(lambda checked, item_id=it["id"]: self._set_review_selected(item_id, checked))
        self._review_checks[it["id"]] = check
        lay.addWidget(check)
        thumb = QLabel_pixmap(it.get("image_path"))
        lay.addWidget(thumb)
        col = QVBoxLayout()
        col.setSpacing(4)
        title = label(CLASS_TEXT.get(it["label"], it["label"]), "SectionTitle")
        col.addWidget(title)
        col.addWidget(label(f"FRAME {it['frame']}  ·  {it['time']}", "Faint"))
        lay.addLayout(col, 1)
        lay.addWidget(Pill(f"{it['confidence']:.0%}", "warn"))
        return w

    def _set_review_selected(self, item_id: str, selected: bool) -> None:
        if selected:
            self._selected_ids.add(item_id)
        else:
            self._selected_ids.discard(item_id)
        self._selection_changed()

    def _select(self, row: int) -> None:
        visible = self._visible_items()
        if 0 <= row < len(visible):
            self.current = visible[row]
            self._show_item(self.current)

    def _show_item(self, it: dict | None) -> None:
        clear_layout(self.fields)
        if it is None:
            self.crop.clear_image("Select an item")
            self._set_actions(False)
            return
        pm = QPixmap(it.get("image_path") or "")
        self.crop.set_pixmap(pm if not pm.isNull() else None)
        if pm.isNull():
            self.crop.setText("Preview not available (temporary crop was removed)")
        rows = [("Predicted class", CLASS_TEXT.get(it["label"], it["label"])),
                ("Confidence", f"{it['confidence']:.1%}"),
                ("Bounding box", "x1={}, y1={}, x2={}, y2={}".format(*it["bbox"])),
                ("Frame / time", f"{it['frame']}  ·  {it['time']}"),
                ("Video", it.get("job_name", ""))]
        if it.get("ocr_patterns"):
            rows.append(("Matched pattern", ", ".join(it["ocr_patterns"])))
        if len(it.get("track_observations", [])) > 1:
            rows.append(("Tracked over", f"{len(it['track_observations'])} frames (one decision applies to all)"))
        for k, v in rows:
            r = QHBoxLayout()
            k_lbl = label(k, "Muted")
            k_lbl.setFixedWidth(120)
            r.addWidget(k_lbl)
            r.addWidget(label(v), 1)
            holder = QWidget()
            holder.setLayout(r)
            holder.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)      # rows keep their height (never squashed)
            holder.setFixedHeight(max(26, r.sizeHint().height() + 4))
            self.fields.addWidget(holder)
        self._set_actions(True)
        QTimer.singleShot(0, self._fit_detail)

    def _fit_detail(self) -> None:
        """The detail card must never be shorter than its content (the rows are added after the first layout pass)."""
        self.detail.setMinimumHeight(max(600, self.detail.minimumSizeHint().height()))

    def _set_actions(self, on: bool) -> None:
        for b in (self.confirm_btn, self.reject_btn, self.skip_btn, self.note):
            b.setEnabled(on and self.worker is None)

    # -------------------------------------------------------------- actions
    def _skip(self) -> None:
        row = self.list.currentRow()
        if row + 1 < self.list.count():
            self.list.setCurrentRow(row + 1)

    def _decide(self, decision: str) -> None:
        if self.current is None or self.worker is not None:
            return
        item = self.current
        self._set_actions(False)
        self.banner.show_message("Saving…" if decision == "rejected" else "Applying redaction to the output video…", "info")
        self.worker = FuncWorker(self.app.service.resolve_review_item, item, decision, self.note.text().strip())
        self.worker.done.connect(lambda res, i=item, d=decision: self._decided(i, d, res))
        self.worker.error.connect(self._failed)
        self.worker.finished.connect(lambda: setattr(self, "worker", None))
        self.worker.start()

    def _decided(self, item: dict, decision: str, result: dict) -> None:
        self.note.clear()
        msg = (f"Confirmed: redacted {result['frames_redacted']} frame(s) in the output video." if decision == "confirmed"
               else "Rejected: left visible. Logged as a false positive.")
        self.banner.show_message(msg, "ok")
        self.items = [i for i in self.items if i["id"] != item["id"]]
        self._populate()
        self.app.refresh_badges()

    def _failed(self, message: str) -> None:
        self.banner.show_message(f"Could not complete this decision: {message}. The item is still pending.", "danger")
        self._set_actions(self.current is not None)

    def shutdown(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(5000)


def QLabel_pixmap(path):
    from PyQt5.QtWidgets import QLabel
    lbl = QLabel()
    lbl.setFixedSize(64, 48)
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setStyleSheet("background: #0B0C0F; border-radius: 6px;")
    pm = QPixmap(path or "")
    if not pm.isNull():
        lbl.setPixmap(pm.scaled(64, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    return lbl
