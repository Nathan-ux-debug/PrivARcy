"""Centralized history of human review decisions with search, filter, edit, delete, and CSV export."""

from __future__ import annotations

import csv
import json

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLineEdit,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
)

from .. import theme
from ..widgets import Banner, Card, EmptyState, Page, button


class CorrectionsPage(Page):
    def __init__(self, app) -> None:
        super().__init__("Correction Log", "A centralized history of confirmed and rejected review decisions.")
        self.app = app
        self._records: list = []

        self.banner = Banner()
        self.body.addWidget(self.banner)

        # Compact two-row CRUD toolbar (fits cleanly down to minimum 980px window width)
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search class, source, or note…")
        self.search_input.setMinimumWidth(120)
        self.search_input.textChanged.connect(self._reload_table)
        self.decision_filter = QComboBox()
        self.decision_filter.addItem("All decisions", None)
        self.decision_filter.addItem("Confirmed", "accepted")
        self.decision_filter.addItem("Rejected", "rejected")
        self.decision_filter.currentIndexChanged.connect(self._reload_table)
        self.class_filter = QComboBox()
        self.class_filter.addItem("All classes", None)
        for cls_key in ("face", "id_card", "credit_card", "screen", "license_plate", "sensitive_text"):
            self.class_filter.addItem(cls_key, cls_key)
        self.class_filter.currentIndexChanged.connect(self._reload_table)
        filter_row.addWidget(self.search_input, 1)
        filter_row.addWidget(self.decision_filter)
        filter_row.addWidget(self.class_filter)
        self.body.addLayout(filter_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.edit_note_btn = button("Edit note", "", callback=self._edit_selected_note)
        self.delete_btn = button("Delete selected", "Danger", callback=self._delete_selected)
        self.export_btn = button("Export CSV", "", callback=self._export_csv)
        action_row.addWidget(self.edit_note_btn)
        action_row.addWidget(self.delete_btn)
        action_row.addStretch()
        action_row.addWidget(self.export_btn)
        self.body.addLayout(action_row)

        self.log_card = Card(padding=8)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Date/Time", "Class", "Decision", "Confidence", "Frame", "Source"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(37)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.table.setMinimumHeight(300)
        self.table.itemSelectionChanged.connect(self._sync_action_buttons)
        self.log_card.add(self.table)
        self.empty = EmptyState("log", "No decisions logged yet", "Confirm or reject items in the Review Queue; they will appear here.")
        self.log_card.add(self.empty)
        self.body.addWidget(self.log_card)
        self.body.addStretch()
        self._sync_action_buttons()

    def on_show(self) -> None:
        self._reload_table()

    def _reload_table(self) -> None:
        svc = self.app.service
        decision = self.decision_filter.currentData()
        detected_class = self.class_filter.currentData()
        search = self.search_input.text().strip() or None
        records = svc.list_corrections(
            limit=500, decision=decision, detected_class=detected_class, search=search
        )
        self._records = records
        self.table.setRowCount(0)
        self.empty.setVisible(not records)
        self.table.setVisible(bool(records))
        for r in records:
            ctx = {}
            try:
                ctx = json.loads(r.context) if r.context else {}
            except ValueError:
                pass
            row = self.table.rowCount()
            self.table.insertRow(row)
            when = r.created_at[:16].replace("T", " ")
            confirmed = r.decision == "accepted"
            decision_text = "Confirmed" if confirmed else "Rejected"
            vals = [when, r.detected_class or "—", decision_text,
                    f"{r.confidence:.0%}" if r.confidence else "—", ctx.get("frame", r.frame_id.split(":")[-2] if ":" in r.frame_id else "—"),
                    ctx.get("source") or (r.frame_id.split(":")[0] if ":" in r.frame_id else "—")]
            note = ctx.get("note", "") if isinstance(ctx, dict) else ""
            for c, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment(Qt.AlignCenter)
                if note:
                    item.setToolTip(f"Note: {note}")
                if c == 0:
                    item.setData(Qt.UserRole, r.id)
                if c == 2:
                    item.setForeground(QColor(theme.OK if confirmed else theme.DANGER))
                    font = item.font()
                    font.setWeight(QFont.DemiBold)
                    item.setFont(font)
                self.table.setItem(row, c, item)
        self._sync_action_buttons()

    def _selected_record_ids(self) -> list[int]:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        ids: list[int] = []
        for row in rows:
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.UserRole) is not None:
                ids.append(int(item.data(Qt.UserRole)))
        return ids

    def _sync_action_buttons(self) -> None:
        ids = self._selected_record_ids()
        self.edit_note_btn.setEnabled(len(ids) == 1)
        self.delete_btn.setEnabled(len(ids) > 0)
        self.export_btn.setEnabled(bool(self._records))

    def _edit_selected_note(self) -> None:
        ids = self._selected_record_ids()
        if len(ids) != 1:
            return
        record = next((r for r in self._records if r.id == ids[0]), None)
        current_note = ""
        if record and record.context:
            try:
                ctx = json.loads(record.context)
                if isinstance(ctx, dict):
                    current_note = str(ctx.get("note", ""))
            except ValueError:
                pass
        text, ok = QInputDialog.getText(self, "Edit note", "Reviewer note:", text=current_note)
        if not ok:
            return
        self.app.service.update_correction_note(ids[0], text.strip())
        self.banner.show_message("Correction note updated.", "ok")
        self._reload_table()

    def _delete_selected(self) -> None:
        ids = self._selected_record_ids()
        if not ids:
            return
        ans = QMessageBox.question(
            self,
            "Delete correction records",
            f"Delete {len(ids)} selected correction log record(s)?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        deleted = self.app.service.delete_corrections(ids)
        self.banner.show_message(f"Deleted {deleted} correction record(s).", "ok")
        self._reload_table()

    def _export_csv(self) -> None:
        if not self._records:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export correction log", "correction_log.csv", "CSV files (*.csv)")
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["id", "created_at", "detected_class", "decision", "confidence", "frame_id", "bbox", "note", "source"])
                for r in self._records:
                    ctx = {}
                    try:
                        ctx = json.loads(r.context) if r.context else {}
                    except ValueError:
                        pass
                    writer.writerow([
                        r.id, r.created_at, r.detected_class, r.decision, f"{r.confidence:.4f}",
                        r.frame_id, json.dumps(r.bbox),
                        ctx.get("note", "") if isinstance(ctx, dict) else "",
                        ctx.get("source", "") if isinstance(ctx, dict) else "",
                    ])
            self.banner.show_message(f"Exported {len(self._records)} record(s) to CSV.", "ok")
        except OSError as exc:
            self.banner.show_message(f"Could not export CSV: {exc}", "danger")
