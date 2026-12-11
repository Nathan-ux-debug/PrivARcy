"""Centralized history of human review decisions."""

from __future__ import annotations

import json

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem

from .. import theme
from ..widgets import Card, EmptyState, Page


class CorrectionsPage(Page):
    def __init__(self, app) -> None:
        super().__init__("Correction Log", "A centralized history of confirmed and rejected review decisions.")
        self.app = app

        self.log_card = Card(padding=8)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Date/Time", "Class", "Decision", "Confidence", "Frame", "Source"])
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(37)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignCenter)
        self.table.setMinimumHeight(300)
        self.log_card.add(self.table)
        self.empty = EmptyState("log", "No decisions logged yet", "Confirm or reject items in the Review Queue; they will appear here.")
        self.log_card.add(self.empty)
        self.body.addWidget(self.log_card)
        self.body.addStretch()

    def on_show(self) -> None:
        svc = self.app.service
        records = svc.list_corrections(500)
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
            for c, v in enumerate(vals):
                item = QTableWidgetItem(str(v))
                item.setTextAlignment(Qt.AlignCenter)
                if c == 2:
                    item.setForeground(QColor(theme.OK if confirmed else theme.DANGER))
                    font = item.font()
                    font.setWeight(QFont.DemiBold)
                    item.setFont(font)
                self.table.setItem(row, c, item)
