"""Manual Blur panel: paint (brush), lasso, rectangle and ellipse tools, and a list of the drawings with their timing.

The panel only edits ``EditPlan.manual`` (the same list the processing code already reads) and tells the page when to
re-render. Freehand drawings are stored as a ManualRegion with ``shape`` "brush"/"lasso" and a ``points`` path; the
region's x1..y2 always hold the drawing's bounding box, so a backend without freehand support still hides the area
(as a rectangle) instead of showing it.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPen
from PyQt5.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from privarcy.pipeline.plan import ManualRegion

from . import theme
from .icons import make_icon, make_pixmap
from .widgets import Card, button, clear_layout, label

TOOLS = [
    ("brush", "Brush", "brush", "Paint over what you want hidden. Release to finish a stroke; paint again to add more."),
    ("lasso", "Lasso", "lasso", "Drag around the area. Release and the shape closes and fills automatically."),
    ("rect", "Rectangle", "rect", "Drag a box over the area."),
    ("ellipse", "Ellipse", "circle", "Drag an oval over the area."),
]
CANVAS_MODE = {"brush": "paint", "lasso": "lasso", "rect": "draw", "ellipse": "draw"}
TOOL_ICON = {"brush": "brush", "lasso": "lasso", "rect": "rect", "ellipse": "circle"}


def _fmt(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


class BrushPreview(QWidget):
    """A small disc that shows how big the brush is."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(54, 54)
        self.diameter = 20.0

    def set_diameter(self, d: float) -> None:
        self.diameter = max(4.0, min(46.0, d))
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(theme.ACCENT_BORDER), 1))
        p.setBrush(QColor("#FFFFFF"))
        p.drawRoundedRect(QRectF(0.5, 0.5, 53, 53), 12, 12)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(108, 71, 255, 150))
        p.drawEllipse(QPointF(27, 27), self.diameter / 2, self.diameter / 2)


class ManualBlurPanel(QWidget):
    changed = pyqtSignal()               # the drawings or their timing changed -> the page re-renders
    mode_changed = pyqtSignal(str)       # canvas mode to use: paint | lasso | draw
    brush_changed = pyqtSignal(float)    # brush radius in image pixels (for the cursor ring)

    def __init__(self, get_info: Callable[[], Optional[dict]], get_seconds: Callable[[], float]) -> None:
        super().__init__()
        self._get_info, self._get_seconds = get_info, get_seconds
        self.plan = None
        self.tool = "brush"
        self._active = False
        self._counter = 0
        self._selected_region: Optional[ManualRegion] = None
        self._drawing_rows: dict[int, QFrame] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # ----------------------------------------------------------------- tools
        card = Card("Manual Blur")
        card.add(label("Left-drag to draw. Right-drag an existing area to move it. Each drawing can have its own time range.",
                       "Muted", wrap=True))
        grid = QGridLayout()
        grid.setSpacing(8)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.tiles = {}
        for i, (key, text, icon, _hint) in enumerate(TOOLS):
            b = QToolButton()
            b.setObjectName("ToolTile")
            b.setText(text)
            b.setIconSize(QSize(26, 26))
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setFixedHeight(76)
            b.toggled.connect(lambda on, k=key: on and self._select_tool(k))
            self.group.addButton(b)
            self.tiles[key] = b
            grid.addWidget(b, i // 2, i % 2)
        card.add(grid)

        self.size_row = QWidget()
        sr = QHBoxLayout(self.size_row)
        sr.setContentsMargins(0, 4, 0, 0)
        sr.setSpacing(12)
        self.preview = BrushPreview()
        sr.addWidget(self.preview)
        col = QVBoxLayout()
        col.setSpacing(4)
        top = QHBoxLayout()
        top.addWidget(label("Brush size", "SectionTitle"))
        top.addStretch(1)
        self.size_value = label("", "Muted")
        top.addWidget(self.size_value)
        col.addLayout(top)
        self.size = QSlider(Qt.Horizontal)
        self.size.setRange(4, 100)
        self.size.setValue(30)
        self.size.valueChanged.connect(self._size_changed)
        col.addWidget(self.size)
        sr.addLayout(col, 1)
        card.add(self.size_row)

        self.hint = QLabel("")
        self.hint.setObjectName("ToolHint")
        self.hint.setWordWrap(True)
        card.add(self.hint)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.undo_btn = button("Undo last", "", "undo", callback=self.undo)
        self.clear_btn = button("Clear all", "Danger", "trash", "#D92D20", callback=self.clear)
        actions.addWidget(self.undo_btn)
        actions.addWidget(self.clear_btn)
        card.add(actions)
        lay.addWidget(card)

        # ----------------------------------------------------------------- drawings
        self.list_card = Card("Your drawings")
        self.list_container = QWidget()
        self.list_body = QVBoxLayout(self.list_container)
        self.list_body.setContentsMargins(0, 0, 0, 0)
        self.list_body.setSpacing(8)
        self.list_body.setSizeConstraint(QLayout.SetMinAndMaxSize)
        self.list_scroll = QScrollArea()
        self.list_scroll.setWidgetResizable(True)
        self.list_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list_scroll.setMinimumHeight(190)
        self.list_scroll.setMaximumHeight(390)
        self.list_scroll.setWidget(self.list_container)
        self.list_card.add(self.list_scroll)
        lay.addWidget(self.list_card)
        lay.addStretch(1)

        self.tiles["rect"].setChecked(True)
        self._size_changed()
        self._refresh_tiles()
        self.refresh()

    # ------------------------------------------------------------------ plan + context
    def bind_plan(self, plan) -> None:
        self.plan = plan
        self._counter = 0
        self._selected_region = None
        self.refresh()

    def _dims(self) -> tuple:
        info = self._get_info() or {}
        return int(info.get("width") or 0), int(info.get("height") or 0), float(info.get("duration") or 0.0)

    def activate(self, on: bool) -> None:
        self._active = on
        if on:
            self.mode_changed.emit(CANVAS_MODE[self.tool])
            self._emit_brush()
        self.changed.emit()

    def canvas_mode(self) -> str:
        return CANVAS_MODE[self.tool]

    # ------------------------------------------------------------------ tools
    def _refresh_tiles(self) -> None:
        for key, b in self.tiles.items():
            b.setIcon(make_icon(TOOL_ICON[key], "#FFFFFF" if b.isChecked() else theme.ACCENT, 26))

    def _select_tool(self, key: str) -> None:
        self.tool = key
        self._refresh_tiles()
        self.size_row.setVisible(key == "brush")
        self.hint.setText(next(h for k, _t, _i, h in TOOLS if k == key))
        if self._active:
            self.mode_changed.emit(CANVAS_MODE[key])

    def brush_fraction(self) -> float:
        """Brush radius as a fraction of the frame width (so a drawing keeps its size at any resolution)."""
        return self.size.value() / 100.0 * 0.08

    def _size_changed(self, *_a) -> None:
        self.size_value.setText(f"{self.size.value()}")
        self.preview.set_diameter(8 + self.size.value() * 0.38)
        self._emit_brush()

    def _emit_brush(self) -> None:
        w, _h, _d = self._dims()
        if w:
            self.brush_changed.emit(self.brush_fraction() * w)

    # ------------------------------------------------------------------ adding drawings
    def _next_label(self, kind: str) -> str:
        self._counter += 1
        return f"{kind} {self._counter}"

    def _make_region(self, bbox, shape, label_text, points=None, brush=0.0) -> ManualRegion:
        x1, y1, x2, y2 = bbox
        region = ManualRegion(x1, y1, x2, y2, shape=shape, start=0.0, end=None, label=label_text)
        if points:
            region.points = points                       # plain attributes: a backend without freehand support ignores them
            region.brush = brush
        return region

    def add_stroke(self, points_img) -> None:
        w, h, _d = self._dims()
        if not w or self.plan is None or not points_img:
            return
        pts = np.array(points_img, np.float32).reshape(-1, 1, 2)
        if len(pts) > 3:
            pts = cv2.approxPolyDP(pts, 1.2, False)       # fewer points, same shape
        pts = [(float(min(max(x / w, 0.0), 1.0)), float(min(max(y / h, 0.0), 1.0))) for x, y in pts.reshape(-1, 2)]
        frac = self.brush_fraction() if self.tool == "brush" else 0.0
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        padx, pady = frac, frac * w / max(h, 1)
        bbox = (max(0.0, min(xs) - padx), max(0.0, min(ys) - pady), min(1.0, max(xs) + padx), min(1.0, max(ys) + pady))
        name = self._next_label("Drawing" if self.tool == "brush" else "Lasso")
        region = self._make_region(bbox, self.tool, name, pts, frac)
        self.plan.manual.append(region)
        self._selected_region = region
        self.refresh()
        self.changed.emit()

    def add_box(self, x1: float, y1: float, x2: float, y2: float) -> None:
        w, h, _d = self._dims()
        if not w or self.plan is None:
            return
        name = self._next_label("Rectangle" if self.tool == "rect" else "Ellipse")
        region = self._make_region((x1 / w, y1 / h, x2 / w, y2 / h), "rect" if self.tool == "rect" else "ellipse", name)
        self.plan.manual.append(region)
        self._selected_region = region
        self.refresh()
        self.changed.emit()

    def move_region(self, region: ManualRegion, dx: float, dy: float) -> None:
        if self.plan is None or region not in self.plan.manual:
            return
        width, height, _duration = self._dims()
        if not width or not height:
            return

        x1, y1, x2, y2 = region.box(width, height)
        dx = max(-x1, min(float(dx), width - x2))
        dy = max(-y1, min(float(dy), height - y2))
        if not dx and not dy:
            return

        dx_fraction, dy_fraction = dx / width, dy / height
        region.x1 += dx_fraction
        region.x2 += dx_fraction
        region.y1 += dy_fraction
        region.y2 += dy_fraction
        if region.points is not None:
            region.points = [(x + dx_fraction, y + dy_fraction) for x, y in region.points]
        region._masks.clear()
        self.changed.emit()

    def undo(self) -> None:
        if self.plan is not None and self.plan.manual:
            removed = self.plan.manual.pop()
            if self._selected_region is removed:
                self._selected_region = self.plan.manual[-1] if self.plan.manual else None
            self.refresh()
            self.changed.emit()

    def clear(self) -> None:
        if self.plan is not None and self.plan.manual:
            self.plan.manual.clear()
            self._selected_region = None
            self.refresh()
            self.changed.emit()

    # ------------------------------------------------------------------ drawings list
    def refresh(self) -> None:
        clear_layout(self.list_body)
        self._drawing_rows.clear()
        regions: List[ManualRegion] = list(self.plan.manual) if self.plan is not None else []
        if self._selected_region is not None and not any(region is self._selected_region for region in regions):
            self._selected_region = None
        self.undo_btn.setEnabled(bool(regions))
        self.clear_btn.setEnabled(bool(regions))
        self.list_card.setVisible(True)
        if not regions:
            empty = QVBoxLayout()
            empty.setSpacing(6)
            ic = QLabel()
            ic.setPixmap(make_pixmap("brush", theme.ACCENT_BORDER, 34))
            ic.setAlignment(Qt.AlignCenter)
            empty.addWidget(ic)
            msg = label("Nothing drawn yet.\nPick a tool above and draw on the video.", "Faint", wrap=True)
            msg.setAlignment(Qt.AlignCenter)
            empty.addWidget(msg)
            holder = QWidget()
            holder.setLayout(empty)
            self.list_body.addWidget(holder)
            return
        for region in regions:
            row = self._row(region)
            self._drawing_rows[id(region)] = row
            self.list_body.addWidget(row)
        QTimer.singleShot(0, self._scroll_to_current_drawing)

    def select_region(self, region: ManualRegion) -> None:
        if self.plan is None or not any(item is region for item in self.plan.manual):
            return
        self._selected_region = region
        for region_id, row in self._drawing_rows.items():
            row.setProperty("selected", region_id == id(region))
            row.style().unpolish(row)
            row.style().polish(row)
        self.changed.emit()
        QTimer.singleShot(0, self._scroll_to_current_drawing)

    def _scroll_to_current_drawing(self) -> None:
        if self._selected_region is None:
            scrollbar = self.list_scroll.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
            return
        row = self._drawing_rows.get(id(self._selected_region))
        if row is not None:
            self.list_scroll.ensureWidgetVisible(row, 0, 12)

    def _row(self, region: ManualRegion) -> QWidget:
        _w, _h, duration = self._dims()
        shape = region.shape
        row = QFrame()
        row.setObjectName("DrawingRow")
        row.setProperty("selected", region is self._selected_region)
        v = QVBoxLayout(row)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(10)
        badge = QLabel()
        badge.setFixedSize(34, 34)
        badge.setAlignment(Qt.AlignCenter)
        badge.setPixmap(make_pixmap(TOOL_ICON.get(shape if shape != "rect" else "rect", "brush"), "#FFFFFF", 18))
        badge.setStyleSheet("background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #8A6CFF, stop:1 #5B3DF5); border-radius: 11px;")
        head.addWidget(badge)
        names = QVBoxLayout()
        names.setSpacing(0)
        names.addWidget(label(region.label, "SectionTitle"))
        sub = label("", "Faint")
        names.addWidget(sub)
        head.addLayout(names, 1)
        head.addWidget(button("", "Ghost", "trash", "#D92D20", callback=lambda r=region: self._delete(r)))
        v.addLayout(head)

        timeline = QFrame()
        timeline.setObjectName("RangeCard")
        tl = QHBoxLayout(timeline)
        tl.setContentsMargins(10, 8, 10, 8)
        tl.setSpacing(8)
        start_chip = QLabel()
        end_chip = QLabel()
        start_chip.setObjectName("RangeChip")
        end_chip.setObjectName("RangeChip")
        tl.addWidget(start_chip)
        tl.addWidget(label("→", "Faint"))
        tl.addWidget(end_chip, 1)
        v.addWidget(timeline)

        quick = QHBoxLayout()
        quick.setSpacing(8)
        b_from = button("From here", "", callback=lambda: None)
        b_until = button("Until here", "", callback=lambda: None)
        b_all = button("Whole video", "", callback=lambda: None)
        for b in (b_from, b_until, b_all):
            b.setObjectName("MiniButton")
            quick.addWidget(b)
        quick.addStretch(1)
        v.addLayout(quick)

        def update_sub() -> None:
            span = "whole video" if region.start <= 0.05 and region.end is None else f"{_fmt(region.start)} → {'end' if region.end is None else _fmt(region.end)}"
            kind = {"brush": "Brush", "lasso": "Lasso", "rect": "Rectangle", "ellipse": "Ellipse"}.get(shape, "Region")
            sub.setText(f"{kind}  ·  {span}")
            start_chip.setText(_fmt(region.start))
            end_chip.setText("End" if region.end is None else _fmt(region.end))

        def set_times(s=None, e=None) -> None:
            if s is not None:
                region.start = s
            if e is not None:
                region.end = None if e >= duration - 0.05 else e
            if region.end is not None and region.end < region.start:
                region.end = region.start
            start_chip.setText(f"{_fmt(region.start)}")
            end_chip.setText("End" if region.end is None else _fmt(region.end))
            update_sub()
            self.changed.emit()

        b_from.clicked.connect(lambda _=False: set_times(s=min(self._get_seconds(), duration)))
        b_until.clicked.connect(lambda _=False: set_times(e=max(self._get_seconds(), region.start)))
        b_all.clicked.connect(lambda _=False: (set_times(s=0.0), set_times(e=duration)))
        update_sub()
        return row

    def _delete(self, region) -> None:
        if self.plan is not None and region in self.plan.manual:
            self.plan.manual.remove(region)
            if self._selected_region is region:
                self._selected_region = self.plan.manual[-1] if self.plan.manual else None
            self.refresh()
            self.changed.emit()

    # ------------------------------------------------------------------ for the canvas
    def marks(self, seconds: float) -> list:
        if not self._active or self.plan is None:
            return []
        w, h, _d = self._dims()
        out = []
        for region in self.plan.manual:
            if region.active(seconds):
                out.append({"box": region.box(w, h), "label": region.label, "tool": region.shape, "region": region,
                            "selected": region is self._selected_region})
        return out
