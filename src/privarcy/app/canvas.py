"""FrameCanvas: shows a (redacted) frame with clickable overlays.

Used by the editor and the live page. It only ever receives frames that are already rendered by the backend; overlays are
drawn on top (boxes, labels). Mouse positions are converted to IMAGE pixels so pages never deal with scaling.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import QSizePolicy, QWidget

from . import theme
from .widgets import bgr_to_pixmap

STATE_COLORS = {"blurred": theme.ACCENT, "visible": theme.OK, "review": theme.WARN, "selected": theme.INFO}


class FrameCanvas(QWidget):
    clicked = pyqtSignal(float, float)                 # image px
    rect_drawn = pyqtSignal(float, float, float, float)  # image px: x1, y1, x2, y2
    mark_move_started = pyqtSignal()
    mark_selected = pyqtSignal(object)
    mark_moved = pyqtSignal(object, float, float)       # region, image-pixel delta
    hovered = pyqtSignal(object)                       # overlay under the mouse or None
    stroke_drawn = pyqtSignal(object)                  # freehand path in image px: [(x, y), ...] (modes: paint, lasso)

    def __init__(self, placeholder: str = "No video selected", parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(310, 280)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.placeholder = placeholder
        self._pixmap: Optional[QPixmap] = None
        self._size = (0, 0)
        self._cover = False
        self.overlays: List = []
        self.mode = "select"                           # select | draw | paint | lasso
        self._stroke: List[tuple] = []                 # widget px, while a freehand stroke is being drawn
        self._cursor_pos: Optional[QPointF] = None
        self.brush_radius = 24.0                       # image px (brush cursor ring + stroke preview)
        self.marks: List[dict] = []                    # saved drawings: {'box', 'label', 'tool'}
        self._hover = None
        self._drag: Optional[tuple] = None
        self._mark_drag: Optional[dict] = None
        self.show_labels = True
        self.busy_text = ""

    def sizeHint(self) -> QSize:
        return QSize(max(640, self.minimumWidth()), max(440, self.minimumHeight()))

    # ------------------------------------------------------------------ content
    def set_frame(self, bgr: Optional[np.ndarray], overlays=()) -> None:
        if bgr is None:
            self._pixmap, self._size = None, (0, 0)
        else:
            self._pixmap = bgr_to_pixmap(bgr)
            self._size = (bgr.shape[1], bgr.shape[0])
        self.overlays = list(overlays)
        self.update()

    def set_cover(self, cover: bool) -> None:
        self._cover = cover
        self.update()

    def set_overlays(self, overlays) -> None:
        self.overlays = list(overlays)
        self.update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self._stroke = []
        self._mark_drag = None
        self.setCursor({"draw": Qt.CrossCursor, "lasso": Qt.CrossCursor, "paint": Qt.BlankCursor}.get(mode, Qt.ArrowCursor))
        self.update()

    def set_brush_radius(self, radius_img_px: float) -> None:
        self.brush_radius = max(1.0, float(radius_img_px))
        self.update()

    def set_marks(self, marks) -> None:
        """Outlines of the user's saved drawings (drawn only while editing them)."""
        self.marks = list(marks)
        self.update()

    def set_busy(self, text: str = "") -> None:
        self.busy_text = text
        self.update()

    # ------------------------------------------------------------------ geometry
    def image_rect(self) -> QRectF:
        if not self._pixmap:
            return QRectF(self.rect())
        w, h = self._size
        scale = max(self.width() / w, self.height() / h) if self._cover else min(self.width() / w, self.height() / h)
        iw, ih = w * scale, h * scale
        return QRectF((self.width() - iw) / 2, (self.height() - ih) / 2, iw, ih)

    def to_image(self, pos: QPointF) -> tuple:
        r = self.image_rect()
        w, h = self._size
        if not w:
            return (0.0, 0.0)
        return ((pos.x() - r.x()) / r.width() * w, (pos.y() - r.y()) / r.height() * h)

    def to_widget(self, box) -> QRectF:
        r = self.image_rect()
        w, h = self._size
        sx, sy = r.width() / w, r.height() / h
        return QRectF(r.x() + box[0] * sx, r.y() + box[1] * sy, (box[2] - box[0]) * sx, (box[3] - box[1]) * sy)

    def overlay_at(self, x: float, y: float):
        hits = [o for o in self.overlays if o.box[0] <= x <= o.box[2] and o.box[1] <= y <= o.box[3]]
        return min(hits, key=lambda o: (o.box[2] - o.box[0]) * (o.box[3] - o.box[1]), default=None)

    def mark_at(self, x: float, y: float):
        return next((mark for mark in reversed(self.marks)
                     if mark["box"][0] <= x <= mark["box"][2] and mark["box"][1] <= y <= mark["box"][3]), None)

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor("#0B0C0F"))
        if not self._pixmap:
            p.setPen(QColor("#8C93A0"))
            p.drawText(self.rect(), Qt.AlignCenter, self.placeholder)
            return
        r = self.image_rect()
        p.drawPixmap(r.toRect(), self._pixmap)
        font = QFont(p.font()); font.setPointSizeF(9.5); font.setBold(True); p.setFont(font)
        for o in self.overlays:
            color = QColor(STATE_COLORS.get(o.state, theme.ACCENT))
            if o.kind == "region":
                color = QColor(theme.ACCENT)
            pen = QPen(color, 3 if o is self._hover else 2)
            if o.state in ("visible", "review"):
                pen.setStyle(Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            wr = self.to_widget(o.box)
            p.drawRoundedRect(wr, 3, 3)
            if self.show_labels and o.label:
                text = o.label + {"visible": " · visible", "blurred": " · blur" if o.kind == "face" else ""}.get(o.state, "")
                fm = QFontMetrics(font)
                tag = QRectF(wr.x(), max(r.y(), wr.y() - 22), fm.horizontalAdvance(text) + 14, 20)
                p.setPen(Qt.NoPen); p.setBrush(color); p.drawRoundedRect(tag, 4, 4)
                p.setPen(QColor("white")); p.drawText(tag, Qt.AlignCenter, text)
        self._paint_marks(p, font)
        self._paint_stroke(p)
        if self._drag:
            (x1, y1), (x2, y2) = self._drag
            p.setPen(QPen(QColor(theme.ACCENT), 2, Qt.DashLine)); p.setBrush(QColor(108, 71, 255, 40))
            p.drawRect(QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized())
        if self.busy_text:
            p.setPen(Qt.NoPen); p.setBrush(QColor(11, 12, 15, 170)); p.drawRoundedRect(QRectF(r.x() + 10, r.y() + 10, 190, 28), 8, 8)
            p.setPen(QColor("white")); p.drawText(QRectF(r.x() + 10, r.y() + 10, 190, 28), Qt.AlignCenter, self.busy_text)

    def _scale(self) -> float:
        r = self.image_rect()
        return r.width() / self._size[0] if self._size[0] else 1.0

    def _paint_marks(self, p: QPainter, font) -> None:
        if not self.marks:
            return
        accent = QColor(theme.ACCENT)
        for m in self.marks:
            wr = self.to_widget(m["box"])
            if self._mark_drag is not None and self._mark_drag["mark"] is m:
                origin = self._mark_drag["origin"]
                current = self._mark_drag["current"]
                wr.translate(
                    (current[0] - origin[0]) * self.image_rect().width() / self._size[0],
                    (current[1] - origin[1]) * self.image_rect().height() / self._size[1],
                )
            pen = QPen(accent, 3 if m.get("selected") else 1.5, Qt.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(wr, 6, 6)
            text = m.get("label", "")
            if text:
                fm = QFontMetrics(font)
                tag = QRectF(wr.x(), max(self.image_rect().y(), wr.y() - 22), fm.horizontalAdvance(text) + 14, 20)
                p.setPen(Qt.NoPen)
                p.setBrush(accent)
                p.drawRoundedRect(tag, 4, 4)
                p.setPen(QColor("white"))
                p.drawText(tag, Qt.AlignCenter, text)

    def _paint_stroke(self, p: QPainter) -> None:
        accent = QColor(theme.ACCENT)
        if self.mode == "paint":
            radius = self.brush_radius * self._scale()
            if self._stroke:                                   # the stroke being painted (round brush)
                path = QPainterPath(QPointF(*self._stroke[0]))
                for pt in self._stroke[1:]:
                    path.lineTo(QPointF(*pt))
                pen = QPen(QColor(108, 71, 255, 105), radius * 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
                if len(self._stroke) == 1:
                    p.setPen(Qt.NoPen)
                    p.setBrush(QColor(108, 71, 255, 105))
                    p.drawEllipse(QPointF(*self._stroke[0]), radius, radius)
            if self._cursor_pos is not None and self.image_rect().contains(self._cursor_pos):   # brush ring
                p.setBrush(Qt.NoBrush)
                p.setPen(QPen(QColor(0, 0, 0, 150), 3))
                p.drawEllipse(self._cursor_pos, radius, radius)
                p.setPen(QPen(QColor("white"), 1.6))
                p.drawEllipse(self._cursor_pos, radius, radius)
        elif self.mode == "lasso" and self._stroke:
            poly = QPolygonF([QPointF(*pt) for pt in self._stroke])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(108, 71, 255, 55))
            p.drawPolygon(poly)                                # translucent fill closes the shape
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor("white"), 3))
            p.drawPolyline(poly)
            p.setPen(QPen(accent, 1.8))
            p.drawPolyline(poly)
            p.setPen(QPen(accent, 1.4, Qt.DashLine))
            p.drawLine(QPointF(*self._stroke[-1]), QPointF(*self._stroke[0]))

    # ------------------------------------------------------------------ mouse
    def mousePressEvent(self, e) -> None:
        if not self._pixmap or not self.image_rect().contains(e.pos()):
            return
        if e.button() == Qt.RightButton:
            mark = self.mark_at(*self.to_image(e.pos()))
            if mark is not None:
                region = mark["region"]
                self.mark_move_started.emit()
                self.mark_selected.emit(region)
                mark = next((candidate for candidate in self.marks if candidate["region"] is region), mark)
                point = self.to_image(e.pos())
                self._mark_drag = {"mark": mark, "origin": point, "current": point}
                self.setCursor(Qt.ClosedHandCursor)
                self.update()
            return
        if e.button() != Qt.LeftButton:
            return
        mark = self.mark_at(*self.to_image(e.pos()))
        if mark is not None:
            self.mark_selected.emit(mark["region"])
            return
        if self.mode == "draw":
            self._drag = ((e.x(), e.y()), (e.x(), e.y()))
        elif self.mode in ("paint", "lasso"):
            self._stroke = [(e.x(), e.y())]
            self._cursor_pos = QPointF(e.pos())
            self.update()
        else:
            self.clicked.emit(*self.to_image(e.pos()))

    def mouseMoveEvent(self, e) -> None:
        if self._mark_drag is not None:
            r = self.image_rect()
            pos = QPointF(min(max(float(e.x()), r.left()), r.right()),
                          min(max(float(e.y()), r.top()), r.bottom()))
            self._mark_drag["current"] = self.to_image(pos)
            self.update()
            return
        if self.mode in ("paint", "lasso"):
            self._cursor_pos = QPointF(e.pos())
            if self._stroke:
                r = self.image_rect()
                x = min(max(float(e.x()), r.left()), r.right())          # keep the path inside the picture
                y = min(max(float(e.y()), r.top()), r.bottom())
                lx, ly = self._stroke[-1]
                if (x - lx) ** 2 + (y - ly) ** 2 >= 4.0:
                    self._stroke.append((x, y))
            self.update()
            return
        if self._drag:
            self._drag = (self._drag[0], (e.x(), e.y()))
            self.update()
            return
        if self._pixmap and self.mode != "draw":
            o = self.overlay_at(*self.to_image(e.pos()))
            if o is not self._hover:
                self._hover = o
                self.hovered.emit(o)
                self.update()

    def mouseReleaseEvent(self, e) -> None:
        if e.button() == Qt.RightButton and self._mark_drag is not None:
            drag, self._mark_drag = self._mark_drag, None
            dx = drag["current"][0] - drag["origin"][0]
            dy = drag["current"][1] - drag["origin"][1]
            if dx or dy:
                self.mark_moved.emit(drag["mark"]["region"], dx, dy)
            self.setCursor({"draw": Qt.CrossCursor, "lasso": Qt.CrossCursor,
                            "paint": Qt.BlankCursor}.get(self.mode, Qt.ArrowCursor))
            self.update()
            return
        if self.mode in ("paint", "lasso") and self._stroke:
            pts, self._stroke = self._stroke, []
            self.update()
            img = [self.to_image(QPointF(x, y)) for x, y in pts]
            if self.mode == "paint" or len(img) >= 3:
                self.stroke_drawn.emit(img)
            return
        if self._drag:
            (ax, ay), (bx, by) = self._drag
            self._drag = None
            self.update()
            if abs(bx - ax) > 6 and abs(by - ay) > 6:
                x1, y1 = self.to_image(QPointF(min(ax, bx), min(ay, by)))
                x2, y2 = self.to_image(QPointF(max(ax, bx), max(ay, by)))
                w, h = self._size
                self.rect_drawn.emit(max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2))

    def leaveEvent(self, _e) -> None:
        self._cursor_pos = None
        if self.mode == "paint":
            self.update()
        if self._hover is not None:
            self._hover = None
            self.hovered.emit(None)
            self.update()
