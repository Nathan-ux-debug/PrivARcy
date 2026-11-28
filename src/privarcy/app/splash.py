"""Start-up scene.

A camera viewfinder in which the PrivARcy logo is scanned, its face is detected and then redacted - the app's whole job,
played as a short loop while the models load. Pure painting (no assets besides the logo), ~60 fps, stops when hidden.

``setText`` mirrors the label API the loader always used, so the shell can keep reporting real progress ("Loading the
detection model...").
"""

from __future__ import annotations

import math
import random
from typing import Dict, Optional

from PyQt5.QtCore import QElapsedTimer, QPointF, QRect, QRectF, Qt, QTimer
from PyQt5.QtGui import (
    QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QRadialGradient, QRegion,
)
from PyQt5.QtWidgets import QWidget

import privarcy

LILAC = QColor("#A996FF")          # highlights on dark (the app accent, lightened)
VIOLET = QColor("#7B5CFF")        # the app accent
RED = QColor("#FF3B4E")            # recording light
GREEN = QColor("#3DDC84")          # focus lock / success
AMBER = QColor("#FFB020")          # detecting
BLUE = QColor("#4F8BFF")          # the progress-bar gradient partner (same as the app's progress bars)
MONO = '"Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace'

PERIOD = 7.2                      # one detect -> redact cycle, seconds
FACE = (0.335, 0.04, 0.665, 0.375)       # normalised boxes inside the logo artwork
SCREEN = (0.345, 0.615, 0.655, 0.875)


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def _ease(x: float) -> float:
    x = _clamp(x)
    return 1.0 - (1.0 - x) ** 3


def _alpha(c: QColor, a: float) -> QColor:
    out = QColor(c)
    out.setAlphaF(_clamp(a))
    return out


class SplashScene(QWidget):
    def __init__(self, logo_path: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 420)
        self._logo = self._recolor(QPixmap(logo_path)) if logo_path else QPixmap()
        self._status = "Starting…"
        self._t = 0.0
        self._frozen = False
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._advance)
        self._bg: Optional[QPixmap] = None
        self._bg_size = (0, 0)
        self._logo_cache: Dict[int, QPixmap] = {}
        self._mosaic: Dict[tuple, QPixmap] = {}
        self._lines = QPixmap(1, 3)
        self._lines.fill(Qt.transparent)
        lp = QPainter(self._lines)
        lp.fillRect(0, 0, 1, 1, QColor(255, 255, 255, 9))
        lp.end()
        self._rng = random.Random(11)

    @staticmethod
    def _recolor(src: QPixmap) -> QPixmap:
        """The logo artwork in the app's violet (soft lilac at the top, deep violet at the bottom)."""
        if src.isNull():
            return src
        out = QPixmap(src.size())
        out.fill(Qt.transparent)
        p = QPainter(out)
        p.drawPixmap(0, 0, src)
        p.setCompositionMode(QPainter.CompositionMode_SourceIn)
        g = QLinearGradient(0, 0, 0, src.height())
        g.setColorAt(0.0, QColor("#C4B8FF"))
        g.setColorAt(0.55, QColor("#8C74FF"))
        g.setColorAt(1.0, QColor("#6C47FF"))
        p.fillRect(out.rect(), g)
        p.end()
        return out

    # ----------------------------------------------------------------- public API
    def setText(self, text: str) -> None:
        self._status = text
        self.update()

    def text(self) -> str:
        return self._status

    def restart(self) -> None:
        self._t = 0.0
        self._clock.restart()

    def set_time(self, seconds: float) -> None:
        """Freeze the scene at ``seconds`` (used to render previews deterministically)."""
        self._frozen = True
        self._timer.stop()
        self._t = seconds
        self.update()

    # ----------------------------------------------------------------- timing
    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._frozen:
            self._clock.restart()
            self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _advance(self) -> None:
        self._t = self._clock.elapsed() / 1000.0
        self.update()

    # ----------------------------------------------------------------- cached pieces
    def _background(self, w: int, h: int) -> QPixmap:
        if self._bg is not None and self._bg_size == (w, h):
            return self._bg
        pm = QPixmap(w, h)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        g = QRadialGradient(w * 0.5, h * 0.46, max(w, h) * 0.78)
        g.setColorAt(0.0, QColor("#181334"))
        g.setColorAt(0.5, QColor("#0B0A17"))
        g.setColorAt(1.0, QColor("#040409"))
        p.fillRect(0, 0, w, h, g)
        pen = QPen(QColor(255, 255, 255, 9))
        pen.setWidth(1)
        p.setPen(pen)
        step = 56
        for x in range(0, w, step):
            p.drawLine(x, 0, x, h)
        for y in range(0, h, step):
            p.drawLine(0, y, w, y)
        # soft colour pools
        for (cx, cy, r, c) in ((w * 0.18, h * 0.25, h * 0.5, VIOLET), (w * 0.84, h * 0.78, h * 0.55, BLUE), (w * 0.30, h * 0.22, h * 0.30, RED)):
            rg = QRadialGradient(cx, cy, r)
            rg.setColorAt(0.0, _alpha(c, 0.05 if c is RED else 0.10))
            rg.setColorAt(1.0, _alpha(c, 0.0))
            p.fillRect(0, 0, w, h, rg)
        vg = QRadialGradient(w * 0.5, h * 0.5, max(w, h) * 0.72)      # vignette
        vg.setColorAt(0.55, QColor(0, 0, 0, 0))
        vg.setColorAt(1.0, QColor(0, 0, 0, 170))
        p.fillRect(0, 0, w, h, vg)
        p.end()
        self._bg, self._bg_size = pm, (w, h)
        return pm

    def _logo_scaled(self, height: int) -> QPixmap:
        pm = self._logo_cache.get(height)
        if pm is None:
            pm = self._logo.scaledToHeight(height, Qt.SmoothTransformation)
            self._logo_cache = {height: pm}
            self._mosaic.clear()
        return pm

    def _mosaic_pix(self, height: int, name: str, box: tuple, block: int) -> QPixmap:
        key = (height, name, block)
        pm = self._mosaic.get(key)
        if pm is None:
            base = self._logo_scaled(height)
            rect = self._region(base, box)
            sub = base.copy(rect)
            small = sub.scaled(max(1, rect.width() // block), max(1, rect.height() // block), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            pm = small.scaled(rect.width(), rect.height(), Qt.IgnoreAspectRatio, Qt.FastTransformation)
            self._mosaic[key] = pm
        return pm

    @staticmethod
    def _region(base: QPixmap, box: tuple) -> QRect:
        x0, y0, x1, y1 = box
        return QRect(int(base.width() * x0), int(base.height() * y0), int(base.width() * (x1 - x0)), int(base.height() * (y1 - y0)))

    # ----------------------------------------------------------------- painting
    def paintEvent(self, _event) -> None:
        w, h = self.width(), self.height()
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        p.drawPixmap(0, 0, self._background(w, h))
        t = self._t

        fw = min(w * 0.52, 980.0, (h * 0.46) / 0.56)
        fh = fw * 0.56
        block_h = fh + 40 + 128
        top = max(h * 0.085 + 8, (h - block_h) / 2)
        frame = QRectF((w - fw) / 2, top, fw, fh)

        self._viewfinder(p, frame, t)
        self._title(p, frame, t)
        self._bars(p, w, h, t)
        self._grain(p, w, h)
        p.end()

    def _viewfinder(self, p: QPainter, frame: QRectF, t: float) -> None:
        intro = _ease(t / 0.9)
        p.save()
        p.setOpacity(intro)
        path = QPainterPath()
        path.addRoundedRect(frame, 16, 16)
        g = QLinearGradient(frame.topLeft(), frame.bottomRight())
        g.setColorAt(0.0, QColor("#121027"))
        g.setColorAt(1.0, QColor("#090812"))
        p.fillPath(path, g)
        pen = QPen(QColor(255, 255, 255, 26))
        pen.setWidthF(1.0)
        p.setPen(pen)
        p.drawPath(path)
        p.setClipPath(path)

        # glow behind the subject
        cx, cy = frame.center().x(), frame.center().y()
        glow = QRadialGradient(cx, cy, frame.height() * 0.75)
        glow.setColorAt(0.0, _alpha(LILAC, 0.16))
        glow.setColorAt(1.0, _alpha(LILAC, 0.0))
        p.fillRect(frame, glow)

        c = t - 0.6
        cyc = c % PERIOD if c >= 0 else -1.0
        # redaction strengths (ease out of the redaction at the end of each cycle)
        relax = 1.0 - _ease((cyc - 6.7) / 0.45) if cyc >= 6.7 else 1.0
        face_p = _ease((cyc - 2.45) / 0.9) * relax if cyc >= 0 else 0.0
        screen_p = _ease((cyc - 4.55) / 0.8) * relax if cyc >= 0 else 0.0

        # the subject (logo) - or a shield if the artwork is missing
        if not self._logo.isNull():
            lh = int(frame.height() * 0.86)
            logo = self._logo_scaled(lh)
            lx = int(cx - logo.width() / 2)
            ly = int(frame.top() + (frame.height() - lh) / 2)
            reveal = _ease((t - 0.45) / 0.9)
            p.setOpacity(intro * reveal)
            region = QRegion(QRect(lx, ly, logo.width(), logo.height()))
            holes = []
            for name, box, prog in (("face", FACE, face_p), ("screen", SCREEN, screen_p)):
                if prog > 0.01:
                    r = self._region(logo, box).translated(lx, ly)
                    region = region.subtracted(QRegion(r))
                    holes.append((name, box, prog, r))
            p.save()
            p.setClipRegion(region, Qt.IntersectClip)
            p.drawPixmap(lx, ly, logo)
            p.restore()
            for name, box, prog, r in holes:
                p.fillRect(r, QColor(10, 9, 20, int(210 * prog)))
                block = 2 + int(prog * 15)
                p.drawPixmap(r.topLeft(), self._mosaic_pix(lh, name, box, block))
            p.setOpacity(intro)

            if cyc >= 0:
                self._detection(p, QRectF(lx, ly, logo.width(), logo.height()), FACE, "FACE", 98, cyc, 1.5, 2.45, face_p)
                self._detection(p, QRectF(lx, ly, logo.width(), logo.height()), SCREEN, "SCREEN", 94, cyc, 3.7, 4.55, screen_p)

        # scan sweep: blue beam, white-hot core, anamorphic streak
        if cyc >= 0:
            s = (cyc - 0.25) / 1.35
            if 0.0 <= s <= 1.0:
                y = frame.top() + s * frame.height()
                band = QLinearGradient(0, y - 70, 0, y + 6)
                band.setColorAt(0.0, _alpha(BLUE, 0.0))
                band.setColorAt(1.0, _alpha(BLUE, 0.26))
                p.fillRect(QRectF(frame.left(), y - 70, frame.width(), 76), band)
                streak = QLinearGradient(frame.left(), 0, frame.right(), 0)
                streak.setColorAt(0.0, _alpha(BLUE, 0.0))
                streak.setColorAt(0.5, _alpha(QColor("#BFD6FF"), 0.9))
                streak.setColorAt(1.0, _alpha(BLUE, 0.0))
                p.fillRect(QRectF(frame.left(), y - 1.2, frame.width(), 2.4), streak)
                p.setPen(QPen(_alpha(QColor("#FFFFFF"), 0.85), 1.0))
                p.drawLine(QPointF(frame.left() + frame.width() * 0.25, y), QPointF(frame.right() - frame.width() * 0.25, y))

        # status chips
        if cyc >= 5.45 and relax > 0.2:
            labels = ("FACES", "SCREENS", "CARDS")
            font = QFont("Consolas")
            font.setStyleHint(QFont.Monospace)
            font.setPixelSize(11)
            font.setBold(True)
            p.setFont(font)
            fm = QFontMetricsF(font)
            x = frame.left() + 22
            y = frame.bottom() - 62
            for i, text in enumerate(labels):
                a = _ease((cyc - 5.45 - i * 0.22) / 0.25) * relax
                if a <= 0:
                    continue
                wtxt = fm.horizontalAdvance("✓  " + text) + 22
                chip = QRectF(x, y, wtxt, 24)
                p.setOpacity(intro * a)
                p.setPen(Qt.NoPen)
                p.setBrush(_alpha(GREEN, 0.14))
                p.drawRoundedRect(chip, 12, 12)
                p.setPen(QPen(_alpha(GREEN, 0.55), 1))
                p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(chip, 12, 12)
                p.setPen(GREEN)
                p.drawText(chip, Qt.AlignCenter, "✓  " + text)
                x += wtxt + 8
            p.setOpacity(intro)

        # scanlines inside the frame
        p.setOpacity(intro)
        p.drawTiledPixmap(frame.toRect(), self._lines)
        p.setClipping(False)

        # viewfinder corner brackets
        pen = QPen(QColor(255, 255, 255, 150))
        pen.setWidthF(2.2)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        ins, ln = 10.0, 24.0
        for (ax, ay, dx, dy) in ((frame.left() + ins, frame.top() + ins, 1, 1), (frame.right() - ins, frame.top() + ins, -1, 1),
                                 (frame.left() + ins, frame.bottom() - ins, 1, -1), (frame.right() - ins, frame.bottom() - ins, -1, -1)):
            p.drawLine(QPointF(ax, ay), QPointF(ax + dx * ln, ay))
            p.drawLine(QPointF(ax, ay), QPointF(ax, ay + dy * ln))

        # recording border: soft red pulse once the camera is rolling
        if t > 0.9:
            pulse = 0.5 + 0.5 * math.sin(t * 5.0)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(_alpha(RED, 0.10 + 0.22 * pulse), 4.0))
            p.drawRoundedRect(frame.adjusted(2, 2, -2, -2), 15, 15)
            p.setPen(QPen(_alpha(RED, 0.30 + 0.45 * pulse), 1.2))
            p.drawRoundedRect(frame.adjusted(0.5, 0.5, -0.5, -0.5), 16, 16)

        # REC light (glowing red), camera name, timecode, battery
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        mono.setPixelSize(11)
        mono.setBold(True)
        p.setFont(mono)
        blink = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 5.0))
        dot = QPointF(frame.left() + 34, frame.top() + 31)
        halo = QRadialGradient(dot, 16)
        halo.setColorAt(0.0, _alpha(RED, 0.65 * blink))
        halo.setColorAt(1.0, _alpha(RED, 0.0))
        p.setPen(Qt.NoPen)
        p.setBrush(halo)
        p.drawEllipse(dot, 16, 16)
        p.setBrush(_alpha(RED, 0.55 + 0.45 * blink))
        p.drawEllipse(dot, 4.6, 4.6)
        p.setBrush(_alpha(QColor("#FFD2D6"), 0.9 * blink))
        p.drawEllipse(dot + QPointF(-1.2, -1.2), 1.4, 1.4)
        p.setPen(RED)
        p.drawText(QPointF(frame.left() + 46, frame.top() + 35), "REC")
        p.setPen(QColor(255, 255, 255, 200))
        p.drawText(QPointF(frame.left() + 78, frame.top() + 35), "CAM 01")
        tc = f"00:00:{int(t) % 60:02d}:{int((t % 1) * 25):02d}"
        p.setPen(QColor(255, 255, 255, 215))
        p.drawText(QRectF(frame.left(), frame.top() + 22, frame.width() - 34, 20), Qt.AlignRight | Qt.AlignVCenter, tc)
        bx, by = frame.right() - 34 - 24 - 8 - QFontMetricsF(mono).horizontalAdvance(tc), frame.top() + 26      # battery, left of the timecode
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(_alpha(GREEN, 0.9), 1.3))
        p.drawRoundedRect(QRectF(bx, by, 20, 10), 2.5, 2.5)
        p.setPen(Qt.NoPen)
        p.setBrush(_alpha(GREEN, 0.9))
        for i in range(3):
            p.drawRect(QRectF(bx + 2 + i * 5.4, by + 2, 4, 6))
        p.drawRect(QRectF(bx + 20.5, by + 3, 2, 4))

        # exposure readout (bottom-left) and audio meters (bottom-right)
        small = QFont("Consolas")
        small.setStyleHint(QFont.Monospace)
        small.setPixelSize(10)
        p.setFont(small)
        p.setPen(QColor(255, 255, 255, 150))
        p.drawText(QPointF(frame.left() + 24, frame.bottom() - 18), "ISO 400    f/2.8    1/60    4K 30")
        mx = frame.right() - 24 - 2 * 8
        for ch in range(2):
            level = 0.35 + 0.35 * (0.5 + 0.5 * math.sin(t * (7.3 + ch * 1.7) + ch)) + 0.18 * (0.5 + 0.5 * math.sin(t * 17.0 + ch * 2))
            for seg in range(8):
                on = (seg + 1) / 8.0 <= level
                col = GREEN if seg < 5 else (AMBER if seg < 7 else RED)
                p.setPen(Qt.NoPen)
                p.setBrush(_alpha(col, 0.9 if on else 0.14))
                p.drawRoundedRect(QRectF(mx + ch * 8, frame.bottom() - 22 - seg * 5.5, 5, 3.6), 1, 1)
        p.restore()

    def _detection(self, p: QPainter, logo_rect: QRectF, box: tuple, name: str, conf: int, cyc: float, t_in: float, t_red: float, prog: float) -> None:
        a = _ease((cyc - t_in) / 0.38)
        if a <= 0:
            return
        relax = 1.0 - _ease((cyc - 6.7) / 0.45) if cyc >= 6.7 else 1.0
        x0, y0, x1, y1 = box
        r = QRectF(logo_rect.left() + logo_rect.width() * x0, logo_rect.top() + logo_rect.height() * y0,
                   logo_rect.width() * (x1 - x0), logo_rect.height() * (y1 - y0))
        grow = (1.0 - a) * 0.5
        r = r.adjusted(-r.width() * grow, -r.height() * grow, r.width() * grow, r.height() * grow)
        redacted = prog > 0.5
        locked = cyc >= t_in + 0.42
        col = QColor("#FFFFFF") if redacted else (GREEN if locked else AMBER)
        p.save()
        p.setOpacity(p.opacity() * a * relax)
        pen = QPen(col)
        pen.setWidthF(2.0)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        ln = min(r.width(), r.height()) * 0.24
        for (ax, ay, dx, dy) in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1), (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
            p.drawLine(QPointF(ax, ay), QPointF(ax + dx * ln, ay))
            p.drawLine(QPointF(ax, ay), QPointF(ax, ay + dy * ln))
        pen.setWidthF(1.0)
        pen.setStyle(Qt.DotLine)
        p.setPen(_alpha(col, 0.55))
        p.drawRect(r)
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        font.setPixelSize(11)
        font.setBold(True)
        p.setFont(font)
        text = f"{name}  REDACTED" if redacted else (f"{name}  {conf}%" if locked else "DETECTING…")
        fm = QFontMetricsF(font)
        tw = fm.horizontalAdvance(text) + 14
        chip = QRectF(r.left(), r.top() - 22, tw, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(_alpha(QColor("#07060F"), 0.9))
        p.drawRoundedRect(chip, 4, 4)
        p.setBrush(_alpha(VIOLET, 0.55) if redacted else _alpha(col, 0.22))
        p.drawRoundedRect(chip, 4, 4)
        p.setPen(col)
        p.drawText(chip, Qt.AlignCenter, text)
        p.restore()

    def _title(self, p: QPainter, frame: QRectF, t: float) -> None:
        cx = frame.center().x()
        y = frame.bottom() + 34
        k = _ease((t - 0.7) / 1.3)
        font = QFont("Inter")
        font.setPixelSize(max(30, min(46, int(frame.width() * 0.058))))
        font.setWeight(QFont.Bold)
        font.setLetterSpacing(QFont.AbsoluteSpacing, 16 * (1 - k) + 3)
        p.setFont(font)
        p.setOpacity(k)
        p.setPen(QColor("white"))
        rect = QRectF(cx - 400, y, 800, 58)
        p.drawText(rect, Qt.AlignCenter, "PrivARcy")
        # tagline
        k2 = _ease((t - 1.3) / 0.9)
        tag = QFont("Inter")
        tag.setPixelSize(14)
        tag.setLetterSpacing(QFont.AbsoluteSpacing, 1.6)
        p.setFont(tag)
        p.setOpacity(k2)
        p.setPen(QColor("#9A95B8"))
        p.drawText(QRectF(cx - 400, y + 56, 800, 24), Qt.AlignCenter, "Redacting what matters.")
        # status line + sweeping progress glow
        k3 = _ease((t - 1.8) / 0.8)
        p.setOpacity(k3)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        mono.setPixelSize(12)
        p.setFont(mono)
        caret = "▌" if int(t * 2) % 2 == 0 else " "
        p.setPen(QColor(205, 198, 245, 225))
        p.drawText(QRectF(cx - 400, y + 88, 800, 20), Qt.AlignCenter, f"{self._status} {caret}")
        track = QRectF(cx - 150, y + 116, 300, 3)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 22))
        p.drawRoundedRect(track, 1.5, 1.5)
        pos = (math.sin(t * 2.1 - 1.2) * 0.5 + 0.5)
        seg_w = 96.0
        sx = track.left() + (track.width() - seg_w) * pos
        gseg = QLinearGradient(sx, 0, sx + seg_w, 0)
        gseg.setColorAt(0.0, _alpha(BLUE, 0.0))
        gseg.setColorAt(0.5, LILAC)
        gseg.setColorAt(1.0, _alpha(VIOLET, 0.0))
        p.setBrush(gseg)
        p.drawRoundedRect(QRectF(sx, track.top() - 0.5, seg_w, 4), 2, 2)
        p.setOpacity(1.0)

    def _bars(self, p: QPainter, w: int, h: int, t: float) -> None:
        bar = max(40.0, h * 0.075)
        k = _ease(t / 0.9)
        off = (1.0 - k) * bar
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0))
        p.drawRect(QRectF(0, -off, w, bar))
        p.drawRect(QRectF(0, h - bar + off, w, bar))
        p.setPen(QPen(_alpha(LILAC, 0.22 * k), 1))
        p.drawLine(QPointF(0, bar - off), QPointF(w, bar - off))
        p.drawLine(QPointF(0, h - bar + off), QPointF(w, h - bar + off))
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        font.setPixelSize(11)
        font.setLetterSpacing(QFont.AbsoluteSpacing, 2.2)
        p.setFont(font)
        p.setOpacity(k)
        p.setPen(QColor("#7E7A99"))
        p.drawText(QRectF(28, -off, w * 0.5, bar), Qt.AlignLeft | Qt.AlignVCenter, "PRIVARCY  ·  PRIVACY REDACTION SUITE")
        p.drawText(QRectF(w * 0.5, -off, w * 0.5 - 28, bar), Qt.AlignRight | Qt.AlignVCenter, f"v{getattr(privarcy, '__version__', '')}")
        p.setPen(QColor("#7E7A99"))
        p.drawText(QRectF(28, h - bar + off, w * 0.5, bar), Qt.AlignLeft | Qt.AlignVCenter, "SCENE 01   ·   TAKE 03")
        p.drawText(QRectF(w * 0.5, h - bar + off, w * 0.5 - 28, bar), Qt.AlignRight | Qt.AlignVCenter, "24 FPS   ·   2.39 : 1")
        p.setOpacity(1.0)

    def _grain(self, p: QPainter, w: int, h: int) -> None:
        rng = self._rng
        pts = QPolygonF([QPointF(rng.random() * w, rng.random() * h) for _ in range(220)])
        p.setPen(QPen(QColor(255, 255, 255, 22), 1.2))
        p.drawPoints(pts)
