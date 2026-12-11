"""Motion and depth for the interface.

Everything here is short (150-300 ms), cleans up after itself (graphics effects are removed when a fade ends, so a
live video canvas is never left rendering through an effect) and can be switched off with ``PRIVARCY_ANIM=0``
(the test-suite does, so tests never wait for animations).
"""

from __future__ import annotations

import os
from typing import List, Optional

from PyQt5.QtCore import QEasingCurve, QEvent, QObject, QPoint, QPropertyAnimation, QRect, QTimer, QVariantAnimation, Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QFrame, QGraphicsDropShadowEffect, QGraphicsOpacityEffect, QLayout, QWidget


def enabled() -> bool:
    return os.environ.get("PRIVARCY_ANIM", "1").strip().lower() not in ("0", "false", "off", "no")


def _alive(obj) -> bool:
    try:
        from PyQt5 import sip
        return not sip.isdeleted(obj)
    except Exception:       # pragma: no cover
        return True


# ----------------------------------------------------------------------------------------------------- fades
def fade_in(widget: QWidget, ms: int = 240, delay: int = 0, slide: int = 0) -> None:
    """Fade ``widget`` in (optionally rising ``slide`` px). Skipped if the widget already has a graphics effect."""
    if not enabled() or widget is None or widget.graphicsEffect() is not None:
        return
    effect = QGraphicsOpacityEffect(widget)
    effect.setOpacity(0.0)
    widget.setGraphicsEffect(effect)
    anim = QPropertyAnimation(effect, b"opacity", widget)
    anim.setDuration(ms)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.setEasingCurve(QEasingCurve.OutCubic)

    def done() -> None:
        if _alive(widget) and widget.graphicsEffect() is effect:
            widget.setGraphicsEffect(None)

    anim.finished.connect(done)
    if delay > 0:
        timer = QTimer(widget)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: _alive(widget) and _alive(anim) and anim.start())
        timer.start(delay)
    else:
        anim.start()


def pop_in(widget: QWidget, dx: int = 0, dy: int = 0, ms: int = 200) -> None:
    """Fade a manually positioned widget (a menu) in while it glides ``dx``/``dy`` px into place."""
    if not enabled():
        return
    end = widget.pos()
    fade_in(widget, ms)
    anim = QPropertyAnimation(widget, b"pos", widget)
    anim.setDuration(ms)
    anim.setStartValue(end + QPoint(dx, dy))
    anim.setEndValue(end)
    anim.setEasingCurve(QEasingCurve.OutCubic)
    anim.start()


def _collect(layout: QLayout, out: List[QWidget]) -> None:
    for i in range(layout.count()):
        item = layout.itemAt(i)
        w = item.widget()
        if w is not None:
            if not (w.isHidden() and w.testAttribute(Qt.WA_WState_ExplicitShowHide)):
                out.append(w)
        elif item.layout() is not None:
            _collect(item.layout(), out)


def stagger(layout: QLayout, step: int = 45, ms: int = 260, limit: int = 14) -> None:
    """Cascade the widgets of a page body in, top to bottom."""
    if not enabled():
        return
    widgets: List[QWidget] = []
    _collect(layout, widgets)
    widgets = widgets[:limit]
    if not widgets:
        return
    step = min(step, 340 // len(widgets))
    for i, w in enumerate(widgets):
        fade_in(w, ms, delay=i * step)


# ----------------------------------------------------------------------------------------------------- depth
class HoverEffect(QObject):
    """Soft drop shadow that blooms when the pointer is over the widget (a 'lift' / glow)."""

    def __init__(self, widget: QWidget, color: QColor, rest=(22, 4, 26), hot=(40, 12, 60), set_property: bool = False) -> None:
        super().__init__(widget)
        self.widget, self.color, self.rest, self.hot, self.set_property = widget, QColor(color), rest, hot, set_property
        self.effect = QGraphicsDropShadowEffect(widget)
        self.effect.setOffset(0, rest[1])
        self.effect.setBlurRadius(rest[0])
        self._paint(0.0)
        widget.setGraphicsEffect(self.effect)
        widget.setAttribute(Qt.WA_Hover, True)
        widget.installEventFilter(self)
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(190)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(lambda v: self._paint(float(v)))
        self._t = 0.0

    def _paint(self, t: float) -> None:
        if not _alive(self.widget) or not _alive(self.effect):
            return
        self._t = t
        blur = self.rest[0] + (self.hot[0] - self.rest[0]) * t
        dy = self.rest[1] + (self.hot[1] - self.rest[1]) * t
        alpha = self.rest[2] + (self.hot[2] - self.rest[2]) * t
        c = QColor(self.color)
        c.setAlpha(int(alpha))
        self.effect.setBlurRadius(blur)
        self.effect.setOffset(0, dy)
        self.effect.setColor(c)

    def _go(self, target: float) -> None:
        if not enabled():
            self._paint(target)
            return
        self._anim.stop()
        self._anim.setStartValue(self._t)
        self._anim.setEndValue(target)
        self._anim.start()

    def eventFilter(self, obj, event) -> bool:
        # Qt may call this while the widget is being destroyed, after our Python attributes are already gone.
        widget = self.__dict__.get("widget")
        if widget is None or obj is not widget:
            return False
        try:
            t = event.type()
            if (t == QEvent.Enter or t == QEvent.HoverEnter) and widget.isEnabled():
                self._go(1.0)
                self._flag(True)
            elif t == QEvent.Leave or t == QEvent.HoverLeave:
                self._go(0.0)
                self._flag(False)
        except RuntimeError:             # underlying C++ object already deleted
            pass
        return False

    def _flag(self, on: bool) -> None:
        if self.set_property:
            self.widget.setProperty("lift", on)
            self.widget.style().unpolish(self.widget)
            self.widget.style().polish(self.widget)


def lift(card: QWidget) -> HoverEffect:
    """Resting soft shadow under a card that deepens and tints its border on hover."""
    return HoverEffect(card, QColor(60, 30, 160), rest=(26, 6, 30), hot=(44, 14, 70), set_property=True)


def glow(button: QWidget) -> HoverEffect:
    """Violet glow under a primary button, visible on hover only."""
    return HoverEffect(button, QColor(108, 71, 255), rest=(0, 3, 0), hot=(24, 5, 120))


# -------------------------------------------------------------------------------------------- sliding highlight
class SlidingHighlight(QFrame):
    """The violet selection pill behind the sidebar's active item; it glides to the newly chosen item."""

    def __init__(self, parent: QWidget, margin_left: int = 14, margin_right: int = 14) -> None:
        super().__init__(parent)
        self.setObjectName("NavIndicator")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._ml, self._mr = margin_left, margin_right
        self._target: Optional[QWidget] = None
        glow_fx = QGraphicsDropShadowEffect(self)
        glow_fx.setBlurRadius(26)
        glow_fx.setOffset(0, 0)
        glow_fx.setColor(QColor(124, 92, 255, 105))
        self.setGraphicsEffect(glow_fx)
        self._anim = QPropertyAnimation(self, b"geometry", self)
        self._anim.setDuration(300)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.hide()
        parent.installEventFilter(self)

    def follow(self, button: QWidget, animate: bool = True) -> None:
        self._target = button
        self.sync(animate)
        QTimer.singleShot(0, self._deferred_sync)

    def _rect(self) -> Optional[QRect]:
        b = self._target
        if b is None:
            return None
        parent = self.parentWidget()
        if parent is None:
            return None
        width = parent.width() - self._ml - self._mr
        if width <= 0 or b.height() <= 0:
            return None
        top_y = parent.mapFromGlobal(b.mapToGlobal(QPoint(0, 0))).y()
        return QRect(self._ml, top_y, width, b.height())

    def sync(self, animate: bool = False) -> None:
        rect = self._rect()
        if rect is None:
            return
        was_visible = self.isVisible()
        self._anim.stop()
        if animate and enabled() and was_visible and self.geometry() != rect:
            self._anim.setStartValue(self.geometry())
            self._anim.setEndValue(rect)
            self._anim.start()
        else:
            self.setGeometry(rect)
        self.show()
        self.lower()

    def eventFilter(self, obj, event) -> bool:
        try:
            if obj is self.parentWidget() and event.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest):
                QTimer.singleShot(0, self._deferred_sync)
        except (RuntimeError, AttributeError):      # being destroyed
            pass
        return False

    def _deferred_sync(self) -> None:
        if _alive(self) and self._anim.state() != QPropertyAnimation.Running:
            self.sync(False)


# --------------------------------------------------------------------------------------------------- pulsing
class Pulse(QObject):
    """Gentle looping fade used for the 'working' indicator."""

    def __init__(self, apply, low: float = 0.4, high: float = 1.0, ms: int = 950) -> None:
        super().__init__()
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(low)
        self._anim.setKeyValueAt(0.5, high)
        self._anim.setEndValue(low)
        self._anim.setDuration(ms)
        self._anim.setLoopCount(-1)
        self._anim.setEasingCurve(QEasingCurve.InOutSine)
        self._anim.valueChanged.connect(lambda v: apply(float(v)))

    def start(self) -> None:
        if enabled():
            self._anim.start()

    def stop(self) -> None:
        self._anim.stop()
