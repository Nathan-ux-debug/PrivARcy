"""Soft, non-blocking hover and click feedback for desktop buttons."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QEvent, QObject, Qt, QUrl
from PyQt5.QtMultimedia import QSoundEffect
from PyQt5.QtWidgets import QAbstractButton


def saved_sound_volume(settings, volume_key: str, toggle_key: str, legacy_key: str, default: int) -> int:
    value = settings.value(volume_key, None)
    enabled = settings.value(toggle_key, None)
    if enabled is not None:
        if not settings.value(toggle_key, False, type=bool):
            return 0
        if value is None or int(value) <= 0:
            return default
        return max(0, min(100, int(value)))
    if value is not None:
        return max(0, min(100, int(value)))
    return default if settings.value(legacy_key, True, type=bool) else 0


class ButtonSoundFeedback(QObject):
    def __init__(self, app) -> None:
        super().__init__(app)
        assets = Path(__file__).with_name("assets")
        self._hover_volume = 12
        self._click_volume = 16
        self._hover_sound = self._load_sound(assets / "hover_primary.wav", self._hover_volume)
        self._click_sound = self._load_sound(assets / "click_primary.wav", self._click_volume)
        app.installEventFilter(self)
        app.aboutToQuit.connect(self._cleanup)

    def set_hover_volume(self, volume: int) -> None:
        self._hover_volume = max(0, min(100, int(volume)))
        self._hover_sound.setVolume(self._hover_volume / 100)

    def set_click_volume(self, volume: int) -> None:
        self._click_volume = max(0, min(100, int(volume)))
        self._click_sound.setVolume(self._click_volume / 100)

    def _load_sound(self, path: Path, volume: int) -> QSoundEffect:
        sound = QSoundEffect(self)
        sound.setSource(QUrl.fromLocalFile(str(path)))
        sound.setVolume(volume / 100)
        return sound

    def eventFilter(self, obj, event) -> bool:
        if isinstance(obj, QAbstractButton) and obj.isEnabled():
            mouse_click = event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton
            keyboard_click = (
                event.type() == QEvent.KeyPress
                and event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space)
                and not event.isAutoRepeat()
            )
            if event.type() == QEvent.Enter:
                if self._hover_volume:
                    self._hover_sound.play()
            elif self._click_volume and (mouse_click or keyboard_click):
                self._click_sound.play()
        return False

    def _cleanup(self) -> None:
        self._hover_sound.stop()
        self._click_sound.stop()
