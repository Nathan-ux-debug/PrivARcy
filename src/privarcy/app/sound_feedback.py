"""Soft, non-blocking click feedback for desktop buttons."""

from __future__ import annotations

import math
import os
import struct
import tempfile
import wave

from PyQt5.QtCore import QEvent, QObject, Qt, QUrl
from PyQt5.QtMultimedia import QSoundEffect
from PyQt5.QtWidgets import QAbstractButton


class ButtonSoundFeedback(QObject):
    def __init__(self, app) -> None:
        super().__init__(app)
        handle, self._path = tempfile.mkstemp(prefix="privarcy-click-", suffix=".wav")
        os.close(handle)
        self._write_sound(self._path)
        self._sound = QSoundEffect(self)
        self._sound.setSource(QUrl.fromLocalFile(self._path))
        self._sound.setVolume(0.12)
        app.installEventFilter(self)
        app.aboutToQuit.connect(self._cleanup)

    @staticmethod
    def _write_sound(path: str) -> None:
        rate = 22050
        samples = []
        for i in range(int(rate * 0.065)):
            t = i / rate
            envelope = min(1.0, t * 180) * max(0.0, 1.0 - t / 0.065)
            tone = math.sin(2 * math.pi * 660 * t) + 0.35 * math.sin(2 * math.pi * 990 * t)
            samples.append(struct.pack("<h", int(6500 * envelope * tone)))
        with wave.open(path, "wb") as sound_file:
            sound_file.setnchannels(1)
            sound_file.setsampwidth(2)
            sound_file.setframerate(rate)
            sound_file.writeframes(b"".join(samples))

    def eventFilter(self, obj, event) -> bool:
        if isinstance(obj, QAbstractButton) and obj.isEnabled():
            mouse_click = event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton
            keyboard_click = event.type() == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space)
            if mouse_click or keyboard_click:
                self._sound.play()
        return False

    def _cleanup(self) -> None:
        self._sound.stop()
        try:
            os.remove(self._path)
        except FileNotFoundError:
            pass
