from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QPushButton

from privarcy.app.pages.settings import SettingsPage
from privarcy.app.sound_feedback import ButtonSoundFeedback, saved_sound_volume
from privarcy.app.widgets import ToggleSwitch


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


def test_toggle_switch_changes_state_on_click(qapp):
    toggle = ToggleSwitch()
    toggle.show()
    qapp.processEvents()
    assert toggle.sizeHint().width() == 52
    assert toggle.sizeHint().height() == 30

    QTest.mouseClick(toggle, Qt.LeftButton, pos=QPoint(10, 15))
    assert toggle.isChecked()
    QTest.mouseClick(toggle, Qt.LeftButton, pos=QPoint(42, 15))
    assert not toggle.isChecked()
    toggle.close()


def test_sound_volumes_mute_independently(qapp):
    feedback = ButtonSoundFeedback(qapp)
    hover_sound, click_sound = Mock(), Mock()
    feedback._hover_sound = hover_sound
    feedback._click_sound = click_sound
    button = QPushButton()

    try:
        feedback.set_hover_volume(0)
        feedback.set_click_volume(40)
        feedback.eventFilter(button, QEvent(QEvent.Enter))
        feedback.eventFilter(
            button,
            QMouseEvent(QEvent.MouseButtonRelease, QPointF(), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
        )
        assert hover_sound.play.call_count == 0
        assert click_sound.play.call_count == 1

        feedback.set_hover_volume(25)
        feedback.set_click_volume(0)
        feedback.eventFilter(button, QEvent(QEvent.Enter))
        feedback.eventFilter(
            button,
            QMouseEvent(QEvent.MouseButtonRelease, QPointF(), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
        )
        assert hover_sound.play.call_count == 1
        assert click_sound.play.call_count == 1
        assert hover_sound.setVolume.call_args.args == (0.25,)
        assert click_sound.setVolume.call_args.args == (0.0,)
    finally:
        qapp.removeEventFilter(feedback)
        feedback._cleanup()
        feedback.deleteLater()


def test_settings_sound_toggles_persist_and_apply_values(qapp, tmp_path):
    from PyQt5.QtCore import QSettings

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    feedback = Mock()
    config = SimpleNamespace(
        redaction_method="Blur",
        enabled_classes={"face"},
        screen_policy="redact_all",
        hold_missed_detections=True,
        temporal_smoothing=5,
        ocr_enabled=False,
        detection_interval=1,
        live_ocr_enabled=False,
    )
    app = SimpleNamespace(
        settings=settings,
        sound_feedback=feedback,
        service=SimpleNamespace(config=config, model_paths={"offline": "", "realtime": ""}),
        default_face_mode="auto",
    )
    page = SettingsPage(app)
    try:
        assert page.hover_sounds.isChecked()
        assert page.click_sounds.isChecked()
        page.hover_sounds.setChecked(False)
        page.click_sounds.setChecked(False)
        assert settings.value("hover_sound_enabled", type=bool) is False
        assert settings.value("click_sound_enabled", type=bool) is False
        feedback.set_hover_volume.assert_called_with(0)
        feedback.set_click_volume.assert_called_with(0)
        page.hover_sounds.setChecked(True)
        page.click_sounds.setChecked(True)
        assert settings.value("hover_sound_enabled", type=bool) is True
        assert settings.value("click_sound_enabled", type=bool) is True
        feedback.set_hover_volume.assert_called_with(12)
        feedback.set_click_volume.assert_called_with(16)
    finally:
        page.close()
        page.deleteLater()
        qapp.processEvents()


def test_saved_sound_volume_migrates_legacy_toggle(tmp_path):
    from PyQt5.QtCore import QSettings

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    settings.setValue("hover_sounds", False)
    settings.setValue("click_sounds", True)
    assert saved_sound_volume(settings, "hover_sound_volume", "hover_sound_enabled", "hover_sounds", 12) == 0
    assert saved_sound_volume(settings, "click_sound_volume", "click_sound_enabled", "click_sounds", 16) == 16
    settings.setValue("hover_sound_volume", 45)
    assert saved_sound_volume(settings, "hover_sound_volume", "hover_sound_enabled", "hover_sounds", 12) == 45
    settings.setValue("hover_sound_enabled", False)
    assert saved_sound_volume(settings, "hover_sound_volume", "hover_sound_enabled", "hover_sounds", 12) == 0
    settings.setValue("hover_sound_enabled", True)
    assert saved_sound_volume(settings, "hover_sound_volume", "hover_sound_enabled", "hover_sounds", 12) == 45
