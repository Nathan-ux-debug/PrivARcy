"""UI integration tests (offscreen Qt).

REAL: Qt widgets, BackendService, storage, pipeline, correction log, rule store, face policy, preview engine.
MOCK: the YOLO model (scripted detections) and the camera (synthetic frames).
Screenshots are written to $PRIVARCY_SHOTS (default: <tmp>/screenshots) so a human can look at them.
"""
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PRIVARCY_ANIM", "0")
os.environ.setdefault("PRIVARCY_SKIP_SPLASH", "1")
from types import SimpleNamespace
from unittest.mock import Mock

# Import torch BEFORE PyQt5 on Windows to avoid c10.dll initialisation errors
# when CUDA PyTorch is installed in the test environment (mirrors privarcy.app.main).
try:
    import torch  # noqa: F401
except Exception:
    pass

import cv2
import pytest
from PyQt5.QtCore import QEvent, QObject, QPointF, Qt, pyqtSignal
from PyQt5.QtGui import QKeyEvent, QMouseEvent
from PyQt5.QtWidgets import QApplication, QCheckBox, QWidget

from privarcy.app import theme
from privarcy.app.canvas import FrameCanvas
from tests.pipeline.test_live_faces import Cap
from tests.support.fakes import FakeYolo, gradient_frame

SHOTS = Path(os.environ.get("PRIVARCY_SHOTS", Path(tempfile.gettempdir()) / "privarcy_screenshots"))
SHOTS.mkdir(parents=True, exist_ok=True)
FACE_A, FACE_B = (40, 50, 130, 150), (300, 60, 390, 160)


def pump(app, seconds=0.0, until=None, timeout=15.0):
    end = time.time() + (timeout if until else seconds)
    while time.time() < end:
        app.processEvents()
        if until and until():
            return True
        time.sleep(0.01)
    return until() if until else True


def make_video(path, frames=40, w=480, h=320):
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for i in range(frames):
        f = gradient_frame(w, h)
        f[50:150, 40:130] = (60, 120, 200)        # two distinct flat "faces"
        f[60:160, 300:390] = (200, 90, 60)
        wr.write(f)
    wr.release()
    return path


@pytest.fixture(scope="module")
def qapp():
    from privarcy.app import theme
    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(theme.stylesheet())
    return app


@pytest.fixture(scope="module")
def window(qapp, tmp_path_factory):
    import privarcy.app.shell as shell
    from privarcy.services.backend import BackendService

    tmp = tmp_path_factory.mktemp("proj")
    both = [("face", 0.95, FACE_A), ("face", 0.95, FACE_B), ("id_card", 0.62, (250, 220, 400, 300)), ("credit_card", 0.9, (200, 250, 300, 300))]
    model = FakeYolo([both] * 100000)
    service = BackendService(tmp / "data", model=model)
    service.update_settings(ocr_enabled=False, redaction_method="Solid Mask", detection_interval=1)
    service.discover_cameras = lambda max_index=5: []   # never probe physical host cameras in offscreen UI tests

    class FakeLoader(QObject):
        loaded = pyqtSignal(object)
        failed = pyqtSignal(str)
        def start(self):
            self.loaded.emit(service)
    shell.BackendLoader = FakeLoader
    from PyQt5.QtCore import QSettings
    win = shell.MainWindow("", settings=QSettings(str(tmp / "ui.ini"), QSettings.IniFormat))
    win.resize(1360, 900)
    win.show()
    win.tmp, win.model = tmp, model
    pump(qapp, 0.3)
    yield win
    win.close()


def shot(win, name):
    QApplication.processEvents()
    win.grab().save(str(SHOTS / f"{name}.png"))


def test_processing_worker_coalesces_scrub_preview_requests(qapp):
    from privarcy.app.workers import ProcessingWorker

    frame = gradient_frame(16, 12)

    class Preview:
        def analyze(self, _frame, frame_number):
            return frame_number

    class Service:
        def run_job(self, _path, **callbacks):
            callbacks["on_processed_frame"](frame, 1, 5)
            callbacks["on_frame"](1, 5)
            return object()

    worker = ProcessingWorker(Service(), "video.mp4", preview_engine=Preview())
    received = []
    worker.preview_ready.connect(lambda number, result: received.append((number, result)))
    worker.request_preview(frame, 2)
    worker.request_preview(frame, 4)
    worker.run()

    number, latest = worker.latest_processed_frame()
    assert number == 1 and latest is frame
    assert received == [(4, 4)]


def test_button_sounds_use_hover_and_click_feedback(qapp):
    from PyQt5.QtWidgets import QPushButton

    from privarcy.app.sound_feedback import ButtonSoundFeedback

    feedback = ButtonSoundFeedback(qapp)
    assert feedback._hover_sound.source().toLocalFile().endswith("hover_primary.wav")
    assert feedback._click_sound.source().toLocalFile().endswith("click_primary.wav")
    hover_sound, click_sound = Mock(), Mock()
    feedback._hover_sound = hover_sound
    feedback._click_sound = click_sound
    button = QPushButton()
    try:
        feedback.eventFilter(button, QEvent(QEvent.Enter))
        feedback.eventFilter(
            button,
            QMouseEvent(QEvent.MouseButtonRelease, QPointF(), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
        )
        feedback.eventFilter(
            button,
            QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier),
        )
        feedback.eventFilter(
            button,
            QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, "", True, 2),
        )

        assert hover_sound.play.call_count == 1
        assert click_sound.play.call_count == 2
        feedback.set_hover_volume(0)
        feedback.eventFilter(button, QEvent(QEvent.Enter))
        feedback.eventFilter(
            button,
            QMouseEvent(QEvent.MouseButtonRelease, QPointF(), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
        )
        assert hover_sound.play.call_count == 1
        assert click_sound.play.call_count == 3
        feedback.set_click_volume(0)
        feedback.eventFilter(
            button,
            QMouseEvent(QEvent.MouseButtonRelease, QPointF(), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
        )
        assert click_sound.play.call_count == 3
        feedback.set_click_volume(40)
    finally:
        qapp.removeEventFilter(feedback)
        feedback._cleanup()
        feedback.deleteLater()


def test_saved_sound_volume_migrates_legacy_toggles(tmp_path):
    from PyQt5.QtCore import QSettings

    from privarcy.app.sound_feedback import saved_sound_volume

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


def test_starts_with_two_mode_cards_and_no_face_registry(qapp, window):
    assert window.top_stack.currentIndex() == 2
    assert "Face Registry" not in window.nav_buttons and "Face Registry" not in window.pages
    texts = [w.text() for w in window.pages["Dashboard"].findChildren(type(window.brand_name))]
    assert any("Offline" in t for t in texts) and any("Realtime" in t for t in texts)
    shot(window, "01_dashboard")


def test_all_sections_navigable(qapp, window):
    for name in ["Dashboard", "Video Processing", "Live Camera", "Review Queue", "Correction Log", "History & Outputs", "Settings"]:
        window.navigate(name)
        pump(qapp, 0.05)
        assert window.page_stack.currentWidget() is window.pages[name]
        assert window.nav_buttons[name].isChecked()


def test_sidebar_is_big_with_icons_and_status_pill(qapp, window):
    assert window.sidebar.width() >= 260
    assert all(not b.icon().isNull() and b.iconSize().width() >= 22 for name, b in window.nav_buttons.items())
    assert "OCR" in window.status_pill.text() or "Models" in window.status_pill.text()


def test_settings_hover_menu_opens_navigates_and_closes(qapp, window):
    window.navigate("Dashboard")
    window.settings_hover.show()
    pump(qapp, 0.05)
    menu = window.settings_menu
    assert menu.isVisible() and {"redaction", "classes", "thresholds", "camera", "storage", "engines", "privacy"} <= set(menu.items)
    shot(window, "02_settings_menu")
    menu.items["classes"].click()
    pump(qapp, 0.05)
    assert window.current == "Settings" and not menu.isVisible()
    settings_page = window.pages["Settings"]
    sound_feedback = Mock()
    window.sound_feedback = sound_feedback
    for toggle, setting, setter, volume in (
        (settings_page.hover_sounds, "hover_sound_enabled", sound_feedback.set_hover_volume, 12),
        (settings_page.click_sounds, "click_sound_enabled", sound_feedback.set_click_volume, 16),
    ):
        previous = toggle.isChecked()
        toggle.setChecked(not previous)
        assert window.settings.value(setting, type=bool) == (not previous)
        setter.assert_called_with(volume if not previous else 0)
        toggle.setChecked(previous)
        setter.assert_called_with(volume if previous else 0)
    window.sound_feedback = None
    window.profile_hover.show()
    assert window.profile_menu.isVisible() and {"prefs", "about", "docs", "changelog", "diag"} <= set(window.profile_menu.items)
    shot(window, "03_profile_menu")
    window.profile_hover.hide()
    assert not window.profile_menu.isVisible()


def test_offline_and_realtime_model_paths_are_saved_separately(qapp, window):
    page = window.pages["Settings"]
    window.navigate("Settings")
    offline_path = window.service.model_paths["offline"]
    original_realtime_path = window.service.model_paths["realtime"]
    original_realtime_model = window.service._models["realtime"]
    realtime_path = "realtime-test.pt"
    page.offline_model.setText(offline_path)
    page.realtime_model.setText(realtime_path)
    try:
        page.save()
        assert window.service.model_paths == {"offline": offline_path, "realtime": realtime_path}
        assert window.settings.value("offline_model_path") == offline_path
        assert window.settings.value("realtime_model_path") == realtime_path
    finally:
        window.service.configure_models(offline_path, original_realtime_path)
        window.service._models["realtime"] = original_realtime_model
        window.settings.setValue("realtime_model_path", original_realtime_path)
        page.realtime_model.setText(original_realtime_path)


def test_hover_menu_closes_by_itself_after_the_pointer_leaves(qapp, window):
    window.settings_hover.show()
    window.settings_hover._timer.setInterval(30)
    window.settings_hover._timer.start()
    assert pump(qapp, until=lambda: not window.settings_menu.isVisible(), timeout=3)


def test_sidebar_collapse_and_expand(qapp, window):
    window.set_collapsed(True, animate=False)
    pump(qapp, 0.05)
    assert window.sidebar.width() < 100 and window.nav_buttons["Dashboard"].text() == ""
    window.set_collapsed(False, animate=False)
    assert window.sidebar.width() >= 260 and "Dashboard" in window.nav_buttons["Dashboard"].text()


def test_review_badge_remains_visible_when_sidebar_is_collapsed(qapp, window, monkeypatch):
    monkeypatch.setattr(window.service, "overview", lambda: {"pending_review": 7})
    window.refresh_badges()
    badge = window.review_badge
    assert badge.isVisible() and badge.text() == "7"
    window.set_collapsed(True, animate=False)
    assert badge.isVisible() and badge.text() == "7"
    assert badge.geometry().right() <= window.nav_buttons["Review Queue"].rect().right()
    monkeypatch.setattr(window.service, "overview", lambda: {"pending_review": 0})
    window.refresh_badges()
    assert not badge.isVisible()
    window.set_collapsed(False, animate=False)


def test_legacy_every_face_default_is_migrated_to_auto(qapp, window, tmp_path):
    from PyQt5.QtCore import QSettings

    from privarcy.app.shell import MainWindow

    settings = QSettings(str(tmp_path / "legacy.ini"), QSettings.IniFormat)
    settings.setValue("default_face_mode", "every")
    migrated = MainWindow(autoload=False, settings=settings)
    migrated._reveal(window.service)

    assert migrated.default_face_mode == "auto"
    assert settings.value("default_face_mode") == "auto"
    assert migrated.pages["Video Processing"].mode.current() == "auto"

    migrated.service = None
    migrated.close()
    migrated.deleteLater()
    pump(qapp, 0.05)


def test_invalid_video_gives_clear_error(qapp, window, tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"nope")
    window.open_video(str(bad))
    page = window.pages["Video Processing"]
    assert page.banner.isVisible() and "can't be processed" in page.banner.text.text()
    assert not page.start_btn.isEnabled()


def test_editor_preview_responds_instantly_to_every_option_without_new_inference(qapp, window, tmp_path):
    src = make_video(tmp_path / "clip.mp4")
    window.open_video(str(src))
    page = window.pages["Video Processing"]
    assert page.canvas.minimumHeight() >= 600
    assert page.scan_worker is not None and page._playing
    assert pump(qapp, until=lambda: page.analysis is not None, timeout=30), "scan + analysis did not finish"
    assert len(page.policy.book.identities()) == 2 and len(page._tiles) == 2
    page._stop_play()
    assert pump(qapp, until=lambda: page._analyze_worker is None, timeout=5)
    shot(window, "04_editor_auto")
    calls = window.model.calls
    def region_is_masked(box):
        x1, y1, x2, y2 = box
        return bool((page.preview.render(page.analysis, page.plan).image[y1:y2, x1:x2] == 0).all())
    assert region_is_masked(FACE_A) and region_is_masked(FACE_B)             # auto: everyone blurred
    first = next(iter(page._tiles))
    page._tile_clicked(first)                                                # keep Face 01 visible
    assert page.policy.decide(first)[0] is False
    visible = [b for b in (FACE_A, FACE_B) if not region_is_masked(b)]
    assert len(visible) == 1
    page.chips["credit_card"].setChecked(False)                              # chip off -> card no longer redacted
    assert window.service.config.enabled_classes.isdisjoint({"credit_card"})
    page.chips["credit_card"].setChecked(True)
    assert list(page.mode.buttons) == ["auto", "selected"]
    assert sum(region_is_masked(b) for b in (FACE_A, FACE_B)) == 1           # Auto respects the chosen visible face
    page.mode.set_current("selected")
    assert not region_is_masked(FACE_A) and not region_is_masked(FACE_B)     # nobody selected yet
    page._tile_clicked(first)
    assert sum(region_is_masked(b) for b in (FACE_A, FACE_B)) == 1
    assert window.model.calls == calls, "options must never trigger the detector again"
    assert "Blur selected" in page.summary_label.text()
    shot(window, "05_editor_selected")


def test_completed_video_job_cannot_be_started_again(qapp, window, monkeypatch):
    from privarcy.app.pages.video import VideoPage

    calls = []

    def finish_job(_path, **callbacks):
        calls.append(1)
        frame = gradient_frame(64, 48)
        callbacks["on_processed_frame"](frame, 1, 1)
        callbacks["on_frame"](1, 1)
        return SimpleNamespace(
            cancelled=False, frames=1, redactions=0, detections=[], warnings=[], summary={},
            output_path="", processing_time=0.01, avg_fps=100,
        )

    monkeypatch.setattr(window.service, "run_job", finish_job)
    page = VideoPage(window)
    page.video_path = "mock-video.mp4"
    page.preview = object()
    page.start_btn.setEnabled(True)
    page.start()
    assert pump(qapp, until=lambda: page.worker is None, timeout=5)

    assert page.start_btn.text() == "Completed"
    assert not page.start_btn.isEnabled()
    assert page.canvas._size == (64, 48)
    page.start_btn.click()
    assert len(calls) == 1
    page.close()


def test_processing_scrub_queues_analysis_without_showing_raw_frame(qapp, window, tmp_path):
    from privarcy.app.pages.video import VideoPage

    source = make_video(tmp_path / "scrub.mp4", frames=3)
    requests = []
    page = VideoPage(window)
    page.video_path = str(source)
    page.info = window.service.validate_video(str(source))
    page.preview = object()
    page.frame_index = 1
    page._follow_processing = False
    page.worker = SimpleNamespace(request_preview=lambda frame, index: requests.append((frame, index)))

    page._load_frame()
    assert pump(qapp, until=lambda: bool(requests), timeout=5)
    assert pump(qapp, until=lambda: page._frame_read_worker is None, timeout=5)
    frame, index = requests[0]

    assert index == 1 and frame is not None
    assert page.canvas._size == (0, 0)
    assert page.canvas.busy_text == "Waiting for redacted preview…"
    assert page.worker is not None
    page.worker = None
    page.shutdown()
    page.close()


def test_processing_from_the_editor_respects_the_face_choice(qapp, window):
    page = window.pages["Video Processing"]
    page.mode.set_current("selected")
    ids = list(page._tiles)
    page.policy.set_selected({ids[1]})
    page._refresh_faces()
    page.plan.manual.clear()
    page._stop_play()
    assert pump(qapp, until=lambda: page._analyze_worker is None, timeout=5)
    page.start()
    assert not page.start_btn.isEnabled() and page.cancel_btn.isEnabled()
    assert pump(qapp, until=lambda: page.worker is None, timeout=90)
    assert page.status_pill.text() == "Completed" and page.result_card.isVisible()
    job = window.service.get_history(1)[0]
    cap = cv2.VideoCapture(job.output_path); ok, last = cap.read(); cap.release()
    masked = [bool(last[y1 + 12:y2 - 12, x1 + 12:x2 - 12].mean() < 12) for (x1, y1, x2, y2) in (FACE_A, FACE_B)]   # lossy codec: compare means
    assert masked.count(True) == 1                                           # exactly the selected person is blurred
    shot(window, "07_editor_done")


def test_dashboard_and_history_show_real_job(qapp, window):
    window.navigate("Dashboard"); pump(qapp, 0.1)
    assert "clip.mp4" in [w.text() for w in window.pages["Dashboard"].findChildren(type(window.brand_name)) if w.text() == "clip.mp4"]
    window.navigate("History & Outputs"); pump(qapp, 0.1)



def test_review_confirm_logs_and_updates_video(qapp, window):
    window.navigate("Review Queue"); pump(qapp, 0.2)
    page = window.pages["Review Queue"]
    assert page.list_card.minimumHeight() >= 600 and page.detail.minimumHeight() >= 600
    assert len(page.items) == 1 and page.current["label"] == "id_card"
    assert all(isinstance(check, QCheckBox) for check in page._review_checks.values())
    assert page.confirm_btn.isEnabled()
    shot(window, "06_review")
    page.note.setText("looks like a real ID")
    page.confirm_btn.click()
    assert pump(qapp, until=lambda: page.worker is None and not page.items, timeout=30)
    assert "Confirmed: redacted 40" in page.banner.text.text()
    recs = window.service.list_corrections()
    assert recs[0].decision == "accepted" and recs[0].confidence > 0.6 and recs[0].bbox[2] > recs[0].bbox[0]
    assert window.service.overview()["pending_review"] == 0


def test_manual_blur_in_the_editor(qapp, window, tmp_path):
    window.open_video(str(make_video(tmp_path / "manual.mp4", frames=3)))
    page = window.pages["Video Processing"]
    assert page._playing
    page.tabs.set_current("manual")
    page.canvas.mark_move_started.emit()
    assert not page._playing
    assert pump(qapp, until=lambda: page.analysis is not None, timeout=30), "manual preview did not load"
    page._region_drawn(10, 10, 100, 40)
    assert len(page.plan.manual) == 1 and page.stack.currentIndex() == 1
    page.method.buttons["Pixelate"].click()
    assert window.service.config.redaction_method == "Pixelate"
    pixelated = page.preview.render(page.analysis, page.plan, 0.0).image
    page.method.buttons["Blur"].click()
    out = page.preview.render(page.analysis, page.plan, 0.0).image
    assert not (pixelated == out).all()
    assert (out[12:38, 12:98] != page.analysis.frame[12:38, 12:98]).any()
    page.manual.undo()
    assert not page.plan.manual
    page.manual.tiles["brush"].setChecked(True)
    page._stroke_drawn([(20, 20), (50, 25), (90, 30)])
    assert len(page.plan.manual) == 1 and page.plan.manual[0].shape == "brush"
    page.manual.undo()
    page.method.buttons["Solid Mask"].click()
    page.tabs.set_current("auto")




def test_corrections_page_is_central_decision_history(qapp, window):
    svc = window.service
    svc.correction_db.record_decision("confirmed:1", [1, 2, 3, 4], "accepted", "credit_card", 0.92)
    svc.correction_db.record_decision("rejected:1", [4, 3, 2, 1], "rejected", "face", 0.41)
    window.navigate("Correction Log"); pump(qapp, 0.2)
    page = window.pages["Correction Log"]
    shot(window, "10_corrections")
    assert not hasattr(page, "rules_card")
    assert [page.table.horizontalHeaderItem(i).text() for i in range(6)][0] == "Date/Time"
    assert all(
        page.table.item(row, column).textAlignment() == Qt.AlignCenter
        for row in range(page.table.rowCount())
        for column in range(page.table.columnCount())
    )
    decisions = {
        page.table.item(row, 2).text(): page.table.item(row, 2).foreground().color().name()
        for row in range(page.table.rowCount())
    }
    assert decisions["Confirmed"] == theme.OK.lower()
    assert decisions["Rejected"] == theme.DANGER.lower()




@pytest.fixture
def mock_camera(monkeypatch, window):
    import privarcy.pipeline.live_session as ls
    monkeypatch.setattr(ls, "open_capture", lambda source, opener=None: Cap(frames=_face_cap_frame()))
    monkeypatch.setattr(window.service, "discover_cameras", lambda max_index=5: [{"index": 0, "label": "Mock camera"}])


class ClosedCap(Cap):
    def isOpened(self):
        return False


def _face_cap_frame():
    f = gradient_frame(480, 320)
    f[50:150, 40:130] = (60, 120, 200)
    f[60:160, 300:390] = (200, 90, 60)
    return f


def test_live_page_lifecycle_face_selection_and_recording(qapp, window, mock_camera):
    window.navigate("Live Camera")
    page = window.pages["Live Camera"]
    assert pump(qapp, until=lambda: page.camera_combo.currentData() == 0, timeout=5)
    page.start_btn.click()
    assert pump(qapp, until=lambda: page.session is not None, timeout=5)
    assert pump(qapp, until=lambda: page.session.stats["frames"] > 8 and len(page._tiles) >= 1, timeout=15)
    assert page.status_pill.text() == "Live"
    first = next(iter(page._tiles))
    assert page.session.face_policy.decide(first)[0] is True                  # auto: blurred
    page._tile_clicked(first)                                                 # keep this one visible
    assert pump(qapp, until=lambda: not page.session.face_policy.decide(first)[0], timeout=3)
    shot(window, "08_live")
    page.stop_btn.click()
    assert page.session is None and window.service.live_session is None and page.start_btn.isEnabled()
    assert window.service.last_live_recording and Path(window.service.last_live_recording).exists()


def test_live_phone_controls_only_appear_for_phone_source(qapp, window):
    window.navigate("Live Camera")
    page = window.pages["Live Camera"]
    assert page.trusted_phones_card.isHidden()
    assert not hasattr(page, "full_btn")

    page.kind.set_current("phone")
    assert not page.trusted_phones_card.isHidden()
    page.kind.set_current("network")
    assert page.trusted_phones_card.isHidden()
    page.kind.set_current("local")


def test_history_select_all_checks_and_unchecks_available_jobs(qapp, window, monkeypatch):
    jobs = [
        SimpleNamespace(
            job_id=f"job-{index}", source_name=f"video-{index}.mp4", created_at=time.time(),
            width=640, height=480, frames_processed=10, total_frames=10, processing_time=0,
            avg_fps=0, detections=0, redactions=0, pending_review=0, error="",
            warnings=[], output_path="", status="completed",
        )
        for index in range(2)
    ]
    monkeypatch.setattr(window.service, "get_history", lambda _limit: jobs)
    window.navigate("History & Outputs")
    page = window.pages["History & Outputs"]
    assert len(page._job_checks) == 2
    assert all(isinstance(check, QCheckBox) for check in page._job_checks.values())
    page.select_all_btn.click()
    assert all(check.isChecked() for check in page._job_checks.values())
    assert page.delete_selected_btn.isEnabled()
    page.select_all_btn.click()
    assert not any(check.isChecked() for check in page._job_checks.values())
    assert not page.delete_selected_btn.isEnabled()


def test_review_queue_select_all_selects_visible_items(qapp, window, monkeypatch):
    items = [
        {
            "id": f"review-{index}", "job_id": "job-1", "job_name": "clip.mp4", "label": "id_card",
            "frame": index, "time": "00:00:01", "bbox": (1, 2, 30, 40), "confidence": 0.7,
            "image_path": "",
        }
        for index in range(2)
    ]
    monkeypatch.setattr(window.service, "pending_review_items", lambda: items)
    window.navigate("Review Queue")
    page = window.pages["Review Queue"]
    assert page.list.count() == 2
    assert all(isinstance(check, QCheckBox) for check in page._review_checks.values())
    page.select_all_btn.click()
    assert page._selected_ids == {"review-0", "review-1"}
    assert page.confirm_selected_btn.isEnabled()
    page.select_all_btn.click()
    assert not page._selected_ids
    assert not page.confirm_selected_btn.isEnabled()


def test_fullscreen_canvas_cover_fills_side_bars(qapp):
    canvas = FrameCanvas()
    canvas.resize(1600, 900)
    canvas.set_frame(gradient_frame(640, 480))

    fitted = canvas.image_rect()
    assert fitted.left() > 0 and fitted.right() < canvas.width()

    canvas.set_cover(True)
    covered = canvas.image_rect()
    assert covered.left() <= 0 and covered.right() >= canvas.width()
    assert covered.top() < 0 and covered.bottom() > canvas.height()


def test_live_camera_error_is_shown_and_never_leaks_the_password(qapp, window, monkeypatch):
    import privarcy.pipeline.live_session as ls
    monkeypatch.setattr(ls, "open_capture", lambda source, opener=None: ClosedCap())
    page = window.pages["Live Camera"]
    window.navigate("Live Camera")
    page.kind.set_current("network")
    page.net_url.setText("rtsp://10.0.0.9:554/stream1")
    page.net_user.setText("admin"); page.net_pass.setText("hunter2-secret")
    page.start_btn.click()
    assert pump(qapp, until=lambda: page.banner.isVisible(), timeout=8)
    shown = page.banner.text.text()
    assert "Could not open" in shown and "hunter2-secret" not in shown and page.start_btn.isEnabled()


def test_live_source_validation_messages(qapp, window):
    page = window.pages["Live Camera"]
    page.kind.set_current("network")
    for bad, words in (("", "Enter the stream address"), ("file:///etc/passwd", "not supported"), ("rtsp://u:p@h/x", "Username and Password")):
        page.net_url.setText(bad)
        page.start_btn.click()
        assert words.lower() in page.banner.text.text().lower()
    page.kind.set_current("phone")
    page.phone_host.setText("")
    page.start_btn.click()
    assert "IP address" in page.banner.text.text()


def test_test_connection_reports_result(qapp, window, monkeypatch):
    from privarcy.capture import ProbeResult
    page = window.pages["Live Camera"]
    page.kind.set_current("network")
    page.net_url.setText("http://10.0.0.5:8080/video")
    monkeypatch.setattr(window.service, "probe_camera", lambda source, timeout=8.0: ProbeResult(True, "Connected: 640x480", 640, 480))
    page.test_btn.click()
    assert pump(qapp, until=lambda: "Connected" in page.test_label.text(), timeout=5)



def test_settings_save_changes_backend_and_persist(qapp, window):
    page = window.pages["Settings"]
    window.navigate("Settings")
    page.method.setCurrentText("Pixelate")
    page.face_mode.setCurrentIndex(page.face_mode.findData("selected"))
    page.class_boxes["screen"].setChecked(False)
    page.save()
    cfg = window.service.config
    assert cfg.redaction_method == "Pixelate" and "screen" not in cfg.enabled_classes and window.default_face_mode == "selected"
    assert str(window.settings.value("redaction_method")) == "Pixelate"
    page.method.setCurrentText("Solid Mask"); page.class_boxes["screen"].setChecked(True)
    page.face_mode.setCurrentIndex(page.face_mode.findData("auto")); page.save()


def test_window_resizes_without_horizontal_scroll(qapp, window):
    for w, h in ((1100, 700), (1366, 768), (1920, 1040)):
        window.resize(w, h)
        for name in window.pages:
            window.navigate(name); pump(qapp, 0.03)
            bar = window.pages[name].scroll.horizontalScrollBar()
            if bar.maximum() != 0:
                col = window.pages[name].scroll.column
                wide = sorted(((c.minimumSizeHint().width(), type(c).__name__, c.objectName(), c.text()[:30] if hasattr(c, "text") and callable(c.text) else "")
                               for c in col.findChildren(QWidget)), reverse=True)[:6]
                raise AssertionError(f"{name} scrolls horizontally at {w}px by {bar.maximum()}: {wide}")
    window.resize(1360, 820)
    window.navigate("Dashboard")
    shot(window, "12_dashboard_final")

