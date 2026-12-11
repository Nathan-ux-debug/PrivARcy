"""Background workers: nothing slow ever runs on the UI thread."""

from __future__ import annotations

import threading
import time
import traceback

from PyQt5.QtCore import QThread, QTimer, pyqtSignal

# Keep every started QThread alive until after Qt delivers its ``finished``
# signal on the main event loop, then schedule ``deleteLater()``. Without this,
# dropping the last Python reference inside a ``finished`` slot destroys the
# underlying C++ QThread while the OS thread is still unwinding on Windows.
_ACTIVE_WORKERS: set = set()


class _ManagedThread(QThread):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._lifecycle_hooked = False

    def start(self, *args, **kwargs) -> None:
        _ACTIVE_WORKERS.add(self)
        if not self._lifecycle_hooked:
            self._lifecycle_hooked = True
            self.finished.connect(self._schedule_release)
        super().start(*args, **kwargs)

    def _schedule_release(self) -> None:
        QTimer.singleShot(50, self._finalize_release)

    def _finalize_release(self) -> None:
        if self.isRunning():
            QTimer.singleShot(50, self._finalize_release)
            return
        _ACTIVE_WORKERS.discard(self)
        self.deleteLater()


class BackendLoader(_ManagedThread):
    """Builds BackendService (loads YOLO etc.) off the UI thread."""
    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def run(self) -> None:
        try:
            from privarcy.services.backend import BackendService
            self.loaded.emit(BackendService())
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc(limit=4)}")


class FuncWorker(_ManagedThread):
    """Run any callable in a thread; emits result or error text."""
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, fn, *args, parent=None, **kwargs) -> None:
        super().__init__(parent)
        self._fn, self._args, self._kwargs = fn, args, kwargs

    def run(self) -> None:
        try:
            self.done.emit(self._fn(*self._args, **self._kwargs))
        except Exception as exc:
            self.error.emit(f"{exc}")


class ProcessingWorker(_ManagedThread):
    """Runs one video job. Progress is throttled so the UI thread is never flooded."""
    progress = pyqtSignal(dict)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    preview_ready = pyqtSignal(int, object)
    preview_failed = pyqtSignal(int, str)

    def __init__(self, service, video_path: str, parent=None, plan=None, face_policy=None, preview_engine=None) -> None:
        super().__init__(parent)
        self.service, self.video_path = service, video_path
        self.plan, self.face_policy = plan, face_policy
        self.preview_engine = preview_engine
        self._state = {"current": 0, "total": 0, "detections": 0, "redactions": 0, "flagged": 0}
        self._last_emit = 0.0
        self._started = 0.0
        self._cancel_requested = threading.Event()
        self._preview_lock = threading.Lock()
        self._latest_frame = None
        self._latest_frame_number = -1
        self._preview_request = None

    def latest_processed_frame(self):
        with self._preview_lock:
            return self._latest_frame_number, self._latest_frame

    def request_preview(self, frame, frame_number: int) -> None:
        with self._preview_lock:
            self._preview_request = (frame, frame_number)

    def _set_processed_frame(self, frame, frame_number: int, _total: int) -> None:
        with self._preview_lock:
            self._latest_frame = frame
            self._latest_frame_number = frame_number

    def _process_preview_request(self) -> None:
        if self.preview_engine is None:
            return
        with self._preview_lock:
            request, self._preview_request = self._preview_request, None
        if request is None:
            return
        frame, frame_number = request
        try:
            if self.face_policy is not None and self.preview_engine.face_policy is not None:
                self.preview_engine.face_policy.book = self.face_policy.book.copy()
            self.preview_ready.emit(frame_number, self.preview_engine.analyze(frame, frame_number))
        except Exception as exc:
            self.preview_failed.emit(frame_number, str(exc))

    def _emit(self, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and now - self._last_emit < 0.12:
            return
        self._last_emit = now
        elapsed = max(now - self._started, 1e-6)
        s = self._state
        fps = s["current"] / elapsed
        eta = max(0, s["total"] - s["current"]) / fps if fps > 0 else 0
        self.progress.emit({**s, "fps": fps, "eta": eta, "elapsed": elapsed})

    def run(self) -> None:
        self._started = time.perf_counter()
        st = self._state

        def on_frame(cur, total):
            st["current"], st["total"] = cur, total
            self._process_preview_request()
            self._emit()

        def on_det(n): st["detections"] = n
        def on_flag(n): st["flagged"] = n
        def on_red(n): st["redactions"] = n

        try:
            result = self.service.run_job(self.video_path, on_frame=on_frame, on_detections=on_det,
                                          on_flagged=on_flag, on_redactions=on_red,
                                          plan=self.plan, face_policy=self.face_policy,
                                          cancel_requested=self._cancel_requested.is_set,
                                          on_processed_frame=self._set_processed_frame)
            self._process_preview_request()
            self._emit(force=True)
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))

    def cancel(self) -> None:
        self._cancel_requested.set()
        self.service.cancel_job()


class ScanWorker(_ManagedThread):
    """Lists the distinct people in a video (one quick pass) without blocking the UI."""
    progress = pyqtSignal(int, int)
    done = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, service, video_path: str, parent=None) -> None:
        super().__init__(parent)
        self.service, self.video_path = service, video_path

    def run(self) -> None:
        try:
            self.done.emit(self.service.scan_faces(self.video_path, on_progress=lambda d, t: self.progress.emit(d, t)))
        except Exception as exc:
            self.error.emit(str(exc))

    def cancel(self) -> None:
        self.service.cancel_scan()
