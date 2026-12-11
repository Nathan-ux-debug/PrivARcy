"""Live camera session.

Two threads so the interface and the camera never wait on inference:

  capture thread   reads the camera as fast as it delivers and keeps ONLY the newest frame
  process thread   takes the newest frame, runs the SAME FrameEngine as recorded video, publishes the REDACTED frame

If processing is slower than the camera, the in-between frames are dropped (and counted) instead of queueing up and
making the picture lag further and further behind. The un-redacted frame never leaves these two threads: preview and
recording only ever receive redacted frames.

Safeguards
  * camera cannot open / is unplugged        -> state "error" with a plain message (stream cameras reconnect first)
  * a frame fails to process (model error)   -> that frame is replaced by a BLACK frame (fail closed); after
                                                 ``MAX_CONSECUTIVE_PROCESS_ERRORS`` in a row the session stops
  * dropped frames                           -> counted and reported in ``status()``
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np

from privarcy.capture.security import mask_url
from privarcy.capture.sources import CameraSource, open_capture
from .config import PipelineConfig
from .frame_engine import FrameEngine

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_READ_FAILURES = 45
MAX_CONSECUTIVE_PROCESS_ERRORS = 30


class LiveSession:
    def __init__(
        self,
        model,
        config: PipelineConfig,
        camera_index,
        width: int,
        height: int,
        fps: float,
        output_path: Optional[str | Path] = None,
        ocr_provider=None,
        capture_factory: Optional[Callable] = None,
        face_policy=None,
        plan=None,
        reconnect_attempts: int = 3,
    ) -> None:
        self.config = config.copy()
        self.source: CameraSource = camera_index if isinstance(camera_index, CameraSource) else CameraSource.local(int(camera_index))
        self._opener_arg = camera_index
        self._factory = capture_factory
        self.requested = (width, height, fps)
        self.actual = None
        self.state = "starting"            # starting | live | reconnecting | stopped | error
        self.error: Optional[str] = None
        self.fixed_zoom_applied: Optional[bool] = None
        self.camera_controls: dict = {}
        self.output_path = Path(output_path) if output_path else None
        self.stats = {"frames": 0, "redacted": 0, "flagged": 0, "held": 0, "low_confidence": 0,
                      "dropped": 0, "masked": 0, "reconnects": 0}
        self.audit_log: deque = deque(maxlen=100)
        self.face_policy = face_policy
        self.reconnect_attempts = reconnect_attempts
        self._model_name = self._extract_model_name(model)
        self._consecutive_errors = 0

        self._latest: Optional[np.ndarray] = None
        self._latest_seq = 0
        self._faces: List[dict] = []
        self._latest_lock = threading.Lock()
        self._ocr_provider = ocr_provider
        self._slot = None
        self._seq = 0
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._cap_times: deque = deque(maxlen=60)
        self._proc_times: deque = deque(maxlen=60)
        self._yolo_times: deque = deque(maxlen=60)
        self._mask_times: deque = deque(maxlen=60)
        self._frame_stamps: deque = deque(maxlen=60)
        self._fps_window: deque = deque(maxlen=60)
        self._latencies: deque = deque(maxlen=60)
        self._writer = None
        self._writer_fps = 0.0
        self._writer_lock = threading.Lock()
        self._record_started_at: Optional[float] = None
        self._recorded_frame_index = -1
        self._last_recorded_frame: Optional[np.ndarray] = None
        self._threads: List[threading.Thread] = []

        self.engine = FrameEngine(model, self.config, source_name=f"live-{self.source.display}", face_policy=face_policy,
                                  plan=plan, ocr_provider=ocr_provider, live=True)

        self._capture = self._open()
        if self._capture is None or not self._capture.isOpened():
            self._fail(self._open_error())
            return
        self._configure(self._capture, width, height, fps)
        self.actual = (
            int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or width,
            int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height,
            float(self._capture.get(cv2.CAP_PROP_FPS) or fps),
        )
        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._writer_fps = min(self.actual[2], 30.0) or 15.0
            self._writer = cv2.VideoWriter(str(self.output_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                           self._writer_fps, (self.actual[0], self.actual[1]))
            if not self._writer.isOpened():
                self._capture.release()
                self._fail("Could not create the recording file.")
                return
        self.state = "live"
        for target, name in ((self._capture_loop, "privarcy-capture"), (self._process_loop, "privarcy-process")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    # ------------------------------------------------------------------ capture plumbing
    @staticmethod
    def _extract_model_name(model) -> str:
        for attr in ("ckpt_path", "model_name", "pt_path"):
            val = getattr(model, attr, None)
            if val:
                return Path(str(val)).name
        inner = getattr(model, "model", None)
        if inner is not None:
            for attr in ("pt_path", "yaml_file"):
                val = getattr(inner, attr, None)
                if val:
                    return Path(str(val)).name
        return type(model).__name__

    def _open(self):
        try:
            if self._factory is not None:
                return self._factory(self._opener_arg)
            return open_capture(self.source)
        except Exception as exc:
            logger.error("Opening camera failed: %s", mask_url(str(exc)))
            return None

    def _open_error(self) -> str:
        if self.source.is_stream:
            return (f"Could not open the camera stream {mask_url(self.source.url)}. Check the address, the username and "
                    f"password, and that the camera is reachable from this computer.")
        return ("Could not open the camera. It may be in use by another application, unplugged, or blocked "
                "by Windows camera privacy settings.")

    def _configure(self, cap, width, height, fps) -> None:
        if self.source.is_stream and self._factory is None:
            return                                           # network streams choose their own size and rate
        if self.source.kind == "local":
            # Request MJPG before setting 1280x720 so USB webcams deliver 30 FPS instead of USB-throttled YUY2.
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if self.source.kind == "local":
            zoom_before = -1.0
            try:
                zoom_before = float(cap.get(cv2.CAP_PROP_ZOOM))
            except Exception:
                zoom_before = -1.0

            # UVC 1.5 cameras (e.g., EMEET SmartCam C60E 4K) report 100 as 1.0x unzoomed wide FOV,
            # while 0-based cameras/test doubles use 0. Try the native unzoomed baseline first.
            if zoom_before >= 100.0:
                applied = bool(cap.set(cv2.CAP_PROP_ZOOM, 100)) or bool(cap.set(cv2.CAP_PROP_ZOOM, 0))
            else:
                applied = bool(cap.set(cv2.CAP_PROP_ZOOM, 0)) or bool(cap.set(cv2.CAP_PROP_ZOOM, 100))
            self.fixed_zoom_applied = applied

            zoom_after = zoom_before
            try:
                zoom_after = float(cap.get(cv2.CAP_PROP_ZOOM))
            except Exception:
                pass

            # Center optical/digital pan & tilt when the driver exposes them.
            pan_tilt_supported = False
            for prop in (getattr(cv2, "CAP_PROP_PAN", None), getattr(cv2, "CAP_PROP_TILT", None)):
                if prop is None:
                    continue
                try:
                    val = float(cap.get(prop))
                    if val != -1.0:
                        if cap.set(prop, 0):
                            pan_tilt_supported = True
                except Exception:
                    pass

            self.camera_controls = {
                "zoom_supported": bool(applied or zoom_after >= 0.0),
                "zoom_value": zoom_after if zoom_after >= 0.0 else None,
                "fixed_zoom_applied": applied,
                "pan_tilt_supported": pan_tilt_supported,
                "auto_framing_control": (
                    "uvc_zoom_locked_os_framing_external"
                    if applied
                    else "driver_not_exposed"
                ),
            }
            if not self.fixed_zoom_applied:
                logger.warning(
                    "Camera %s did not accept a fixed-zoom request; disable auto-framing in the camera or Windows settings.",
                    self.source.display,
                )

    def _fail(self, message: str) -> None:
        self.state, self.error = "error", message
        logger.error("Live session error: %s", mask_url(message))
        with self._cond:
            self._cond.notify_all()

    @property
    def is_live(self) -> bool:
        return self.state == "live"

    def _running(self) -> bool:
        return not self._stop.is_set() and self.state in ("live", "reconnecting")

    def _reconnect(self) -> bool:
        """Stream cameras drop on Wi-Fi: try again a few times before giving up."""
        self.state = "reconnecting"
        for attempt in range(1, self.reconnect_attempts + 1):
            if self._stop.is_set():
                return False
            try:
                self._capture.release()
            except Exception:
                pass
            time.sleep(min(2.0 * attempt, 6.0) if self._factory is None else 0.05)
            cap = self._open()
            if cap is not None and cap.isOpened():
                self._capture = cap
                self.stats["reconnects"] += 1
                self.state = "live"
                return True
        return False

    def _capture_loop(self) -> None:
        try:
            self._capture_frames()
        except Exception as exc:                          # a crashed camera thread must never leave a silent, frozen session
            logger.exception("Capture thread crashed")
            self._fail(f"The camera reader stopped unexpectedly: {mask_url(str(exc))}")

    def _capture_frames(self) -> None:
        failures = 0
        while self._running():
            t_cap0 = time.perf_counter()
            ok, frame = self._capture.read()
            cap_dt = time.perf_counter() - t_cap0
            if not ok or frame is None:
                failures += 1
                if failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    if self.source.is_stream and self._reconnect():
                        failures = 0
                        continue
                    self._fail("The camera stopped delivering frames (disconnected or taken by another app).")
                    break
                time.sleep(0.02)
                continue
            failures = 0
            self._cap_times.append(cap_dt)
            with self._cond:
                self._seq += 1
                self._slot = (frame, time.perf_counter(), self._seq)
                self._cond.notify()

    # ------------------------------------------------------------------ processing
    def _process_loop(self) -> None:
        last_seq, frame_number, errors = 0, 0, 0
        interval = max(1, int(self.config.detection_interval))
        try:
            while self._running():
                with self._cond:
                    while (self._slot is None or self._slot[2] == last_seq) and self._running():
                        self._cond.wait(0.1)
                    if not self._running():
                        break
                    frame, captured_at, seq = self._slot
                if last_seq:
                    self.stats["dropped"] += max(0, seq - last_seq - 1)
                last_seq = seq
                frame_number += 1
                started = time.perf_counter()
                try:
                    out_frame, out = self._process(frame, frame_number, interval)
                    errors = 0
                    self._consecutive_errors = 0
                except Exception as exc:
                    # Fail CLOSED: a frame we could not redact is replaced by black, never shown raw.
                    errors += 1
                    self._consecutive_errors = errors
                    self.stats["masked"] += 1
                    logger.exception("Live frame processing failed (%d in a row)", errors)
                    out_frame, out = np.zeros_like(frame), None
                    if errors >= MAX_CONSECUTIVE_PROCESS_ERRORS:
                        self._fail(f"Processing failed repeatedly, so the preview stopped to avoid showing unredacted "
                                   f"video: {mask_url(str(exc))}")
                        break
                done = time.perf_counter()
                self._proc_times.append(done - started)
                if out is not None:
                    if getattr(out, "yolo_ms", None) is not None:
                        self._yolo_times.append(out.yolo_ms)
                    if getattr(out, "mask_ms", None) is not None:
                        self._mask_times.append(out.mask_ms)
                self._latencies.append(done - captured_at)
                if self._frame_stamps:
                    inst_dt = done - self._frame_stamps[-1]
                    if inst_dt > 0:
                        self._fps_window.append(1.0 / inst_dt)
                self._frame_stamps.append(done)
                self.stats["frames"] += 1
                if out is not None:
                    self._record_stats(out)
                with self._latest_lock:
                    self._latest = out_frame
                    self._latest_seq += 1
                    if out is not None:
                        self._faces = [{"face_id": f.face_id, "label": f.label, "bbox": tuple(f.bbox), "blurred": f.blurred}
                                       for f in out.faces]
                if self._writer is not None:
                    self._record_frame(out_frame, captured_at)
        finally:
            if self.state in ("live", "reconnecting"):
                self.state = "stopped"

    def _process(self, frame, frame_number, interval):
        out = self.engine.process(frame, frame_number, self.actual[2] if self.actual else 30.0,
                                  run_detection=(frame_number % interval == 1 or interval == 1))
        return out.frame, out

    def _record_stats(self, out) -> None:
        self.stats["redacted"] += out.redactions
        self.stats["flagged"] += out.flagged_new
        self.stats["held"] += out.held
        self.stats["low_confidence"] += sum(out.low_confidence.values())
        for record in out.records:
            if record["status"] in ("auto_redacted", "pending"):
                self.audit_log.append({"description": f"{record['label']} {record['status'].replace('_', ' ')} "
                                                      f"({record['confidence']:.0%})", "kind": record["label"].upper()})

    def _record_frame(self, frame: np.ndarray, captured_at: float) -> None:
        with self._writer_lock:
            if self._writer is None:
                return
            if self._record_started_at is None:
                self._record_started_at = captured_at
                self._recorded_frame_index = 0
                self._last_recorded_frame = frame.copy()
                self._writer.write(frame)
                return

            frame_index = max(
                self._recorded_frame_index + 1,
                round((captured_at - self._record_started_at) * self._writer_fps),
            )
            last_frame = self._last_recorded_frame
            assert last_frame is not None
            for _ in range(self._recorded_frame_index + 1, frame_index):
                self._writer.write(last_frame)
            self._writer.write(frame)
            self._recorded_frame_index = frame_index
            self._last_recorded_frame = frame.copy()

    def _finish_recording(self, stopped_at: float) -> None:
        with self._writer_lock:
            if self._writer is None:
                return
            if self._record_started_at is not None and self._last_recorded_frame is not None:
                final_index = max(
                    self._recorded_frame_index,
                    round((stopped_at - self._record_started_at) * self._writer_fps),
                )
                for _ in range(self._recorded_frame_index + 1, final_index + 1):
                    self._writer.write(self._last_recorded_frame)
            self._writer.release()
            self._writer = None

    # ------------------------------------------------------------------ public API
    def latest_frame(self) -> Optional[np.ndarray]:
        """The most recent REDACTED frame (a copy), or None."""
        with self._latest_lock:
            return None if self._latest is None else self._latest.copy()

    def latest_frame_if_newer(self, last_seq: int) -> tuple[int, Optional[np.ndarray]]:
        """Return ``(seq, frame_copy)`` only when a newer frame arrived since ``last_seq``."""
        with self._latest_lock:
            if self._latest is None or self._latest_seq <= last_seq:
                return last_seq, None
            return self._latest_seq, self._latest.copy()

    def set_live_ocr_enabled(self, enabled: bool) -> None:
        self.config.live_ocr_enabled = bool(enabled)
        self.engine.config.live_ocr_enabled = bool(enabled)
        if enabled and self.engine.text_stage is None and self._ocr_provider is not None and self.config.ocr_enabled:
            from .text_stage import TextRedactionStage
            self.engine.text_stage = TextRedactionStage(self._ocr_provider, self.engine.config)
        elif not enabled:
            self.engine.text_stage = None

    def faces(self) -> List[dict]:
        """Faces in the latest frame: id, temporary label (e.g. T-01), box, and whether it is blurred."""
        with self._latest_lock:
            return [dict(f) for f in self._faces]

    def face_thumbnails(self) -> dict:
        if self.face_policy is None:
            return {}
        return {i.face_id: i.thumbnail for i in self.face_policy.book.identities() if i.thumbnail is not None}

    def set_redaction_method(self, method: str) -> None:
        from .config import normalize_method
        norm = normalize_method(method)
        self.config.redaction_method = norm
        self.engine.config.redaction_method = norm

    def set_face_mode(self, mode) -> None:
        if self.face_policy is not None:
            self.face_policy.set_mode(mode)

    def toggle_face(self, face_id: str) -> Optional[bool]:
        return self.face_policy.toggle(face_id) if self.face_policy is not None else None

    def status(self) -> dict:
        n = len(self._frame_stamps)
        fps = 0.0
        if n >= 2:
            span = self._frame_stamps[-1] - self._frame_stamps[0]
            fps = (n - 1) / span if span > 0 else 0.0
        min_fps = min(self._fps_window) if len(self._fps_window) >= 3 else (fps if n >= 2 else None)
        device = str(getattr(self.engine, "device", "cpu"))
        cuda_active = device.startswith("cuda")
        fp16_active = bool(getattr(self.engine, "fp16_active", False))
        detection_active = bool(self.state == "live" and self.stats["frames"] > 0 and self._consecutive_errors == 0)
        ocr_stage = getattr(self.engine, "text_stage", None)
        ocr_active = bool(self.state == "live" and ocr_stage is not None and ocr_stage.available)
        tracks = getattr(self.engine, "tracks", []) or []
        held_tracks = sum(1 for t in tracks if t.get("auto") and t.get("run", 0) < getattr(self.engine, "_run", 0))
        privacy_mode = self.face_policy.mode.value if self.face_policy is not None else "all"
        return {
            "state": self.state, "error": self.error, "fps": fps, "min_fps": min_fps,
            "capture_ms": (sum(self._cap_times) / len(self._cap_times) * 1000.0) if self._cap_times else None,
            "latency_ms": (sum(self._latencies) / len(self._latencies) * 1000.0) if self._latencies else None,
            "inference_ms": (sum(self._proc_times) / len(self._proc_times) * 1000.0) if self._proc_times else None,
            "yolo_ms": (sum(self._yolo_times) / len(self._yolo_times)) if self._yolo_times else None,
            "masking_ms": (sum(self._mask_times) / len(self._mask_times)) if self._mask_times else None,
            "frames": self.stats["frames"], "resolution": self.actual, "dropped_frames": self.stats["dropped"],
            "masked_frames": self.stats["masked"], "reconnects": self.stats["reconnects"],
            "source": self.source.display, "recording": str(self.output_path) if self.output_path else None,
            "recording_active": bool(self._writer is not None),
            "target_fps_met": bool(fps >= 15.0) if n >= 10 else None,
            "device": device, "cuda_active": cuda_active, "fp16_active": fp16_active,
            "model_name": self._model_name, "detection_active": detection_active,
            "ocr_enabled": bool(self.config.live_ocr_enabled), "ocr_active": ocr_active,
            "privacy_mode": privacy_mode, "masking_mode": self.config.redaction_method,
            "active_tracks": len(tracks), "held_tracks": held_tracks,
            "camera_controls": dict(self.camera_controls),
        }

    def stop(self) -> None:
        stopped_at = time.perf_counter()
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        for thread in self._threads:
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=3.0)
        try:
            if getattr(self, "_capture", None) is not None:
                self._capture.release()
        finally:
            self._finish_recording(stopped_at)
            if self.state != "error":
                self.state = "stopped"
