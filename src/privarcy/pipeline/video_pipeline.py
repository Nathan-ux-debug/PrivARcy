# backend/pipeline/video_pipeline.py
"""Recorded-video processing.

Per-frame logic lives in :class:`FrameEngine` (shared with the live camera);
this class owns the video I/O: open -> loop -> write -> progress callbacks ->
cancel / resume, and returns the same result dictionary as before (plus new
``summary`` / ``class_map`` keys).
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

import cv2

from privarcy.paths import model_path
from .config import (
    AUTO_REDACT_CONFIDENCE, REVIEW_MIN_CONFIDENCE, PipelineConfig, box_iou, model_class_names, normalize_method,
    verify_class_map,
)
from .frame_engine import FrameEngine
from .redact_ops import redact_region

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = model_path()


class VideoPipeline:
    """Complete PrivARcy video-processing pipeline.

    Video -> frames -> FrameEngine (YOLO, decisions, face policy, OCR text,
    smoothing/tracking, redaction) -> reconstructed video.
    """

    # Kept for backwards compatibility with older callers.
    CLASS_NAMES = {0: "id_card", 1: "document", 2: "screen", 3: "face", 4: "credit_card", 5: "license_plate"}
    DEFAULT_ENABLED_CLASSES = {"id_card", "screen", "face", "credit_card", "license_plate"}
    AUTO_REDACT_CONFIDENCE = AUTO_REDACT_CONFIDENCE
    REVIEW_MIN_CONFIDENCE = REVIEW_MIN_CONFIDENCE

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        confidence_threshold=0.80,
        face_policy=None,
        review_iou_threshold=0.50,
        review_track_max_gap=5,
        temporal_smoothing=3,
        model=None,
        config: PipelineConfig | None = None,
        ocr_provider=None,
        load_model=True,
    ):
        self.model_path = str(model_path)
        self.face_policy = face_policy
        self.ocr_provider = ocr_provider

        self.config = config or PipelineConfig()
        if config is None:
            self.config.iou_threshold = float(review_iou_threshold)
            self.config.track_max_gap = int(review_track_max_gap)
            self.config.temporal_smoothing = max(1, int(temporal_smoothing))
        self.confidence_threshold = float(confidence_threshold)
        self.review_iou_threshold = self.config.iou_threshold
        self.review_track_max_gap = self.config.track_max_gap
        self.temporal_smoothing = self.config.temporal_smoothing

        self._cancel_requested = False
        self.engine = None

        if model is None and load_model:
            from ultralytics import YOLO

            logger.info("Loading YOLO model: %s", self.model_path)
            model = YOLO(self.model_path)
        self.set_model(model)

    def set_model(self, model) -> None:
        self.model = model
        self.class_map = verify_class_map(model_class_names(model))
        if model is None:
            return
        for warning in self.class_map["warnings"]:
            logger.warning("Class map: %s", warning)
        logger.info("Model classes: %s", self.class_map["names"])

    # ------------------------------------------------------------------
    def cancel(self):
        self._cancel_requested = True

    def reset_cancel(self):
        self._cancel_requested = False

    # ------------------------------------------------------------------
    def process_video(
        self,
        input_path,
        output_path,
        redaction_method=None,
        enabled_classes=None,
        low_threshold=0.50,
        start_frame=0,
        prefix_output=None,
        progress_callback=None,
        frame_callback=None,
        fps_callback=None,
        eta_callback=None,
        detection_callback=None,
        flagged_callback=None,
        redaction_callback=None,
        cancel_requested=None,
        review_dir=None,
        config: PipelineConfig | None = None,
        plan=None,
        face_policy=None,
        processed_frame_callback=None,
    ):
        """Process a video from beginning to end; returns a statistics dict."""
        self.reset_cancel()
        input_path, output_path = Path(input_path), Path(output_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input video not found:\n{input_path}")

        cfg = (config or self.config).copy()
        cfg.redaction_method = normalize_method(redaction_method or cfg.redaction_method)
        if enabled_classes is not None:
            cfg.enabled_classes = set(enabled_classes)
        cfg.enabled_classes.discard("document")   # OCR region only, never redacted whole

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video:\n{input_path}")

        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0:
            fps = 30.0
        if width <= 0 or height <= 0:
            capture.release()
            raise RuntimeError("Could not determine video dimensions.")
        logger.info("Processing %s: %dx%d @ %.2f FPS, %d frames", input_path.name, width, height, fps, total_frames)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"Could not create output video:\n{output_path}")

        if prefix_output:
            prefix_capture = cv2.VideoCapture(str(prefix_output))
            try:
                while True:
                    ok, prefix_frame = prefix_capture.read()
                    if not ok:
                        break
                    writer.write(prefix_frame)
            finally:
                prefix_capture.release()

        if start_frame > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        review_dir = Path(review_dir) if review_dir else output_path.parent / "review_frames"
        engine = FrameEngine(
            self.model, cfg, source_name=input_path.name, face_policy=face_policy or self.face_policy, plan=plan,
            ocr_provider=self.ocr_provider, review_dir=review_dir,
            max_new_ocr_lines_per_frame=cfg.ocr_max_new_lines_per_frame,
        )
        self.engine = engine

        start_time = time.time()
        frame_number = start_frame
        cancelled = False
        try:
            while True:
                if cancel_requested and cancel_requested():
                    self.cancel()
                if self._cancel_requested:
                    cancelled = True
                    break

                ok, frame = capture.read()
                if not ok:
                    break
                frame_number += 1

                output = engine.process(frame, frame_number, fps)
                writer.write(output.frame)
                if processed_frame_callback:
                    processed_frame_callback(output.frame, frame_number, total_frames)

                elapsed = time.time() - start_time
                done = frame_number - start_frame
                current_fps = done / elapsed if elapsed > 0 else 0
                percent = (frame_number / total_frames) * 100 if total_frames > 0 else 0
                eta = max(0, total_frames - frame_number) / current_fps if current_fps > 0 else 0

                if progress_callback:
                    progress_callback(percent)
                if frame_callback:
                    frame_callback(frame_number, total_frames)
                if fps_callback:
                    fps_callback(current_fps)
                if eta_callback:
                    eta_callback(eta)
                if detection_callback:
                    detection_callback(engine.total_detections)
                if flagged_callback:
                    flagged_callback(engine.total_flagged)
                if redaction_callback:
                    redaction_callback(engine.total_redactions)
        except Exception:
            self._log_ocr_summary(input_path.name, engine.summary()["ocr"], "failed")
            logger.exception("Video processing failed for %s", input_path.name)
            raise
        finally:
            capture.release()
            writer.release()

        audio_preserved = False
        if not cancelled and output_path.is_file():
            audio_preserved = self._mux_original_audio(input_path, output_path)

        processing_time = time.time() - start_time
        summary = engine.summary()
        summary["audio_preserved"] = audio_preserved
        result = {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "frames_processed": frame_number,
            "total_frames": total_frames,
            "video_duration": total_frames / fps if fps > 0 else 0.0,
            "detections": engine.total_detections,
            "redactions": engine.total_redactions,
            "flagged": engine.total_flagged,
            "detection_records": engine.records,
            "processing_time": processing_time,
            "cancelled": cancelled,
            "summary": summary,
            "class_map": self.class_map,
            "width": width,
            "height": height,
            "fps": fps,
        }
        logger.info(
            "Finished %s: %d frames, %d detections, %d redactions, %.1fs, cancelled=%s",
            input_path.name, frame_number, engine.total_detections, engine.total_redactions, processing_time, cancelled,
        )
        self._log_ocr_summary(input_path.name, summary["ocr"], "cancelled" if cancelled else "completed")
        return result

    @staticmethod
    def _mux_original_audio(source_path: Path, video_path: Path) -> bool:
        """Best-effort audio stream copy via ffmpeg when available; silently keeps video-only otherwise."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return False
        tmp = video_path.with_name(f"{video_path.stem}.mux{video_path.suffix}")
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(video_path),
            "-i", str(source_path),
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:v", "copy",
            "-c:a", "aac",
            "-shortest",
            str(tmp),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
            if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
                os.replace(tmp, video_path)
                return True
        except Exception as exc:
            logger.debug("Optional ffmpeg audio mux skipped: %s", exc)
        tmp.unlink(missing_ok=True)
        return False

    @staticmethod
    def _log_ocr_summary(video_name: str, ocr: dict, outcome: str) -> None:
        detector = ocr.get("text_detector", {})
        logger.info(
            "OCR %s for %s: detector=%s/%s frames_sent_to_ocr=%d lines_found=%d "
            "lines_attempted=%d lines_read=%d pii_matches=%d text_redactions=%d errors=%d",
            outcome,
            video_name,
            detector.get("backend", "unknown"),
            detector.get("state", "unknown"),
            ocr.get("frames_sent_to_ocr", 0),
            ocr.get("lines_found", 0),
            ocr.get("lines_attempted", 0),
            ocr.get("lines_read", 0),
            ocr.get("pii_matches", 0),
            ocr.get("text_redactions", 0),
            ocr.get("errors", 0),
        )

    # ------------------------------------------------------------------
    # Backwards-compatible helpers
    # ------------------------------------------------------------------
    def _redact_region(self, frame, x1, y1, x2, y2, method):
        return redact_region(frame, x1, y1, x2, y2, method)

    @staticmethod
    def _box_iou(first_box, second_box):
        return box_iou(first_box, second_box)
