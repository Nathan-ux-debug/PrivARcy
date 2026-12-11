"""Apply one or more reviewer CONFIRMs to already-written output video(s)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2

from .redact_ops import redact_region


def apply_review_redactions_batch(items: Iterable[dict], strength: Optional[float] = None) -> Dict[str, int]:
    """Apply confirmed review redactions grouped by output video in ONE pass per video.

    Returns a mapping ``{item_id: frames_modified}``. Each video is replaced atomically
    only if every target frame was reached.
    """
    items_list = list(items)
    if not items_list:
        return {}

    by_output: Dict[Path, List[dict]] = {}
    for item in items_list:
        output_path = Path(item["output_path"])
        if not output_path.is_file():
            raise FileNotFoundError(f"Processed video not found: {output_path}")
        by_output.setdefault(output_path, []).append(item)

    results: Dict[str, int] = {}
    for output_path, group in by_output.items():
        # frame_index (0-based) -> list of (item_key, box, method, item_strength)
        ops_by_frame: Dict[int, List[Tuple[str, list, str, Optional[float]]]] = {}
        expected_by_item: Dict[str, set] = {}
        for idx, item in enumerate(group):
            key = str(item.get("id", f"item-{idx}"))
            method = item.get("redaction_method", "Blur")
            item_strength = item.get("redaction_strength", strength)
            observations = item.get("track_observations") or [{"frame": item["frame"], "bbox": item["bbox"]}]
            expected_frames = set()
            for obs in observations:
                box = obs.get("redact_bbox") or obs["bbox"]
                frame_idx = int(obs["frame"]) - 1
                ops_by_frame.setdefault(frame_idx, []).append((key, box, method, item_strength))
                expected_frames.add(frame_idx)
            expected_by_item[key] = expected_frames

        capture = cv2.VideoCapture(str(output_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open processed video: {output_path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tmp = output_path.with_name(f"{output_path.stem}.review{output_path.suffix}")
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            capture.release()
            writer.release()
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Could not create reviewed video: {tmp}")

        applied_by_item: Dict[str, set] = {k: set() for k in expected_by_item}
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                for key, box, method, item_strength in ops_by_frame.get(index, ()):
                    x1, y1, x2, y2 = (int(v) for v in box)
                    frame = redact_region(frame, x1, y1, x2, y2, method, item_strength)
                    applied_by_item[key].add(index)
                writer.write(frame)
                index += 1
        finally:
            capture.release()
            writer.release()

        if any(applied_by_item[k] != expected_by_item[k] for k in expected_by_item):
            tmp.unlink(missing_ok=True)
            raise RuntimeError("One or more reviewed frames were not present in the processed video.")
        os.replace(tmp, output_path)
        for key, frames in applied_by_item.items():
            results[key] = len(frames)
    return results


def apply_review_redactions(item: dict, strength: Optional[float] = None) -> int:
    """Re-open ``item['output_path']`` and redact every observed box of the
    confirmed detection track. Returns the number of frames modified.
    The video is replaced atomically only if every target frame was reached."""
    key = str(item.get("id", "item-0"))
    return apply_review_redactions_batch([item], strength=strength)[key]
