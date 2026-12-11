"""Sensitive-text stage: localise -> OCR -> PII rules -> decision.

For each text line detected across the frame this stage

  1. crops the region (with a small margin) and locates text LINES inside it,
  2. converts every line box back into ORIGINAL frame coordinates
     (crop offset added - see ocr.localizer),
  3. reads each *new* line with TrOCR (lines already read are re-used from a
     small IoU-matched cache, so OCR cost is paid once per line, not per frame),
  4. classifies the text with the project's PII rules through the shared
     DecisionEngine (HIGH -> auto redact, MEDIUM -> human review),
  5. returns boxes to redact. Non-sensitive text is left alone; the stage never
     redacts "all text".

Privacy of logs: recognised text lives only in local variables. Findings carry
the PII *pattern names* and the text length - never the text itself.
"""

from __future__ import annotations

import inspect
import logging
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from privarcy.decision import DecisionEngine, DecisionInput, DecisionThresholds, DecisionTier
from privarcy.ocr.localizer import TextLocalizer

from .config import PipelineConfig, box_iou

logger = logging.getLogger(__name__)

PADDLE_FAST_PATH_CONFIDENCE = 0.98
_CACHE_VISUAL_DIFF_THRESHOLD = 6.0


def _crop_signature(frame: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """Tiny grayscale thumbnail used to detect when text pixels inside a cached box change."""
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return cv2.resize(gray, (32, 8), interpolation=cv2.INTER_AREA)


def _signature_matches(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> bool:
    if a is None or b is None or a.shape != b.shape:
        return False
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))) <= _CACHE_VISUAL_DIFF_THRESHOLD


def _box_overlaps_any(box: Tuple[int, int, int, int], regions: Optional[List[Tuple[int, int, int, int]]]) -> bool:
    if not regions:
        return False
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    for rx1, ry1, rx2, ry2 in regions:
        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
            return True
    return False


@dataclass
class TextFinding:
    bbox: Tuple[int, int, int, int]
    tier: DecisionTier
    patterns: List[str]
    ocr_confidence: float
    source_class: str
    new: bool = True               # first time this line was seen (cache miss)
    text_length: int = 0


@dataclass
class TextStats:
    frames_sent_to_ocr: int = 0
    lines_found: int = 0
    lines_attempted: int = 0
    lines_read: int = 0
    lines_cached: int = 0
    lines_deferred: int = 0        # found but not read this frame (OCR budget)
    pii_matches: int = 0
    uncertain: int = 0             # PII-like text read with LOW OCR confidence (not redacted on its own)
    too_small: int = 0
    ocr_errors: int = 0


class TextRedactionStage:
    def __init__(self, provider, config: PipelineConfig, localizer: Optional[TextLocalizer] = None) -> None:
        self.provider = provider
        self.config = config
        shared_localizer = getattr(provider, "localizer", None) if provider is not None else None
        self.localizer = localizer or shared_localizer or TextLocalizer(min_height=config.ocr_min_line_height)
        self.localizer.min_height = config.ocr_min_line_height
        self.engine = DecisionEngine(
            thresholds=DecisionThresholds(t_high=config.auto_redact_confidence, t_low=config.review_min_confidence)
        )
        self._cache: list = []   # {"bbox", "run", "tier", "patterns", "conf", "len", "source"}
        self.stats = TextStats()

    @property
    def available(self) -> bool:
        return bool(self.config.ocr_enabled and self.provider is not None and self.provider.get() is not None)

    def expire(self, run_index: int, max_gap: int) -> None:
        self._cache = [e for e in self._cache if run_index - e["run"] <= max_gap]

    def cached_findings(self, run_index: int) -> List[TextFinding]:
        """Return currently cached sensitive findings without re-running OCR (zero-latency live hold)."""
        out: List[TextFinding] = []
        for entry in self._cache:
            if entry["tier"] != DecisionTier.PASS_THROUGH:
                entry["run"] = run_index
                out.append(self._finding(entry, new=False))
        return out

    def process(
        self,
        frame: np.ndarray,
        region: Tuple[int, int, int, int],
        source_class: str,
        run_index: int,
        frame_id: str,
        stats: Optional[TextStats] = None,
        max_new_lines: Optional[int] = None,
        priority_regions: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[TextFinding]:
        stats = stats or self.stats
        engine = self.provider.get() if self.provider is not None else None
        if engine is None:
            return []

        stats.frames_sent_to_ocr += 1
        height, width = frame.shape[:2]
        rx1, ry1, rx2, ry2 = region
        mx = int((rx2 - rx1) * 0.02)
        my = int((ry2 - ry1) * 0.02)
        cx1, cy1 = max(0, rx1 - mx), max(0, ry1 - my)
        cx2, cy2 = min(width, rx2 + mx), min(height, ry2 + my)
        if cx2 - cx1 < 16 or cy2 - cy1 < 8:
            return []

        crop = frame[cy1:cy2, cx1:cx2]
        # Boxes come back already shifted by (cx1, cy1): original-frame coordinates.
        lines = self.localizer.locate(crop, offset=(cx1, cy1))
        stats.lines_found += len(lines)
        if priority_regions and len(lines) > 1:
            # Read lines inside YOLO-detected documents/screens/cards before background edges.
            lines = sorted(lines, key=lambda ln: (0 if _box_overlaps_any(ln.bbox, priority_regions) else 1))

        budget = self.config.ocr_max_new_lines_per_frame if max_new_lines is None else max_new_lines
        slots: List[dict] = []
        trocr_slot_indices: List[int] = []

        # Pass 1: filter tiny lines, run Paddle pre-classification, check cache, and apply budget.
        # Original detection order is preserved via `slots`.
        for line in lines:
            box = line.bbox
            if box[3] - box[1] < self.config.ocr_min_line_height:
                stats.too_small += 1
                continue

            paddle_text = (line.recognized_text or "").strip()
            paddle_confidence = line.recognition_confidence
            paddle_decision = None
            paddle_patterns = []
            if paddle_text:
                paddle_decision = self.engine.decide(
                    DecisionInput(
                        frame_id=frame_id, bbox=box, detected_class=None,
                        ocr_text=paddle_text, ocr_confidence=float(paddle_confidence or 0.0),
                    )
                )
                paddle_patterns = self._patterns_from(paddle_decision)

            sig = _crop_signature(frame, box)
            entry = self._match_cache(box, source_class)
            pixels_changed = entry is not None and not _signature_matches(entry.get("sig"), sig)
            if entry is not None and not pixels_changed and not (
                paddle_patterns and entry["tier"] == DecisionTier.PASS_THROUGH
            ):
                entry["bbox"], entry["run"] = box, run_index
                stats.lines_cached += 1
                slots.append({"kind": "cached", "entry": entry})
                continue
            if entry is not None:
                self._cache.remove(entry)

            # Paddle's high-confidence non-PII readings avoid the much slower TrOCR pair.
            # Sensitivity still comes from PII rules, never from confidence alone.
            use_trocr = not (
                paddle_text
                and paddle_confidence is not None
                and paddle_confidence >= PADDLE_FAST_PATH_CONFIDENCE
                and not paddle_patterns
            )
            if use_trocr and budget <= 0:
                if paddle_patterns:
                    # Preserve a rule-based redaction without exceeding the TrOCR budget.
                    use_trocr = False
                else:
                    stats.lines_deferred += 1
                    continue
            if use_trocr and budget > 0:
                budget -= 1

            slot_idx = len(slots)
            slots.append({
                "kind": "uncached",
                "box": box,
                "sig": sig,
                "paddle_text": paddle_text,
                "paddle_confidence": paddle_confidence,
                "paddle_decision": paddle_decision,
                "paddle_patterns": paddle_patterns,
                "use_trocr": use_trocr,
                "result": None,
                "errored": False,
            })
            if use_trocr:
                trocr_slot_indices.append(slot_idx)

        # Pass 2: batch all uncached TrOCR regions together (skipping cached & Paddle fast-path lines).
        if trocr_slot_indices:
            self._execute_ocr_batch(engine, frame, slots, trocr_slot_indices, frame_id, source_class, stats)

        # Pass 3: classify, cache, and emit findings in exact original detection order.
        findings: List[TextFinding] = []
        for slot in slots:
            if slot["kind"] == "cached":
                entry = slot["entry"]
                if entry["tier"] != DecisionTier.PASS_THROUGH:
                    findings.append(self._finding(entry, new=False))
                continue

            stats.lines_attempted += 1
            result = slot["result"]
            paddle_patterns = slot["paddle_patterns"]
            if slot["use_trocr"] and result is None:
                if not slot["errored"]:
                    stats.ocr_errors += 1
                if not paddle_patterns:
                    continue
            stats.lines_read += 1

            box = slot["box"]
            paddle_text = slot["paddle_text"]
            paddle_confidence = slot["paddle_confidence"]
            decision = slot["paddle_decision"]
            trocr_patterns = []
            if result is not None:
                decision = self.engine.decide(
                    DecisionInput(
                        frame_id=frame_id, bbox=box, detected_class=None,
                        ocr_text=result.text, ocr_confidence=float(result.confidence),
                    )
                )
                trocr_patterns = self._patterns_from(decision)
            patterns = list(dict.fromkeys(paddle_patterns + trocr_patterns))
            if decision is None:
                continue
            stats.pii_matches += len(patterns)
            if patterns and decision.tier == DecisionTier.PASS_THROUGH:
                stats.uncertain += 1   # PII-shaped text read at low OCR confidence (still redacted conservatively)
            # A matching PII rule is the sensitivity signal; OCR confidence
            # must not turn a recognized sensitive value into pass-through.
            tier = DecisionTier.AUTO_REDACT if patterns else decision.tier
            entry = {
                "bbox": box, "run": run_index, "tier": tier, "patterns": patterns,
                "conf": float(result.confidence if result is not None else paddle_confidence or 0.0),
                "len": max(len(paddle_text), len(result.text or "") if result is not None else 0),
                "source": source_class,
                "sig": slot["sig"],
            }
            if result is not None or patterns:
                self._cache.append(entry)
            if tier != DecisionTier.PASS_THROUGH:
                findings.append(self._finding(entry, new=True))
        return findings

    def _execute_ocr_batch(
        self,
        engine,
        frame: np.ndarray,
        slots: List[dict],
        trocr_slot_indices: List[int],
        frame_id: str,
        source_class: str,
        stats: TextStats,
    ) -> None:
        """Run batched OCR for uncached regions, aligning results back to exact slots.

        Uses ``engine.read_regions`` when >=2 uncached regions are queued and the engine
        exposes it; falls back cleanly to per-region ``read_region`` for single items,
        legacy/mock engines without ``read_regions``, or batch-level exceptions.
        """
        batch_fn = getattr(engine, "read_regions", None)
        if len(trocr_slot_indices) > 1 and callable(batch_fn):
            batch_regions = [
                {"bbox": slots[idx]["box"], "frame_id": frame_id, "source_class": source_class}
                for idx in trocr_slot_indices
            ]
            batch_size = max(1, int(getattr(self.config, "ocr_batch_size", 8)))
            try:
                accepts_batch_size = False
                try:
                    sig = inspect.signature(batch_fn)
                    accepts_batch_size = "batch_size" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_batch_size = False
                batch_results = (
                    batch_fn(frame, batch_regions, batch_size=batch_size)
                    if accepts_batch_size
                    else batch_fn(frame, batch_regions)
                )
                if batch_results is None:
                    batch_results = []
                self._assign_batch_results(slots, trocr_slot_indices, batch_results)
                return
            except Exception as exc:
                logger.debug("Batched OCR failed (%s); falling back to per-region reads.", exc)

        for idx in trocr_slot_indices:
            slot = slots[idx]
            try:
                slot["result"] = engine.read_region(
                    frame, slot["box"], frame_id=frame_id, source_class=source_class,
                )
            except Exception as exc:
                slot["errored"] = True
                stats.ocr_errors += 1
                logger.debug("OCR failed for a line (%s)", exc)

    @staticmethod
    def _assign_batch_results(
        slots: List[dict],
        trocr_slot_indices: List[int],
        batch_results: list,
    ) -> None:
        """Align batch OCR outputs to their exact queued slots by bbox (FIFO for duplicates)."""
        by_exact: Dict[tuple, deque] = {}
        by_rounded: Dict[tuple, deque] = {}
        for idx in trocr_slot_indices:
            box = tuple(slots[idx]["box"])
            rounded = tuple(int(round(v)) for v in box)
            by_exact.setdefault(box, deque()).append(idx)
            by_rounded.setdefault(rounded, deque()).append(idx)

        for res in batch_results:
            if res is None or getattr(res, "bbox", None) is None:
                continue
            exact = tuple(res.bbox)
            target_idx = None
            q = by_exact.get(exact)
            while q:
                cand = q.popleft()
                if slots[cand]["result"] is None:
                    target_idx = cand
                    break
            if target_idx is None:
                rq = by_rounded.get(tuple(int(round(v)) for v in exact))
                while rq:
                    cand = rq.popleft()
                    if slots[cand]["result"] is None:
                        target_idx = cand
                        break
            if target_idx is not None:
                slots[target_idx]["result"] = res

    # ------------------------------------------------------------------
    def _match_cache(self, box, source_class):
        best, best_iou = None, self.config.iou_threshold
        for entry in self._cache:
            if entry.get("source") != source_class:
                continue
            iou = box_iou(entry["bbox"], box)
            if iou >= best_iou:
                best, best_iou = entry, iou
        return best

    @staticmethod
    def _patterns_from(decision) -> List[str]:
        # reasons look like "extracted text matched PII pattern(s): a, b"
        for reason in decision.reasons:
            if "PII pattern(s):" in reason:
                return [p.strip() for p in reason.split(":", 1)[1].split(",")]
        return []

    @staticmethod
    def _finding(entry, new: bool) -> TextFinding:
        x1, y1, x2, y2 = entry["bbox"]
        return TextFinding(
            bbox=(x1 - 2, y1 - 2, x2 + 2, y2 + 2), tier=entry["tier"], patterns=list(entry["patterns"]),
            ocr_confidence=entry["conf"], source_class=entry["source"], new=new, text_length=entry["len"],
        )
