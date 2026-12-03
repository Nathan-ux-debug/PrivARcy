"""Local, opt-in performance measurements for the desktop pipeline.

Examples (run from the repository root):
    python scripts/diagnostics/performance_baseline.py preflight
    python scripts/diagnostics/performance_baseline.py offline --video <local-video>
    python scripts/diagnostics/performance_baseline.py live-replay --video <local-video> --seconds 30

The harness never uploads or copies source videos. Processing outputs are written
under a temporary directory and removed when each run exits.
"""

from __future__ import annotations

import argparse
import cProfile
import importlib.util
import json
import math
import platform
import pstats
import shutil
import statistics
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIN_AVAILABLE_RAM_GB = 1.5


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    ordered = sorted(values)
    def nearest_rank(percentile: float) -> float:
        return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]

    return {
        "count": len(ordered),
        "mean_ms": round(statistics.fmean(ordered) * 1000, 3),
        "p50_ms": round(nearest_rank(0.50) * 1000, 3),
        "p95_ms": round(nearest_rank(0.95) * 1000, 3),
    }


def _video_inventory() -> list[dict]:
    import cv2

    samples = []
    for path in sorted((ROOT / "data" / "outputs").glob("*.mp4")):
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                continue
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            samples.append({
                "label": f"local-output-{len(samples) + 1}",
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "frames": frames,
                "duration_s": round(frames / fps, 3) if fps > 0 else None,
                "bytes": path.stat().st_size,
                "is_redacted_output": True,
            })
        finally:
            cap.release()
    return samples


def _prior_live_metrics() -> dict:
    path = ROOT / "data" / "live_measurements.json"
    if not path.is_file():
        return {"count": 0}
    records = json.loads(path.read_text(encoding="utf-8"))
    result = {"count": len(records)}
    for key in ("avg_fps", "latency_ms", "inference_ms"):
        vals = [float(row[key]) for row in records if row.get(key) is not None]
        if vals:
            ordered = sorted(vals)
            p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
            result[key] = {
                "median": round(statistics.median(ordered), 2),
                "p95": round(p95, 2),
            }
    result["time_range"] = [records[0].get("when"), records[-1].get("when")]
    result["error_runs"] = sum(bool(row.get("ended_with_error")) for row in records)
    return result


def preflight() -> dict:
    import cv2
    import psutil

    memory = psutil.virtual_memory()
    model_sizes = {}
    for name in ("best.pt", "best1.pt"):
        path = ROOT / "models" / name
        model_sizes[name] = path.stat().st_size if path.is_file() else None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(memory.total / 1024**3, 2),
        "ram_available_gb": round(memory.available / 1024**3, 2),
        "opencv": cv2.__version__,
        "opencv_threads": cv2.getNumThreads(),
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "torch_cuda_available": "not probed during preflight (requires importing the ML runtime)",
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        "model_bytes": model_sizes,
        "local_redacted_video_samples": _video_inventory(),
        "historical_live_measurements": _prior_live_metrics(),
    }


class _Monitor:
    def __init__(self) -> None:
        import psutil

        self._process = psutil.Process()
        self._process.cpu_percent(None)
        self.peak_rss = self._process.memory_info().rss
        self.cpu_samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, name="performance-monitor", daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(0.25):
            self.peak_rss = max(self.peak_rss, self._process.memory_info().rss)
            self.cpu_samples.append(self._process.cpu_percent(None))

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_rss = max(self.peak_rss, self._process.memory_info().rss)

    def result(self) -> dict:
        return {
            "peak_rss_gb": round(self.peak_rss / 1024**3, 3),
            "mean_process_cpu_percent": round(statistics.fmean(self.cpu_samples), 1) if self.cpu_samples else None,
            "max_process_cpu_percent": round(max(self.cpu_samples), 1) if self.cpu_samples else None,
            "gpu_utilization": "not sampled (CPU-only PyTorch runtime or no compatible provider)",
        }


class _StageTimes:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)

    def wrap(self, owner, name: str, stage: str, restorers: list[Callable]) -> None:
        original = getattr(owner, name)

        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.samples[stage].append(time.perf_counter() - started)

        setattr(owner, name, timed)
        restorers.append(lambda: setattr(owner, name, original))

    def install(self) -> list[Callable]:
        import cv2

        from privarcy.faces.policy import FacePolicy
        from privarcy.pipeline import frame_engine
        from privarcy.pipeline.frame_engine import FrameEngine

        restorers = []
        self.wrap(FrameEngine, "process", "frame_engine", restorers)
        self.wrap(FrameEngine, "_detect", "detect", restorers)
        self.wrap(FrameEngine, "_text_stage", "ocr", restorers)
        self.wrap(FacePolicy, "verdict", "face_identity", restorers)
        self.wrap(frame_engine, "redact_region", "redact", restorers)
        self.wrap(frame_engine, "redact_mask", "redact", restorers)

        native_capture = cv2.VideoCapture
        native_writer = cv2.VideoWriter
        recorder = self

        class CaptureProxy:
            def __init__(self, *args, **kwargs):
                self.inner = native_capture(*args, **kwargs)

            def read(self):
                started = time.perf_counter()
                try:
                    return self.inner.read()
                finally:
                    recorder.samples["decode"].append(time.perf_counter() - started)

            def __getattr__(self, name):
                return getattr(self.inner, name)

        class WriterProxy:
            def __init__(self, *args, **kwargs):
                self.inner = native_writer(*args, **kwargs)

            def write(self, frame):
                started = time.perf_counter()
                try:
                    return self.inner.write(frame)
                finally:
                    recorder.samples["encode_write"].append(time.perf_counter() - started)

            def __getattr__(self, name):
                return getattr(self.inner, name)

        cv2.VideoCapture = CaptureProxy
        cv2.VideoWriter = WriterProxy
        restorers.append(lambda: setattr(cv2, "VideoCapture", native_capture))
        restorers.append(lambda: setattr(cv2, "VideoWriter", native_writer))
        return restorers

    def summary(self, frames: int) -> dict:
        result = {}
        nested = {"detect", "face_identity", "ocr", "redact"}
        for stage, samples in sorted(self.samples.items()):
            result[stage] = {
                **_percentiles(samples),
                "total_ms": round(sum(samples) * 1000, 3),
                "ms_per_processed_frame": round(sum(samples) * 1000 / frames, 3) if frames else None,
                "nested_in_frame_engine": stage in nested,
            }
        return result


def _profile_top20(profiler: cProfile.Profile) -> list[dict]:
    stats = pstats.Stats(profiler)
    top = []
    for (filename, line, function), (primitive, calls, total, cumulative, _callers) in sorted(
        stats.stats.items(), key=lambda item: item[1][3], reverse=True
    )[:20]:
        top.append({
            "function": function,
            "file": Path(filename).name,
            "line": line,
            "calls": calls,
            "cumulative_seconds": round(cumulative, 4),
        })
    return top


def _assert_safe_to_load_models() -> None:
    import psutil

    available_gb = psutil.virtual_memory().available / 1024**3
    if available_gb < MIN_AVAILABLE_RAM_GB:
        raise RuntimeError(
            f"Model benchmark not started: only {available_gb:.2f} GiB RAM is available; "
            f"at least {MIN_AVAILABLE_RAM_GB:.1f} GiB is required by this harness."
        )


@contextmanager
def _temporary_service(service_class, prefix: str):
    with tempfile.TemporaryDirectory(prefix=prefix) as temp:
        service = service_class(Path(temp) / "data")
        try:
            yield service
        finally:
            service.correction_db.close()


def run_offline(video_path: Path, label: str) -> dict:
    _assert_safe_to_load_models()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")

    from privarcy.services.backend import BackendService

    stage_times = _StageTimes()
    restorers = stage_times.install()
    profiler = cProfile.Profile()
    monitor = _Monitor()
    try:
        with _temporary_service(BackendService, "privarcy-perf-") as service:
            model_started = time.perf_counter()
            monitor.start()
            profiler.enable()
            service._get_model("offline")
            model_load_ms = (time.perf_counter() - model_started) * 1000
            started = time.perf_counter()
            result = service.run_job(str(video_path), face_policy=service.new_face_policy("auto"))
            elapsed = time.perf_counter() - started
            monitor.stop()
            profiler.disable()
            return {
                "sample": label,
                "width": result.width,
                "height": result.height,
                "fps": round(result.avg_fps, 3),
                "frames": result.frames,
                "elapsed_s": round(elapsed, 3),
                "model_load_ms": round(model_load_ms, 1),
                "ocr_available": bool(service.ocr_provider.status().get("available")),
                "stages": stage_times.summary(result.frames),
                "resources": monitor.result(),
                "profile_top20": _profile_top20(profiler),
            }
    finally:
        monitor.stop() if monitor._thread.is_alive() else None
        for restore in reversed(restorers):
            restore()


def run_live_replay(video_path: Path, label: str, seconds: float) -> dict:
    _assert_safe_to_load_models()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")

    import cv2

    from privarcy.services.backend import BackendService

    stage_times = _StageTimes()
    restorers = stage_times.install()
    profiler = cProfile.Profile()
    monitor = _Monitor()
    try:
        with _temporary_service(BackendService, "privarcy-live-perf-") as service:
            try:
                source = cv2.VideoCapture(str(video_path))
                if not source.isOpened():
                    source.release()
                    raise RuntimeError("The selected replay video could not be opened.")
                width = int(source.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = float(source.get(cv2.CAP_PROP_FPS) or 30.0)
                source.release()

                class ReplayCapture:
                    def __init__(self, _source) -> None:
                        self.capture = cv2.VideoCapture(str(video_path))
                        self.started = time.perf_counter()
                        self.frame_index = 0

                    def read(self):
                        due = self.started + self.frame_index / fps
                        delay = due - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                        ok, frame = self.capture.read()
                        if not ok:
                            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = self.capture.read()
                        if ok:
                            self.frame_index += 1
                        return ok, frame

                    def __getattr__(self, name):
                        return getattr(self.capture, name)

                monitor.start()
                profiler.enable()
                session = service.start_live(
                    0, width=width, height=height, fps=fps,
                    capture_factory=lambda source: ReplayCapture(source), record=True,
                )
                if not session.is_live:
                    raise RuntimeError(session.error or "The recorded live replay did not start.")
                time.sleep(seconds)
                status = session.status()
                latencies = list(session._latencies)
                processing = list(session._proc_times)
                service.stop_live()
                profiler.disable()
                monitor.stop()
                return {
                    "sample": label,
                    "width": width,
                    "height": height,
                    "source_fps": round(fps, 3),
                    "measured_seconds": seconds,
                    "frames_processed": status["frames"],
                    "processed_fps": round(status["fps"], 3),
                    "dropped_frames": status["dropped_frames"],
                    "masked_frames": status["masked_frames"],
                    "camera_to_redacted_frame_latency": _percentiles(latencies),
                    "processing_time_per_frame": _percentiles(processing),
                    "recording_write_ms_total": round(sum(stage_times.samples["encode_write"]) * 1000, 3),
                    "stages": stage_times.summary(status["frames"]),
                    "resources": monitor.result(),
                    "profile_top20": _profile_top20(profiler),
                }
            finally:
                if service.live_session is not None:
                    service.stop_live()
    finally:
        monitor.stop() if monitor._thread.is_alive() else None
        profiler.disable()
        for restore in reversed(restorers):
            restore()


def main() -> int:
    parser = argparse.ArgumentParser(description="Local-only desktop performance baseline harness.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight", help="Report hardware, local sample inventory, and saved live telemetry.")
    for mode in ("offline", "live-replay"):
        command = "Profile the offline pipeline" if mode == "offline" else "Profile live mode using a paced local video."
        mode_parser = subparsers.add_parser(mode, help=command)
        mode_parser.add_argument("--video", required=True, type=Path)
        mode_parser.add_argument("--label", default="local-sample")
        mode_parser.add_argument("--json", type=Path, default=Path(tempfile.gettempdir()) / f"privarcy-{mode}.json")
        if mode == "live-replay":
            mode_parser.add_argument("--seconds", type=float, default=30.0)
    args = parser.parse_args()

    try:
        if args.command == "preflight":
            report = preflight()
        elif args.command == "offline":
            report = run_offline(args.video, args.label)
        else:
            if args.seconds <= 0:
                raise ValueError("--seconds must be greater than zero.")
            report = run_live_replay(args.video, args.label, args.seconds)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"Benchmark failed: {type(exc).__name__}: {exc}\n")
    if args.command != "preflight":
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Report saved to {args.json.resolve()}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
