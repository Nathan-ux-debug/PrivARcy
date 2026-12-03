# Performance Baseline — Phase 0

**Status: partial; Phase 1 has not started.** The available machine and media
do not support a safe, representative end-to-end benchmark yet. No application
performance behavior was changed for this baseline.

## What was measured

The local-only preflight harness is
[`scripts/diagnostics/performance_baseline.py`](../scripts/diagnostics/performance_baseline.py).
It inventories local redacted clips without printing their filenames, summarizes
the app's saved live telemetry, and provides real-pipeline `offline` and paced
`live-replay` cProfile/stage-timing modes. The model modes refuse to start below
1.5 GiB available RAM to avoid exhausting the machine.

Preflight was run on 2026-12-03:

| Host/runtime | Measured value |
|---|---:|
| OS | Windows 11 |
| Python | 3.13.1 |
| CPU | Intel, 8 physical / 12 logical cores |
| RAM | 7.71 GiB total; **0.49 GiB available at measurement time** |
| PyTorch | 2.14.1+cpu; CUDA unavailable |
| OpenCV | 5.0.0, 12 threads |
| Model files | 20.3 MB offline; 5.4 MB realtime |

The saved history contains 50 actual live-session summaries dated 2026-10-26
through 2026-12-02. These are **session aggregates**, not a fresh run or raw
per-frame percentiles:

| Historical live metric | Median across sessions | P95 across sessions |
|---|---:|---:|
| Processed FPS | 18.79 | 30.22 |
| Capture-to-redacted-frame latency (stored session mean) | 12.8 ms | 39.9 ms |
| Processing time per frame (stored session mean) | 9.9 ms | 33.5 ms |
| Sessions ending with an error | 0 / 50 | — |

Dropped-frame counts were not persisted in this history, so they cannot be
reconstructed. The latency figure is capture-to-processing-completion, not
camera-to-screen paint latency.

## Media and benchmark limitations

The checkout contains 14 local **redacted** 640×480 clips (6.97–43.53 seconds)
and one 362×314 redacted clip (2.47 seconds). The available source referenced by
the local job manifests is also only 362×314 and 5.63 seconds. There are no
raw, known-content 720p/1080p/4K test videos with verified faces, cards, and
screens. Redacted outputs are not suitable for measuring detector recall or
redaction quality.

The current free-memory measurement is below the harness's 1.5 GiB safety
threshold. Therefore, real-model offline processing, live replay, cold model
loading, CPU/RAM peak profiling, and cProfile stage timings were **not run**.
No live camera or phone stream was connected for a fresh measurement.

| Requested measure | Phase-0 result |
|---|---|
| Launch → window shown → usable page → models ready | Not measured. Source inspection finds a 7.4 s minimum splash hold and lazy model loading; this is not a measured startup timeline. |
| Offline FPS and read/detect/face/OCR/redact/encode time | Not measured; the harness is ready, but the model run was blocked by the RAM safety guard and no qualifying raw sample exists. |
| Live delay/FPS/drops/write time | Historical session aggregates above only. No current replay/camera run; dropped counts were not saved. |
| UI paint frames >16 ms / event-loop stalls >100 ms | Not measured. |
| Review, correction-log, and history open time at 10/1,000/20,000 rows | Not measured. Existing views perform synchronous loading/building; history and corrections request at most 100 and 500 rows respectively, while review gathers up to 200 jobs. |
| Peak RAM / CPU / GPU utilization | No processing-run measurements. Host has a CPU-only PyTorch runtime; GPU utilization was not collected. |

## Ranked profiling hypotheses (not measured gains)

These are investigation priorities, not optimization commitments. No fps or
latency gains are claimed; each change must be measured and privacy behavior
verified before keeping it.

| Rank | Likely opportunity | Evidence / risk |
|---:|---|---|
| 1 | Remove or make configurable the fixed splash wait | `SPLASH_MIN_SECONDS` is 7.4 s. Low implementation effort; user-visible timing change should be measured. |
| 2 | Move review/history/correction data loading and large widget construction off the GUI thread | Page `on_show()` handlers synchronously query services and build widgets. Likely UI responsiveness gain; measure paint/stalls with realistic row counts. |
| 3 | Make editor scrubbing decode asynchronously and show cached frames first | The editor reads a frame synchronously when selecting/loading frames. Likely responsiveness gain; preserve exact frame/result semantics. |
| 4 | Measure cold model load and first-inference warm-up separately | Models load lazily on first use; the UI timeline and first-use delay are not currently represented by saved metrics. |
| 5 | Overlap offline decode, inference, and encode using bounded queues | The current video loop reads, processes, and writes serially. Potential throughput improvement; cancellation/resume and output integrity need regression tests. |
| 6 | Profile offline inference size and backend on representative inputs | Offline `imgsz` is 1280. Potentially high CPU cost; do not lower it without per-class recall/precision evidence. |
| 7 | Profile OCR and face identity separately on known-content clips | No stage timings or suitable raw clips were available. Keep detection and fail-closed redaction behavior unchanged. |
| 8 | Profile repeated editor rendering and manual mask allocation | Ellipse/freehand masks can allocate frame-sized arrays. Cache/reuse only after output-equivalence tests. |
| 9 | Profile live preview/recording copies and writer time | Live mode intentionally keeps the newest frame and returns a copy to consumers; optimize only while preserving redacted-only output and fail-closed masking. |
| 10 | Measure storage queries and database costs at 10/1,000/20,000 records | Existing page limits cap displayed data, but actual query/build costs at requested scales have not been established. |

## Reproduce / continue Phase 0

Run preflight without loading ML models:

```powershell
.\.venv\Scripts\python.exe scripts\diagnostics\performance_baseline.py preflight
```

After representative clips are available and at least 1.5 GiB RAM is free:

```powershell
.\.venv\Scripts\python.exe scripts\diagnostics\performance_baseline.py offline --video <local-raw-video> --label sample-720p
.\.venv\Scripts\python.exe scripts\diagnostics\performance_baseline.py live-replay --video <local-video> --seconds 30 --label replay-720p
```

The script writes JSON results under the system temporary directory by default.
It does not upload/copy input videos; processing outputs use a temporary data
directory and are removed after the run. Startup, GUI paint/event-loop, and
large-list benchmarks still need to be added/run on a machine with enough free
memory and a populated, representative test dataset.

**Phase gate:** do not begin Phase 1 or claim a performance baseline until the
missing startup/UI/list timings and representative raw-media processing run
have been collected.
