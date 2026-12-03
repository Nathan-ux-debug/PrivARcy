from types import SimpleNamespace

import pytest

from scripts.diagnostics.performance_baseline import _assert_safe_to_load_models, _percentiles


def test_percentiles_uses_nearest_rank_for_small_samples():
    assert _percentiles([0.001, 0.002, 0.003]) == {
        "count": 3,
        "mean_ms": 2.0,
        "p50_ms": 2.0,
        "p95_ms": 3.0,
    }


def test_model_benchmark_refuses_to_start_with_low_available_ram(monkeypatch):
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=512 * 1024**2))

    with pytest.raises(RuntimeError, match="only 0.50 GiB RAM is available"):
        _assert_safe_to_load_models()
