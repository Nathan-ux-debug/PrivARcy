import sys
import types
from typing import ClassVar

from privarcy.paths import model_path
from privarcy.services.backend import BackendService


def test_offline_and_realtime_models_load_lazily_and_independently(tmp_path, monkeypatch):
    loaded_paths = []

    class Model:
        names: ClassVar[dict[int, str]] = {0: "face"}

        def __init__(self, path):
            self.path = path
            loaded_paths.append(path)

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Model))
    service = BackendService(tmp_path / "data")
    try:
        assert service.pipeline.model is None
        assert loaded_paths == []
        assert service.model_paths["offline"] == str(model_path())
        expected_realtime = model_path("best1.pt")
        assert service.model_paths["realtime"] == str(expected_realtime if expected_realtime.is_file() else model_path())

        service.configure_models("offline.pt", "realtime.pt")
        assert service.pipeline.model_path == "offline.pt"
        offline = service._get_model("offline")
        realtime = service._get_model("realtime")

        assert loaded_paths == ["offline.pt", "realtime.pt"]
        assert offline is not realtime
        assert service._get_model("offline") is offline
        assert service.pipeline.model is offline
        assert service.diagnostics()["models"] == {
            "offline": {"path": "offline.pt", "loaded": True},
            "realtime": {"path": "realtime.pt", "loaded": True},
        }
    finally:
        service.shutdown()
