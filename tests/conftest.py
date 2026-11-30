"""Fixtures partagées pour charger chaque service fog isolément sans conflit."""

import importlib.util
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from prometheus_client import REGISTRY

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clear_fog_metrics() -> None:
    """Retire les métriques fog_* / process_* enregistrées entre deux chargements."""
    collectors = list(REGISTRY._collector_to_names.keys())
    for collector in collectors:
        names = REGISTRY._collector_to_names.get(collector, ())
        if any(name.startswith("fog_") for name in names):
            REGISTRY.unregister(collector)


def make_image_bytes(
    width: int = 128,
    height: int = 128,
    *,
    bright_circle: bool = False,
    ext: str = ".png",
) -> bytes:
    """Génère une image synthétique en mémoire (aucun fichier médical requis)."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    if bright_circle:
        cv2.circle(img, (width // 2, height // 2), min(width, height) // 5, (240, 240, 240), -1)
    ok, buf = cv2.imencode(ext, img)
    assert ok, "Impossible d'encoder l'image synthétique"
    return buf.tobytes()


class FakePrediction:
    """Simule le tenseur retourné par un modèle Keras (.numpy())."""

    def __init__(self, value: float) -> None:
        self._value = value

    def numpy(self) -> np.ndarray:
        # Float64 keeps nominal decimal thresholds (for example 0.4) exact
        # relative to the Python float configured by the service.
        return np.array([[self._value]], dtype=np.float64)


class FakeKerasModel:
    """Faux modèle Keras configurable pour tester detection sans TensorFlow."""

    def __init__(self, prob: float = 0.85, input_shape=(None, 128, 128, 1)) -> None:
        self.input_shape = input_shape
        self.prob = prob
        self.calls = 0

    def __call__(self, x, training: bool = False):  # noqa: ARG002
        self.calls += 1
        return FakePrediction(self.prob)


def make_fake_tensorflow(model: FakeKerasModel | None = None, load_error: Exception | None = None):
    """Construit un faux module tensorflow minimal pour sys.modules."""
    tf_mod = types.ModuleType("tensorflow")
    keras_mod = types.ModuleType("tensorflow.keras")
    models_mod = types.ModuleType("tensorflow.keras.models")
    config_mod = types.ModuleType("tensorflow.config")
    threading_mod = types.ModuleType("tensorflow.config.threading")

    def _load_model(path, compile=False):  # noqa: A002, ARG001
        if load_error is not None:
            raise load_error
        return model if model is not None else FakeKerasModel()

    models_mod.load_model = _load_model
    keras_mod.models = models_mod
    threading_mod.set_intra_op_parallelism_threads = lambda n: None
    threading_mod.set_inter_op_parallelism_threads = lambda n: None
    config_mod.threading = threading_mod
    tf_mod.keras = keras_mod
    tf_mod.config = config_mod
    return tf_mod


@pytest.fixture
def load_service(monkeypatch):
    """Charge fog/<service>/main.py par chemin avec un nom de module unique."""
    loaded_names: list[str] = []

    def _loader(
        service: str,
        *,
        env: dict[str, str] | None = None,
        fake_tf: types.ModuleType | None = None,
    ):
        _clear_fog_metrics()
        if env:
            for key, val in env.items():
                monkeypatch.setenv(key, val)

        if fake_tf is not None:
            monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

        module_name = f"fog_{service}_main_test"
        main_path = REPO_ROOT / "fog" / service / "main.py"
        spec = importlib.util.spec_from_file_location(module_name, main_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        loaded_names.append(module_name)
        spec.loader.exec_module(module)
        return module

    yield _loader

    for name in loaded_names:
        sys.modules.pop(name, None)
    _clear_fog_metrics()
