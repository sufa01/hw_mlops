import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import classifier


@pytest.fixture
def client(monkeypatch):
    # Avoid loading the real ONNX artifact in API contract tests.
    monkeypatch.setattr(classifier, "load", lambda: None)
    monkeypatch.setattr(type(classifier), "ready", property(lambda self: True))
    monkeypatch.setattr(
        classifier,
        "predict",
        lambda x: np.ones((x.shape[0], 1000), dtype=np.float32) / 1000,
    )
    with TestClient(app) as test_client:
        yield test_client
