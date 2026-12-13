from __future__ import annotations

import json
from typing import Sequence

import numpy as np
from fastapi.testclient import TestClient

from chronos_sidecar.app import create_app
from chronos_sidecar.config import Settings
from chronos_sidecar.pipeline import PipelineManager


class FakeBackend:
    device = "cpu"

    def __init__(self) -> None:
        self.calls = 0

    def predict(
        self,
        *,
        series_id: str,
        values: np.ndarray,
        timestamps: Sequence[str],
        prediction_length: int,
        quantile_levels: Sequence[float],
        frequency: str | None,
    ) -> np.ndarray:
        self.calls += 1
        last = float(values[-1])
        return np.asarray(
            [[last + 5.0 + (level - 0.5) * 10.0 for level in quantile_levels] for _ in range(prediction_length)]
        )


def payload() -> dict[str, object]:
    return {
        "series": {
            "id": "XAUUSD",
            "timestamps": [f"2026-01-{day:02d}" for day in range(1, 9)],
            "values": [float(value) for value in range(100, 108)],
        },
        "prediction_length": 3,
        "quantile_levels": [0.1, 0.9],
    }


def client_with_fake() -> tuple[TestClient, FakeBackend]:
    backend = FakeBackend()
    settings = Settings(model="amazon/chronos-bolt-small", device="auto")
    manager = PipelineManager(settings, loader=lambda _model, _family, _device: backend)
    return TestClient(create_app(manager=manager)), backend


def test_health_without_loading_model() -> None:
    client, backend = client_with_fake()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model": "amazon/chronos-bolt-small",
        "family": "chronos-bolt",
        "device": "auto",
        "loaded": False,
        "version": "0.1.0",
        "error": None,
    }
    assert backend.calls == 0


def test_forecast_round_trip_with_fake_backend_and_cache() -> None:
    client, backend = client_with_fake()
    response = client.post("/forecast", json=payload())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == "amazon/chronos-bolt-small"
    assert body["family"] == "chronos-bolt"
    assert body["device"] == "cpu"
    assert body["quantile_levels"] == [0.1, 0.5, 0.9]
    assert set(body["quantiles"]) == {"0.1", "0.5", "0.9"}
    assert all(len(values) == 3 for values in body["quantiles"].values())
    assert body["timestamps"] is None
    assert body["summary"]["median_final"] == 112.0
    assert body["summary"]["expected_return"] == 112.0 / 107.0 - 1.0
    assert body["summary"]["probability_up"] > 0.5
    assert body["cached"] is False
    assert isinstance(body["duration_ms"], int)

    cached = client.post("/forecast", json=payload()).json()
    assert cached["cached"] is True
    assert backend.calls == 1
    assert client.get("/health").json()["loaded"] is True


def test_frequency_controls_forecast_timestamps() -> None:
    client, _backend = client_with_fake()
    request = payload()
    request["frequency"] = "B"
    response = client.post("/forecast", json=request)
    assert response.status_code == 200
    assert response.json()["timestamps"] == ["2026-01-09", "2026-01-12", "2026-01-13"]

    request["frequency"] = "invalid offset"
    response = client.post("/forecast", json=request)
    assert response.status_code == 200
    assert response.json()["timestamps"] is None


def test_schema_violations_are_422() -> None:
    client, _backend = client_with_fake()
    short = payload()
    short["series"] = {"id": "X", "timestamps": ["2026-01-01"], "values": [1.0]}
    assert client.post("/forecast", json=short).status_code == 422

    duplicate = payload()
    duplicate["quantile_levels"] = [0.1, 0.1]
    assert client.post("/forecast", json=duplicate).status_code == 422

    bad_horizon = payload()
    bad_horizon["prediction_length"] = 65
    assert client.post("/forecast", json=bad_horizon).status_code == 422


def test_semantic_validation_errors_are_400() -> None:
    client, _backend = client_with_fake()

    mismatch = payload()
    mismatch["series"] = dict(mismatch["series"])
    mismatch["series"]["values"] = mismatch["series"]["values"] + [108.0]
    response = client.post("/forecast", json=mismatch)
    assert response.status_code == 400
    assert "equal length" in response.json()["detail"]

    unsorted = payload()
    unsorted["series"] = dict(unsorted["series"])
    unsorted["series"]["timestamps"] = list(reversed(unsorted["series"]["timestamps"]))
    response = client.post("/forecast", json=unsorted)
    assert response.status_code == 400
    assert "strictly increasing" in response.json()["detail"]

    # Starlette's JSON parser accepts NaN; the semantic layer rejects it.
    response = client.post(
        "/forecast",
        content=json.dumps(payload()).replace("107.0", "NaN"),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400
    assert "finite" in response.json()["detail"]


def test_unknown_family_is_a_safe_400() -> None:
    client, backend = client_with_fake()
    request = payload()
    request["model"] = "custom/unknown-model"
    response = client.post("/forecast", json=request)
    assert response.status_code == 400
    assert "CHRONOS_FAMILY" in response.json()["detail"]
    assert backend.calls == 0


def test_backend_failure_is_502_and_health_stays_available() -> None:
    def fail_loader(_model: str, _family: str, _device: str) -> FakeBackend:
        raise RuntimeError("failed at /private/internal/model.bin")

    settings = Settings(model="amazon/chronos-bolt-small")
    manager = PipelineManager(settings, loader=fail_loader)
    client = TestClient(create_app(manager=manager))
    response = client.post("/forecast", json=payload())
    assert response.status_code == 502
    assert "/private" not in response.text
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "error"
    assert health.json()["loaded"] is False
    assert "/private" not in health.text


def test_invalid_frequency_is_not_sent_to_backend() -> None:
    captured: list[str | None] = []

    class FrequencyBackend(FakeBackend):
        def predict(self, **kwargs: object) -> np.ndarray:
            captured.append(kwargs["frequency"])  # type: ignore[arg-type]
            return super().predict(**kwargs)  # type: ignore[arg-type]

    backend = FrequencyBackend()
    settings = Settings(model="amazon/chronos-bolt-small")
    manager = PipelineManager(settings, loader=lambda _model, _family, _device: backend)
    client = TestClient(create_app(manager=manager))
    request = payload()
    request["frequency"] = "invalid offset"
    assert client.post("/forecast", json=request).status_code == 200
    assert captured == [None]
