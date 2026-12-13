from __future__ import annotations

from typing import Sequence

import numpy as np
import pytest

from chronos_sidecar.config import Settings
from chronos_sidecar.pipeline import (
    ModelFamilyError,
    PipelineManager,
    estimate_probability_up,
    forecast_timestamps,
    infer_family,
)


class FakeBackend:
    device = "cpu"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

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
        self.calls.append(
            {
                "series_id": series_id,
                "values": values.copy(),
                "timestamps": list(timestamps),
                "prediction_length": prediction_length,
                "quantile_levels": list(quantile_levels),
                "frequency": frequency,
            }
        )
        last = float(values[-1])
        return np.asarray(
            [[last + 10.0 + (level - 0.5) * 20.0 for level in quantile_levels] for _ in range(prediction_length)]
        )


def make_inputs() -> tuple[list[str], list[float]]:
    return [f"2026-01-{day:02d}" for day in range(1, 9)], [float(value) for value in range(100, 108)]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("amazon/chronos-3-small", "chronos-3"),
        ("/models/chronos-2-synth", "chronos-2"),
        ("amazon/chronos-2", "chronos-2"),
        ("amazon/chronos-bolt-base", "chronos-bolt"),
        ("amazon/chronos-t5-large", "chronos-t5"),
        ("amazon/chronos", "chronos-t5"),
    ],
)
def test_family_inference(model: str, expected: str) -> None:
    assert infer_family(model) == expected


def test_family_override_and_unknown_model() -> None:
    assert infer_family("custom/local-checkpoint", "chronos-3") == "chronos-3"
    with pytest.raises(ModelFamilyError, match="set CHRONOS_FAMILY"):
        infer_family("custom/local-checkpoint")
    with pytest.raises(ModelFamilyError, match="CHRONOS_FAMILY"):
        infer_family("amazon/chronos-3-small", "not-a-family")


def test_summary_math_probability_and_forecast_cache() -> None:
    backend = FakeBackend()
    settings = Settings(model="amazon/chronos-bolt-small", context_length=4, cache_size=2)
    manager = PipelineManager(settings, loader=lambda _model, _family, _device: backend)
    timestamps, values = make_inputs()

    first = manager.forecast(
        model=settings.model,
        series_id="XAUUSD",
        values=values,
        timestamps=timestamps,
        prediction_length=3,
        quantile_levels=[0.1, 0.9],
        frequency=None,
    )

    assert first.cached is False
    assert first.quantile_levels == (0.1, 0.5, 0.9)
    assert set(first.quantiles) == {"0.1", "0.5", "0.9"}
    assert first.summary.last_value == 107.0
    assert first.summary.median_final == pytest.approx(117.0)
    assert first.summary.lower_final == pytest.approx(109.0)
    assert first.summary.upper_final == pytest.approx(125.0)
    assert first.summary.expected_return == pytest.approx(10.0 / 107.0)
    assert first.summary.band_width == pytest.approx(16.0 / 107.0)
    assert first.summary.probability_up == pytest.approx(1.0)
    assert len(backend.calls) == 1
    assert len(backend.calls[0]["values"]) == 4  # Only trailing context is exposed.
    assert len(backend.calls[0]["quantile_levels"]) == 49

    second = manager.forecast(
        model=settings.model,
        series_id="XAUUSD",
        values=values,
        timestamps=timestamps,
        prediction_length=3,
        quantile_levels=[0.9, 0.1],  # Normalization produces the same cache key.
        frequency=None,
    )
    assert second.cached is True
    assert second.quantiles == first.quantiles
    assert len(backend.calls) == 1


def test_monotonic_upward_forecast_has_probability_up_above_half() -> None:
    backend = FakeBackend()
    settings = Settings(model="amazon/chronos-bolt-small")
    manager = PipelineManager(settings, loader=lambda _model, _family, _device: backend)
    timestamps, values = make_inputs()
    result = manager.forecast(
        model=settings.model,
        series_id="TREND",
        values=values,
        timestamps=timestamps,
        prediction_length=2,
        quantile_levels=[0.1, 0.5, 0.9],
        frequency=None,
    )
    assert result.summary.probability_up > 0.5


def test_probability_interpolation_and_clamping() -> None:
    levels = [0.1, 0.5, 0.9]
    values = [90.0, 100.0, 110.0]
    assert estimate_probability_up(levels, values, 100.0) == pytest.approx(0.5)
    assert estimate_probability_up(levels, values, 80.0) == 1.0
    assert estimate_probability_up(levels, values, 120.0) == 0.0


def test_distinct_loaded_models_are_capped_at_two() -> None:
    backends: list[FakeBackend] = []

    def load(_model: str, _family: str, _device: str) -> FakeBackend:
        backend = FakeBackend()
        backends.append(backend)
        return backend

    models = ["amazon/chronos-bolt-tiny", "amazon/chronos-bolt-small", "amazon/chronos-bolt-base"]
    settings = Settings(model=models[0], cache_size=0)
    manager = PipelineManager(settings, loader=load)
    timestamps, values = make_inputs()
    for model in models:
        manager.forecast(
            model=model,
            series_id="XAUUSD",
            values=values,
            timestamps=timestamps,
            prediction_length=1,
            quantile_levels=[0.1, 0.9],
            frequency=None,
        )
    assert len(backends) == 3
    assert manager.health()["loaded"] is False  # The default/oldest model was evicted.


def test_common_timestamp_offsets_and_invalid_frequency() -> None:
    assert forecast_timestamps("2026-01-08", "B", 2) == ["2026-01-09", "2026-01-12"]
    assert forecast_timestamps("2026-01-08T00:00:00", "15min", 2) == [
        "2026-01-08T00:15:00",
        "2026-01-08T00:30:00",
    ]
    assert forecast_timestamps("2026-01-08", "not-a-frequency", 2) is None
    assert forecast_timestamps("2026-01-08", None, 2) is None
