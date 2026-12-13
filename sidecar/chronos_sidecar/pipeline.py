"""Chronos model adapters, lazy model registry, caching, and forecast math.

Only this module knows about chronos-forecasting's family-specific APIs.  The
heavy imports are inside loader/adapter methods so importing this module needs
only NumPy.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Protocol, Sequence

import numpy as np

from .config import Settings

logger = logging.getLogger(__name__)

ChronosFamily = Literal["chronos-3", "chronos-2", "chronos-bolt", "chronos-t5"]
FAMILIES: tuple[ChronosFamily, ...] = ("chronos-3", "chronos-2", "chronos-bolt", "chronos-t5")
DENSE_PROBABILITY_LEVELS: tuple[float, ...] = tuple(round(step * 0.02, 2) for step in range(1, 50))


class ModelFamilyError(ValueError):
    """The configured/requested model cannot be mapped to a Chronos family."""


class BackendError(RuntimeError):
    """A safe, user-facing forecasting backend failure."""


def infer_family(model: str, override: str | None = None) -> ChronosFamily:
    """Infer a family from an HF id/local path, or validate an explicit override."""

    if override:
        normalized = override.strip().lower()
        if normalized not in FAMILIES:
            raise ModelFamilyError("CHRONOS_FAMILY must be one of: chronos-3, chronos-2, chronos-bolt, chronos-t5")
        return normalized  # type: ignore[return-value]

    name = model.lower()
    if "chronos-3" in name:
        return "chronos-3"
    if "chronos-2" in name:  # Also covers chronos-2-synth.
        return "chronos-2"
    if "chronos-bolt" in name:
        return "chronos-bolt"
    if "chronos-t5" in name or "chronos" in name:
        return "chronos-t5"
    raise ModelFamilyError("Could not infer the Chronos family; set CHRONOS_FAMILY explicitly")


def normalize_quantile_levels(levels: Sequence[float]) -> tuple[float, ...]:
    """Return sorted requested levels, adding the mandatory median."""

    return tuple(sorted(set(float(level) for level in levels) | {0.5}))


def probability_levels(requested: Sequence[float]) -> tuple[float, ...]:
    """Dense internal grid used for probability_up plus all response levels."""

    return tuple(sorted(set(DENSE_PROBABILITY_LEVELS) | set(requested)))


def estimate_probability_up(levels: Sequence[float], final_values: Sequence[float], last_value: float) -> float:
    """Estimate P(final > last) by linearly interpolating the quantile function.

    This is a distributional estimate, not a calibrated classification
    probability. Tails outside the dense grid are clamped to zero/one.
    """

    values = np.maximum.accumulate(np.asarray(final_values, dtype=np.float64))
    cdf_at_last = float(np.interp(last_value, values, np.asarray(levels, dtype=np.float64), left=0.0, right=1.0))
    return float(np.clip(1.0 - cdf_at_last, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class SummaryData:
    last_value: float
    last_timestamp: str
    median_final: float
    lower_final: float
    upper_final: float
    expected_return: float
    probability_up: float
    band_width: float


def build_summary(
    *,
    last_value: float,
    last_timestamp: str,
    requested_levels: Sequence[float],
    requested_values: np.ndarray,
    internal_levels: Sequence[float],
    internal_values: np.ndarray,
) -> SummaryData:
    median_final = float(requested_values[-1, requested_levels.index(0.5)])
    lower_final = float(requested_values[-1, 0])
    upper_final = float(requested_values[-1, -1])
    return SummaryData(
        last_value=float(last_value),
        last_timestamp=last_timestamp,
        median_final=median_final,
        lower_final=lower_final,
        upper_final=upper_final,
        expected_return=median_final / last_value - 1.0,
        probability_up=estimate_probability_up(internal_levels, internal_values[-1], last_value),
        band_width=(upper_final - lower_final) / last_value,
    )


class ForecastBackend(Protocol):
    """Small injection seam used by tests and by the real family adapter."""

    device: str

    def predict(
        self,
        *,
        series_id: str,
        values: np.ndarray,
        timestamps: Sequence[str],
        prediction_length: int,
        quantile_levels: Sequence[float],
        frequency: str | None,
    ) -> np.ndarray: ...


class BackendLoader(Protocol):
    def __call__(self, model: str, family: ChronosFamily, device: str) -> ForecastBackend: ...


def _as_numpy(value: object) -> np.ndarray:
    """Convert CPU/GPU torch tensors without importing torch at module scope."""

    candidate = value
    if hasattr(candidate, "detach"):
        candidate = candidate.detach()  # type: ignore[union-attr]
    if hasattr(candidate, "cpu"):
        candidate = candidate.cpu()  # type: ignore[union-attr]
    if hasattr(candidate, "numpy"):
        candidate = candidate.numpy()  # type: ignore[union-attr]
    return np.asarray(candidate, dtype=np.float64)


class ChronosBackend:
    """Version isolation for the public chronos-forecasting >=3.0 APIs."""

    def __init__(self, raw_pipeline: object, family: ChronosFamily, device: str) -> None:
        self.raw_pipeline = raw_pipeline
        self.family = family
        self.device = device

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
        if self.family == "chronos-3":
            return self._predict_chronos_3(
                series_id, values, timestamps, prediction_length, quantile_levels, frequency
            )
        if self.family == "chronos-2":
            return self._predict_chronos_2(
                series_id, values, timestamps, prediction_length, quantile_levels, frequency
            )
        if self.family == "chronos-bolt":
            return self._predict_bolt(values, prediction_length, quantile_levels)
        return self._predict_chronos_t5(values, prediction_length, quantile_levels)

    def _predict_dataframe(
        self,
        series_id: str,
        values: np.ndarray,
        timestamps: Sequence[str],
        prediction_length: int,
        quantile_levels: Sequence[float],
        frequency: str | None,
    ) -> np.ndarray:
        import pandas as pd  # Heavy optional dependency, imported only for inference.

        frame = pd.DataFrame(
            {
                "item_id": series_id,
                "timestamp": pd.to_datetime(list(timestamps)),
                "target": values.astype(np.float32),
            }
        )
        result = self.raw_pipeline.predict_df(  # type: ignore[attr-defined]
            frame,
            prediction_length=prediction_length,
            quantile_levels=list(quantile_levels),
            context_length=len(values),
            freq=frequency,
        )
        return np.column_stack([_as_numpy(result[str(level)].to_numpy()) for level in quantile_levels])

    def _predict_chronos_3(
        self,
        series_id: str,
        values: np.ndarray,
        timestamps: Sequence[str],
        prediction_length: int,
        quantile_levels: Sequence[float],
        frequency: str | None,
    ) -> np.ndarray:
        # Chronos3Pipeline.predict_df returns one quantile column per level.
        return self._predict_dataframe(
            series_id, values, timestamps, prediction_length, quantile_levels, frequency
        )

    def _predict_chronos_2(
        self,
        series_id: str,
        values: np.ndarray,
        timestamps: Sequence[str],
        prediction_length: int,
        quantile_levels: Sequence[float],
        frequency: str | None,
    ) -> np.ndarray:
        # Chronos2Pipeline uses the same long-DataFrame public contract.
        return self._predict_dataframe(
            series_id, values, timestamps, prediction_length, quantile_levels, frequency
        )

    def _predict_tensor_quantiles(
        self, values: np.ndarray, prediction_length: int, quantile_levels: Sequence[float]
    ) -> np.ndarray:
        import torch

        context = torch.tensor(values, dtype=torch.float32).unsqueeze(0)
        quantiles, _mean = self.raw_pipeline.predict_quantiles(  # type: ignore[attr-defined]
            context,
            prediction_length=prediction_length,
            quantile_levels=list(quantile_levels),
        )
        array = _as_numpy(quantiles)
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        return array

    def _predict_bolt(
        self, values: np.ndarray, prediction_length: int, quantile_levels: Sequence[float]
    ) -> np.ndarray:
        # Bolt returns (batch, horizon, levels) from predict_quantiles.
        return self._predict_tensor_quantiles(values, prediction_length, quantile_levels)

    def _predict_chronos_t5(
        self, values: np.ndarray, prediction_length: int, quantile_levels: Sequence[float]
    ) -> np.ndarray:
        # Original Chronos returns sample-derived quantiles in the same layout.
        return self._predict_tensor_quantiles(values, prediction_length, quantile_levels)


def _load_backend(model: str, family: ChronosFamily, device: str) -> ForecastBackend:
    """Load weights on first use; never called while importing the FastAPI app."""

    try:
        torch = importlib.import_module("torch")
        chronos = importlib.import_module("chronos")
    except ImportError as exc:
        raise BackendError(
            "Forecast dependencies are not installed; install requirements-forecast.txt in the sidecar environment"
        ) from exc

    resolved_device = device
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"

    class_names = {
        "chronos-3": "Chronos3Pipeline",
        "chronos-2": "Chronos2Pipeline",
        "chronos-bolt": "ChronosBoltPipeline",
        "chronos-t5": "ChronosPipeline",
    }
    try:
        pipeline_class = getattr(chronos, class_names[family])
    except AttributeError as exc:
        raise BackendError("The installed chronos-forecasting version does not support the selected family") from exc
    raw_pipeline = pipeline_class.from_pretrained(model, device_map=resolved_device)
    return ChronosBackend(raw_pipeline, family, resolved_device)


@dataclass(frozen=True, slots=True)
class CachedForecast:
    internal_levels: tuple[float, ...]
    internal_values: np.ndarray
    device: str


@dataclass(frozen=True, slots=True)
class ForecastOutcome:
    model: str
    family: ChronosFamily
    device: str
    prediction_length: int
    quantile_levels: tuple[float, ...]
    quantiles: dict[str, list[float]]
    summary: SummaryData
    duration_ms: int
    cached: bool


@dataclass(slots=True)
class _ModelStatus:
    loaded: bool = False
    device: str = "auto"
    error: str | None = None


CacheKey = tuple[str, str, int, tuple[float, ...]]


class PipelineManager:
    """Two-model LRU plus forecast LRU, with serialized blocking inference."""

    def __init__(self, settings: Settings, loader: BackendLoader | None = None) -> None:
        self.settings = settings
        self._loader: BackendLoader = loader or _load_backend
        self._models: OrderedDict[str, ForecastBackend] = OrderedDict()
        self._cache: OrderedDict[CacheKey, CachedForecast] = OrderedDict()
        self._statuses: dict[str, _ModelStatus] = {}
        self._inference_lock = threading.Lock()
        self._state_lock = threading.RLock()

    def _status(self, model: str) -> _ModelStatus:
        with self._state_lock:
            return self._statuses.setdefault(model, _ModelStatus(device=self.settings.device))

    def _set_status(self, model: str, *, loaded: bool, device: str, error: str | None) -> None:
        with self._state_lock:
            self._statuses[model] = _ModelStatus(loaded=loaded, device=device, error=error)

    def health(self) -> dict[str, object]:
        model = self.settings.model
        try:
            family: ChronosFamily | None = infer_family(model, self.settings.family)
            family_error = None
        except ModelFamilyError as exc:
            family = None
            family_error = str(exc)
        with self._state_lock:
            status = self._statuses.get(model, _ModelStatus(device=self.settings.device))
            loaded, device, error = status.loaded, status.device, status.error
        error = family_error or error
        return {
            "status": "error" if error else "ok",
            "model": model,
            "family": family,
            "device": device,
            "loaded": loaded,
            "error": error,
        }

    def _get_backend(self, model: str, family: ChronosFamily) -> ForecastBackend:
        if model in self._models:
            backend = self._models.pop(model)
            self._models[model] = backend
            return backend

        try:
            backend = self._loader(model, family, self.settings.device)
        except BackendError as exc:
            self._set_status(model, loaded=False, device=self.settings.device, error=str(exc))
            raise
        except Exception as exc:
            logger.exception("model load failed model=%s", model)
            message = "The model could not be loaded; check sidecar logs for details"
            self._set_status(model, loaded=False, device=self.settings.device, error=message)
            raise BackendError(message) from exc

        self._models[model] = backend
        while len(self._models) > 2:
            evicted, _ = self._models.popitem(last=False)
            self._set_status(evicted, loaded=False, device=self.settings.device, error=None)
        self._set_status(model, loaded=True, device=str(backend.device), error=None)
        return backend

    @staticmethod
    def _series_hash(series_id: str, values: np.ndarray, timestamps: Sequence[str]) -> str:
        digest = hashlib.sha256()
        digest.update(series_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update("\0".join(timestamps).encode("utf-8"))
        digest.update(b"\0")
        digest.update(np.ascontiguousarray(values, dtype=np.float64).tobytes())
        return digest.hexdigest()

    def _cache_get(self, key: CacheKey) -> CachedForecast | None:
        if self.settings.cache_size == 0:
            return None
        with self._state_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
            return cached

    def _cache_put(self, key: CacheKey, forecast: CachedForecast) -> None:
        if self.settings.cache_size == 0:
            return
        with self._state_lock:
            self._cache[key] = forecast
            self._cache.move_to_end(key)
            while len(self._cache) > self.settings.cache_size:
                self._cache.popitem(last=False)

    @staticmethod
    def _validate_output(output: np.ndarray, horizon: int, levels: int) -> np.ndarray:
        array = np.asarray(output, dtype=np.float64)
        if array.shape != (horizon, levels):
            raise BackendError("The forecasting backend returned an unexpected quantile shape")
        if not np.isfinite(array).all():
            raise BackendError("The forecasting backend returned non-finite quantiles")
        # Defend the interpolation and lower/upper summaries against quantile crossing.
        return np.maximum.accumulate(array, axis=1)

    def _outcome(
        self,
        *,
        model: str,
        family: ChronosFamily,
        cached: CachedForecast,
        requested: tuple[float, ...],
        prediction_length: int,
        last_value: float,
        last_timestamp: str,
        started: float,
        cache_hit: bool,
    ) -> ForecastOutcome:
        indices = [cached.internal_levels.index(level) for level in requested]
        requested_values = cached.internal_values[:, indices]
        quantiles = {
            str(level): [float(value) for value in requested_values[:, index]]
            for index, level in enumerate(requested)
        }
        summary = build_summary(
            last_value=last_value,
            last_timestamp=last_timestamp,
            requested_levels=requested,
            requested_values=requested_values,
            internal_levels=cached.internal_levels,
            internal_values=cached.internal_values,
        )
        return ForecastOutcome(
            model=model,
            family=family,
            device=cached.device,
            prediction_length=prediction_length,
            quantile_levels=requested,
            quantiles=quantiles,
            summary=summary,
            duration_ms=max(0, int(round((time.perf_counter() - started) * 1000))),
            cached=cache_hit,
        )

    def forecast(
        self,
        *,
        model: str,
        series_id: str,
        values: Sequence[float],
        timestamps: Sequence[str],
        prediction_length: int,
        quantile_levels: Sequence[float],
        frequency: str | None,
    ) -> ForecastOutcome:
        started = time.perf_counter()
        family = infer_family(model, self.settings.family)
        requested = normalize_quantile_levels(quantile_levels)
        internal = probability_levels(requested)
        context_values = np.asarray(values[-self.settings.context_length :], dtype=np.float32)
        context_timestamps = list(timestamps[-self.settings.context_length :])
        key: CacheKey = (
            model,
            self._series_hash(series_id, context_values, context_timestamps),
            prediction_length,
            requested,
        )

        cached = self._cache_get(key)
        cache_hit = cached is not None
        if cached is None:
            # Loading and inference share one lock: no concurrent torch calls and
            # no duplicate model loads. The async route invokes this in a worker.
            with self._inference_lock:
                cached = self._cache_get(key)  # Double-check after waiting.
                cache_hit = cached is not None
                if cached is None:
                    backend = self._get_backend(model, family)
                    valid_frequency = frequency if forecast_timestamps(timestamps[-1], frequency, 1) else None
                    try:
                        output = backend.predict(
                            series_id=series_id,
                            values=context_values,
                            timestamps=context_timestamps,
                            prediction_length=prediction_length,
                            quantile_levels=internal,
                            frequency=valid_frequency,
                        )
                        internal_values = self._validate_output(output, prediction_length, len(internal))
                    except BackendError as exc:
                        self._set_status(model, loaded=True, device=str(backend.device), error=str(exc))
                        raise
                    except Exception as exc:
                        logger.exception("forecast backend failed model=%s", model)
                        message = "The forecasting backend failed; check sidecar logs for details"
                        self._set_status(model, loaded=True, device=str(backend.device), error=message)
                        raise BackendError(message) from exc
                    internal_values.setflags(write=False)
                    cached = CachedForecast(internal, internal_values, str(backend.device))
                    self._set_status(model, loaded=True, device=str(backend.device), error=None)
                    self._cache_put(key, cached)

        outcome = self._outcome(
            model=model,
            family=family,
            cached=cached,
            requested=requested,
            prediction_length=prediction_length,
            last_value=float(values[-1]),
            last_timestamp=timestamps[-1],
            started=started,
            cache_hit=cache_hit,
        )
        logger.info(
            "forecast model=%s points=%d horizon=%d duration_ms=%d cached=%s",
            model,
            len(context_values),
            prediction_length,
            outcome.duration_ms,
            outcome.cached,
        )
        return outcome


def _format_timestamp(value: datetime, *, date_only: bool) -> str:
    if date_only:
        return value.strftime("%Y-%m-%d")
    rendered = value.isoformat()
    return rendered.replace("+00:00", "Z")


def _fallback_timestamps(last_timestamp: str, frequency: str, horizon: int) -> list[str] | None:
    """Small common-offset fallback for schema/tests without pandas installed."""

    match = re.fullmatch(r"(\d*)(D|B|h|H|min|T)", frequency.strip())
    if not match:
        return None
    count = int(match.group(1) or "1")
    if count < 1:
        return None
    unit = match.group(2)
    try:
        current = datetime.fromisoformat(last_timestamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    date_only = re.fullmatch(r"\d{4}-\d{2}-\d{2}", last_timestamp) is not None
    results: list[str] = []
    for _ in range(horizon):
        if unit == "B":
            advanced = 0
            while advanced < count:
                current += timedelta(days=1)
                if current.weekday() < 5:
                    advanced += 1
        else:
            delta = {
                "D": timedelta(days=count),
                "h": timedelta(hours=count),
                "H": timedelta(hours=count),
                "min": timedelta(minutes=count),
                "T": timedelta(minutes=count),
            }[unit]
            current += delta
        results.append(_format_timestamp(current, date_only=date_only))
    return results


def forecast_timestamps(last_timestamp: str, frequency: str | None, horizon: int) -> list[str] | None:
    """Extrapolate only with a valid pandas offset alias; otherwise return null."""

    if not frequency:
        return None
    try:
        import pandas as pd
    except ImportError:
        return _fallback_timestamps(last_timestamp, frequency, horizon)
    try:
        future = pd.date_range(start=last_timestamp, periods=horizon + 1, freq=frequency)[1:]
    except (TypeError, ValueError):
        return None
    date_only = re.fullmatch(r"\d{4}-\d{2}-\d{2}", last_timestamp) is not None
    return [
        _format_timestamp(timestamp.to_pydatetime(), date_only=date_only)
        for timestamp in future
    ]
