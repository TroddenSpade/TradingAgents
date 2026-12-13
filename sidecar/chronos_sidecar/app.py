"""FastAPI application and its dependency-light HTTP validation layer."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict
from datetime import datetime

from fastapi import FastAPI, HTTPException
from starlette.concurrency import run_in_threadpool

from . import __version__
from .config import Settings
from .pipeline import BackendError, ModelFamilyError, PipelineManager, forecast_timestamps
from .schemas import ForecastRequest, ForecastResponse, ForecastSummary, HealthResponse

logger = logging.getLogger(__name__)


def _validate_series(request: ForecastRequest, settings: Settings) -> None:
    values = request.series.values
    timestamps = request.series.timestamps
    if len(values) != len(timestamps):
        raise HTTPException(status_code=400, detail="series.values and series.timestamps must have equal length")
    if len(values) > settings.max_points:
        raise HTTPException(status_code=400, detail=f"series contains more than CHRONOS_MAX_POINTS ({settings.max_points}) points")
    if any(not math.isfinite(value) for value in values):
        raise HTTPException(status_code=400, detail="series.values must contain only finite numbers")
    if values[-1] == 0.0:
        raise HTTPException(status_code=400, detail="the final series value must be non-zero for return calculations")

    parsed: list[datetime] = []
    try:
        parsed = [datetime.fromisoformat(timestamp.replace("Z", "+00:00")) for timestamp in timestamps]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="series.timestamps must contain valid ISO 8601 timestamps") from exc
    try:
        if any(current <= previous for previous, current in zip(parsed, parsed[1:])):
            raise HTTPException(status_code=400, detail="series.timestamps must be strictly increasing")
    except TypeError as exc:
        raise HTTPException(status_code=400, detail="series.timestamps must use consistent timezone semantics") from exc


def create_app(settings: Settings | None = None, manager: PipelineManager | None = None) -> FastAPI:
    if manager is not None:
        settings = manager.settings
    settings = settings or Settings.from_env()
    manager = manager or PipelineManager(settings)

    application = FastAPI(title="Chronos Forecast Sidecar", version=__version__)
    application.state.settings = settings
    application.state.pipeline_manager = manager

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        # No model or torch import occurs here; failures are reported in-band.
        return HealthResponse(version=__version__, **manager.health())

    @application.post("/forecast", response_model=ForecastResponse)
    async def forecast(request: ForecastRequest) -> ForecastResponse:
        _validate_series(request, settings)
        model = request.model or settings.model
        try:
            outcome = await run_in_threadpool(
                manager.forecast,
                model=model,
                series_id=request.series.id,
                values=request.series.values,
                timestamps=request.series.timestamps,
                prediction_length=request.prediction_length,
                quantile_levels=request.quantile_levels,
                frequency=request.frequency,
            )
        except ModelFamilyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except BackendError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return ForecastResponse(
            model=outcome.model,
            family=outcome.family,
            device=outcome.device,
            prediction_length=outcome.prediction_length,
            quantile_levels=list(outcome.quantile_levels),
            timestamps=forecast_timestamps(
                request.series.timestamps[-1], request.frequency, request.prediction_length
            ),
            quantiles=outcome.quantiles,
            summary=ForecastSummary(**asdict(outcome.summary)),
            duration_ms=outcome.duration_ms,
            cached=outcome.cached,
        )

    return application


app = create_app()


def main() -> None:
    """Run with ``python -m chronos_sidecar.app`` from the sidecar directory."""

    import uvicorn

    settings = Settings.from_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    uvicorn.run("chronos_sidecar.app:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
