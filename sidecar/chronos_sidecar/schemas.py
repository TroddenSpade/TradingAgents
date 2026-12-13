"""Public HTTP schemas. Semantic checks that need configuration live in app.py."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class SeriesInput(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    timestamps: list[str] = Field(min_length=8, max_length=8192)
    values: list[float] = Field(min_length=8, max_length=8192)


class ForecastRequest(BaseModel):
    series: SeriesInput
    prediction_length: int = Field(default=21, ge=1, le=64)
    quantile_levels: list[float] = Field(
        default_factory=lambda: [0.1, 0.5, 0.9], min_length=2, max_length=9
    )
    model: str | None = Field(default=None, min_length=1, max_length=512)
    frequency: str | None = Field(default=None, max_length=64)

    @field_validator("quantile_levels")
    @classmethod
    def validate_quantiles(cls, levels: list[float]) -> list[float]:
        if any(not 0.0 < level < 1.0 for level in levels):
            raise ValueError("quantile_levels must be strictly between 0 and 1")
        if len(set(levels)) != len(levels):
            raise ValueError("quantile_levels must be unique")
        return levels


class HealthResponse(BaseModel):
    status: Literal["ok", "error"]
    model: str
    family: str | None
    device: str
    loaded: bool
    version: str
    error: str | None = None


class ForecastSummary(BaseModel):
    last_value: float
    last_timestamp: str
    median_final: float
    lower_final: float
    upper_final: float
    expected_return: float
    probability_up: float
    band_width: float


class ForecastResponse(BaseModel):
    model: str
    family: str
    device: str
    prediction_length: int
    quantile_levels: list[float]
    timestamps: list[str] | None
    quantiles: dict[str, list[float]]
    summary: ForecastSummary
    duration_ms: int
    cached: bool
