"""Environment-based configuration with no heavy dependencies."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int_env(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings. Model loading remains lazy even when settings are read."""

    model: str = "amazon/chronos-3-small"
    family: str | None = None
    device: str = "auto"
    context_length: int = 512
    host: str = "127.0.0.1"
    port: int = 8791
    cache_size: int = 128
    max_points: int = 8192

    @classmethod
    def from_env(cls) -> "Settings":
        device = os.getenv("CHRONOS_DEVICE", "auto").strip().lower() or "auto"
        if device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("CHRONOS_DEVICE must be one of: auto, cpu, cuda, mps")

        model = os.getenv("CHRONOS_MODEL", "amazon/chronos-3-small").strip()
        if not model:
            raise ValueError("CHRONOS_MODEL must not be empty")
        family = os.getenv("CHRONOS_FAMILY", "").strip().lower() or None

        return cls(
            model=model,
            family=family,
            device=device,
            context_length=_int_env("CHRONOS_CONTEXT_LENGTH", 512, minimum=1, maximum=32768),
            host=os.getenv("CHRONOS_HOST", "127.0.0.1").strip() or "127.0.0.1",
            port=_int_env("CHRONOS_PORT", 8791, minimum=1, maximum=65535),
            cache_size=_int_env("CHRONOS_CACHE_SIZE", 128, minimum=0, maximum=100000),
            max_points=_int_env("CHRONOS_MAX_POINTS", 8192, minimum=8, maximum=8192),
        )
