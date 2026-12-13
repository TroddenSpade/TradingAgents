# Chronos forecast sidecar

A localhost FastAPI service that exposes probabilistic Chronos forecasts to the TypeScript application. It supports Chronos 3, Chronos 2, Chronos-Bolt, and original Chronos-T5 checkpoints behind one fixed JSON contract.

The app and tests do **not** import `torch` or `chronos-forecasting`. Model weights and those packages are loaded lazily on the first cache-missing forecast. No external market data is fetched: only the trailing context supplied in the request is used.

## Setup

Python 3.11 or newer is required.

```bash
cd sidecar
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Needed only for real forecasts, not for the app/tests:
pip install -r requirements-forecast.txt
```

For CUDA, install the PyTorch build appropriate for the machine/CUDA version using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install `requirements-forecast.txt`.

## Run

From `sidecar/`:

```bash
uvicorn chronos_sidecar.app:app --host 127.0.0.1 --port 8791
# Or, using CHRONOS_HOST / CHRONOS_PORT:
python -m chronos_sidecar.app
```

The default checkpoint is `amazon/chronos-3-small`. The first forecast can take a long time while weights download and initialize. `/health` remains independent of model loading.

## Environment variables

| Variable                 | Default                  | Meaning                                                                                                                   |
| ------------------------ | ------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `CHRONOS_MODEL`          | `amazon/chronos-3-small` | Hugging Face model id or local checkpoint path.                                                                           |
| `CHRONOS_FAMILY`         | unset                    | Optional explicit family: `chronos-3`, `chronos-2`, `chronos-bolt`, or `chronos-t5`.                                      |
| `CHRONOS_DEVICE`         | `auto`                   | `auto` selects CUDA when available, otherwise CPU; also accepts `cpu`, `cuda`, or `mps`.                                  |
| `CHRONOS_CONTEXT_LENGTH` | `512`                    | Number of trailing observations sent to the model; range 1–32768. The checkpoint may impose a smaller internal limit.     |
| `CHRONOS_HOST`           | `127.0.0.1`              | Bind address used by `python -m chronos_sidecar.app`.                                                                     |
| `CHRONOS_PORT`           | `8791`                   | Listen port used by the module runner.                                                                                    |
| `CHRONOS_CACHE_SIZE`     | `128`                    | Forecast LRU entries; `0` disables caching. Keys include model, context hash, horizon, and normalized response quantiles. |
| `CHRONOS_MAX_POINTS`     | `8192`                   | Maximum accepted observations, configurable from 8 to 8192.                                                               |

Per-request `model` overrides are loaded independently. At most two distinct pipelines remain loaded, with least-recently-used eviction.

## Model families

| Family           | Typical model id                             | Adapter API                             |
| ---------------- | -------------------------------------------- | --------------------------------------- |
| Chronos 3        | `amazon/chronos-3-small`                     | `Chronos3Pipeline.predict_df`           |
| Chronos 2        | `amazon/chronos-2`, `amazon/chronos-2-synth` | `Chronos2Pipeline.predict_df`           |
| Chronos-Bolt     | `amazon/chronos-bolt-small`                  | `ChronosBoltPipeline.predict_quantiles` |
| Original Chronos | `amazon/chronos-t5-small`                    | `ChronosPipeline.predict_quantiles`     |

Without `CHRONOS_FAMILY`, inference looks for `chronos-3`, `chronos-2` (including `chronos-2-synth`), `chronos-bolt`, or `chronos-t5` in the id/path. An id containing bare `chronos` is treated as original Chronos-T5. For a custom local path with an ambiguous name, set `CHRONOS_FAMILY`. An unknown family is rejected with HTTP 400 before model loading.

Chronos 3 base/large checkpoints need CUDA and substantial GPU memory; do not select them for a CPU-only deployment. Other larger checkpoints also benefit significantly from a GPU. MPS support depends on the installed PyTorch/Transformers versions.

## HTTP API

### Health

```bash
curl -s http://127.0.0.1:8791/health
```

Before the first forecast, `loaded` is `false`. A model-loading failure does not break this endpoint; it returns HTTP 200 with `"status":"error"` and a safe `error` message.

### Forecast

```bash
curl -s http://127.0.0.1:8791/forecast \
  -H 'content-type: application/json' \
  -d '{
    "series": {
      "id": "XAUUSD",
      "timestamps": ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08", "2026-01-09", "2026-01-12"],
      "values": [4100.5, 4110.0, 4125.2, 4130.1, 4155.8, 4160.0, 4172.4, 4186.2]
    },
    "prediction_length": 21,
    "quantile_levels": [0.1, 0.5, 0.9],
    "model": "amazon/chronos-3-small",
    "frequency": "B"
  }'
```

The response contains `quantiles` keyed by decimal strings such as `"0.1"`, final-step summaries, `duration_ms`, and `cached`.

Contract details:

- Inputs require 8–8192 finite values and an equal number of valid, strictly increasing ISO 8601 timestamps. `prediction_length` is 1–64. Quantiles are 2–9 unique levels strictly between 0 and 1.
- The median (`0.5`) is automatically added when absent. `quantile_levels` and `quantiles` contain only requested levels plus that median, sorted by level—not the dense internal grid.
- `lower_final` and `upper_final` are the final-step values at the lowest and highest response quantiles. `expected_return = median_final / last_value - 1`; `band_width = (upper_final - lower_final) / last_value`. Consequently, the final observed value must be non-zero.
- `probability_up` is an **estimate** of `P(final_value > last_value)`. The service requests an internal 0.02–0.98 quantile grid, linearly interpolates the final-step quantile function at the last observation, and clamps the result to `[0, 1]`. It is not a calibrated directional-classification probability.
- A valid pandas `frequency` offset alias (`D`, `B`, `h`, `15min`, etc.) extrapolates timestamps after the final observation. If it is omitted or invalid, `timestamps` is `null`; dates are never invented. Common offsets have a small standard-library fallback, while arbitrary aliases require pandas (installed with real forecast dependencies).
- Chronos 2/3's `predict_df` API may additionally require regularly spaced timestamps. Irregular context accepted by the HTTP schema can therefore produce a backend 502 from those families; Bolt/T5 consume values directly.
- Schema violations return FastAPI's normal 422. Semantic input/family errors return 400. Dependency, loading, inference, and malformed-backend-output failures return 502. HTTP error messages intentionally omit internal filesystem paths.

## Tests

The tests use fake backends only; they neither download models nor install/import torch or Chronos.

```bash
cd sidecar
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

## Security

This service has **no authentication or authorization** and is intended for localhost IPC only. Keep the default `127.0.0.1` binding. Do not expose it directly to an untrusted network. If remote access is ever required, put it behind an authenticated, TLS-enabled proxy and apply request/resource limits. Model ids can cause Hugging Face downloads, and local model paths should be treated as trusted configuration.
