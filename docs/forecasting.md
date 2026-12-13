# Forecasting with Chronos

TradingAgents can add a **forecast leg** to its research: a probabilistic price forecast from a
pretrained [Chronos](https://github.com/amazon-science/chronos-forecasting) time-series model,
weighed beside the other agents' evidence. It is a distribution, not a price target, and the main
agent is instructed to treat it that way: agreement between the forecast and the measured indicators
supports a directional view, disagreement or wide bands hold conviction back.

The forecast leg is **off unless a sidecar is configured**. Without it nothing changes.

## How it fits

```text
tradingagents (Node)                     chronos sidecar (Python)
main agent ── run_agent ──► Forecast Evaluation
                              │  quote, price_history, technicals
                              └─ forecast ──HTTP──► POST /forecast
                                                       │  Chronos3/2/Bolt/T5 pipeline
                                                       └─ quantile paths + summary
```

- `src/tools/forecast.ts` fetches daily closes through the usual `priceHistory` capability (Tauric or
  Yahoo), sends them to the sidecar, and records the result as citable evidence with the model id,
  horizon and source window.
- `specs/agents/forecast.md` adds the **Forecast Evaluation** specialist. It is offered only when the
  sidecar is configured and a price-history source is available, exactly like the other agents'
  tool requirements.
- `src/agents/prompts.ts` tells the main agent how to weigh the leg.

## Setup

```bash
cd sidecar
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-forecast.txt
python -m chronos_sidecar.app        # serves http://127.0.0.1:8791
```

The first forecast downloads the model weights from Hugging Face (chronos-3-small is ~311 MB).
`chronos-3-tiny/mini/small` run on CPU; `chronos-3-base/large` need a CUDA GPU.

Then point TradingAgents at it, either in `~/.tauric/tradingagents/config.json`:

```json
{
  "forecast": {
    "baseURL": "http://127.0.0.1:8791",
    "model": "amazon/chronos-3-small",
    "timeoutMs": 60000
  }
}
```

or with environment variables (which override the file):

```bash
export TRADINGAGENTS_FORECAST_URL=http://127.0.0.1:8791
export TRADINGAGENTS_FORECAST_MODEL=amazon/chronos-3-small   # optional; the sidecar's default otherwise
```

## Choosing a model

Any Chronos model the sidecar can load works: the `chronos-3` family (tiny, mini, small, base, large),
`chronos-2`, `chronos-bolt-*`, and the original `chronos-t5-*`. Set it globally with
`forecast.model` / `TRADINGAGENTS_FORECAST_MODEL`, per sidecar with its own `CHRONOS_MODEL`, or for one
call through the `forecast` tool's `model` argument. See `sidecar/README.md` for the sidecar's own
settings (device, context length, cache).

## Guardrails

- The model reads **closes only**: no news, filings or macro. Its output is one leg, never the answer.
- `probability_up` is interpolated from the forecast quantiles; it is an estimate, not a measured
  hit rate. Backtest (walk-forward, no look-ahead) before trusting it for a given asset class.
- The sidecar binds `127.0.0.1` and has no authentication; do not expose it.
- Forecasts are research information, not investment advice, and TradingAgents never places trades.
