// Smoke check for the Chronos forecast leg, against a stub sidecar (no Python or model needed):
//   npm run build && node scripts/forecast-smoke.mjs
// Covers: settings from the environment, the forecast agent's availability rule, a forecast round
// trip through the tool, and the sidecar-down error path.

import assert from "node:assert/strict";
import { mkdtemp } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { builtinCatalog, matchTools } from "../dist/agents/catalog.js";
import { loadSettings } from "../dist/config/settings.js";
import { ChronosClient } from "../dist/data/chronos/client.js";
import { forecastTool } from "../dist/tools/forecast.js";

// 1. Settings: the environment names the sidecar and the model, over an empty config file.
const home = await mkdtemp(join(tmpdir(), "trax-forecast-smoke-"));
const settings = await loadSettings({
  TRADINGAGENTS_HOME: home,
  TRADINGAGENTS_FORECAST_URL: "http://127.0.0.1:8791",
  TRADINGAGENTS_FORECAST_MODEL: "amazon/chronos-3-mini",
});
assert.deepEqual(settings.forecast, {
  baseURL: "http://127.0.0.1:8791",
  model: "amazon/chronos-3-mini",
});
assert.equal((await loadSettings({ TRADINGAGENTS_HOME: home })).forecast, undefined);
console.log("ok: forecast settings from the environment, absent otherwise");

// 2. The forecast agent is offered only when the forecast tool is available.
const spec = builtinCatalog().agents.find((agent) => agent.name === "forecast");
assert.ok(spec, "the built-in catalog has a forecast agent");
const without = matchTools(spec.tools, ["quote", "price_history", "technicals"]);
assert.deepEqual(without.missing, ["forecast"]);
const withForecast = matchTools(spec.tools, ["quote", "price_history", "forecast", "technicals"]);
assert.deepEqual(withForecast.missing, []);
console.log("ok: forecast agent needs the forecast tool; the other agents are unaffected");

// 3. A forecast round trip: stub price history, stub sidecar, real client and tool.
const closes = Array.from({ length: 60 }, (_, i) => 100 + i * 0.5);
const history = {
  async daily() {
    return {
      source: "stub history",
      after: [],
      notes: [],
      data: {
        instrument: null,
        bars: closes.map((close, i) => ({
          date: `2026-01-${String((i % 28) + 1).padStart(2, "0")}`,
          close,
        })),
      },
    };
  },
};
const server = createServer((req, res) => {
  let body = "";
  req.on("data", (chunk) => (body += chunk));
  req.on("end", () => {
    const request = JSON.parse(body);
    assert.equal(request.series.values.length, 60);
    assert.equal(request.prediction_length, 5);
    const last = request.series.values.at(-1);
    const path = (factor) => Array.from({ length: 5 }, (_, i) => last * (1 + factor * (i + 1)));
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        model: request.model,
        family: "chronos-3",
        device: "cpu",
        prediction_length: 5,
        quantile_levels: request.quantile_levels,
        timestamps: null,
        quantiles: { 0.1: path(-0.01), 0.5: path(0.01), 0.9: path(0.03) },
        summary: {
          last_value: last,
          last_timestamp: request.series.timestamps.at(-1),
          median_final: last * 1.05,
          lower_final: last * 0.95,
          upper_final: last * 1.15,
          expected_return: 0.05,
          probability_up: 0.75,
          band_width: 0.2,
        },
        duration_ms: 1,
        cached: false,
      }),
    );
  });
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const baseURL = `http://127.0.0.1:${server.address().port}`;
const tool = forecastTool(
  history,
  new ChronosClient({ baseURL, model: "amazon/chronos-3-small" }),
  () => new Date("2026-02-01T00:00:00Z"),
);
const answer = await tool.run(
  { symbol: "AAPL", period: "1y", horizon: 5, quantile_levels: [0.1, 0.5, 0.9] },
  { signal: AbortSignal.timeout(5000) },
);
assert.equal(answer.payload.expected_return, 0.05);
assert.equal(answer.payload.probability_up, 0.75);
assert.equal(answer.payload.quantiles["0.5"].length, 5);
assert.equal(answer.payload.context.points, 60);
assert.ok(answer.provenance.source.includes("chronos-3-small"));
const rendered = tool.render(answer.payload, { id: "e1", room: 4000 });
assert.ok(rendered.some((line) => line.includes("P(ends higher) 75%")));
console.log("ok: forecast tool records a citable distribution:", answer.summary);

// 4. Sidecar down: a source failure that says how to fix it, not a made-up number.
server.close();
await assert.rejects(
  tool.run(
    { symbol: "AAPL", period: "1y", horizon: 5, quantile_levels: [0.1, 0.5, 0.9] },
    { signal: AbortSignal.timeout(5000) },
  ),
  (error) => {
    assert.equal(error.kind, "unavailable");
    assert.ok(error.message.includes("docs/forecasting.md"));
    return true;
  },
);
console.log("ok: a stopped sidecar is an unavailable source, with the setup pointer");
console.log("forecast smoke: all checks passed");
