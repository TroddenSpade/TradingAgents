// Copyright 2026 Tauric Research
// SPDX-License-Identifier: Apache-2.0
/**
 * A probabilistic price forecast from a pretrained Chronos model, served by the local sidecar:
 * quantile bands over the coming sessions from daily closes, with the median path, the estimated
 * chance of ending higher and the band width. This is the statistical leg of a view, weighed beside
 * the measured indicators (technicals, returns_risk); it reads no news and no fundamentals.
 */

import { z } from "zod";
import { type Clock, dayOf, withWeekday } from "../contracts/index.js";
import type { PriceHistory } from "../data/capabilities.js";
import type { ChronosClient } from "../data/chronos/client.js";
import { DataError } from "../data/errors.js";
import { windowOf } from "./price-history.js";
import { referenceTo } from "./references.js";
import { defineTool } from "./tool.js";
import { instrument, instrumentLine, sourceOf } from "./tool-text.js";

/** How much history the model reads: enough for regime and seasonality, bounded for CPU inference. */
const PERIODS = ["3mo", "6mo", "1y", "2y"] as const;
/** Fewer bars than this cannot support a forecast; say so instead of forecasting noise. */
const MIN_BARS = 32;

const OUT = z.object({
  symbol: z.string(),
  instrument: z.string(),
  currency: z.string().nullable(),
  /** The closes the forecast was made from, and where they came from. */
  context: z.object({
    period: z.string(),
    points: z.number().int(),
    from: z.string(),
    through: z.string(),
    source: z.string(),
  }),
  model: z.string(),
  family: z.string(),
  device: z.string(),
  interval: z.literal("daily"),
  horizon: z.number().int(),
  as_of: z.string(),
  last_close: z.number(),
  quantile_levels: z.array(z.number()),
  /** One date per forecast step; null when the steps cannot be dated. */
  dates: z.array(z.string()).nullable(),
  /** Per requested quantile level, the forecast path, oldest step first. */
  quantiles: z.record(z.string(), z.array(z.number())),
  median_final: z.number(),
  lower_final: z.number(),
  upper_final: z.number(),
  /** Median final value against the last close, as a fraction. */
  expected_return: z.number(),
  /** Estimated chance the final value exceeds the last close, interpolated from the quantiles. */
  probability_up: z.number(),
  /** (upper_final - lower_final) / last_close: how little the model claims to know. */
  band_width: z.number(),
  cached: z.boolean(),
  notes: z.array(z.string()),
});

function percent(value: number): string {
  return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)}%`;
}

export function forecastTool(history: PriceHistory, chronos: ChronosClient, clock: Clock) {
  return defineTool({
    name: "forecast",
    description:
      "Probabilistic price forecast from a pretrained Chronos time-series model (zero-shot, from daily closes " +
      "only): quantile bands for the coming sessions, the median path, the estimated probability the price ends " +
      "higher, and the band width. A statistical leg to weigh beside technicals and returns_risk, and beside the " +
      "other agents' evidence; it is not a price target and it reads no news or fundamentals. Wide bands mean low " +
      `confidence. Paths are referenced as ${referenceTo("e7", "quantiles")}.`,
    kind: "data",
    parallelSafe: true,
    input: z.object({
      symbol: instrument,
      period: z.enum(PERIODS).default("1y").describe("How much daily history the model reads"),
      horizon: z
        .number()
        .int()
        .min(1)
        .max(64)
        .default(21)
        .describe("Forecast length in daily sessions (21 is about a trading month)"),
      quantile_levels: z
        .array(z.number().gt(0).lt(1))
        .min(2)
        .max(5)
        .default([0.1, 0.5, 0.9])
        .describe("The quantile levels to forecast; the median is added when missing"),
      model: z
        .string()
        .min(1)
        .max(120)
        .optional()
        .describe("A Chronos model override, such as amazon/chronos-3-mini; the configured model otherwise"),
    }),
    output: OUT,
    async run({ symbol, period, horizon, quantile_levels, model }, { signal }) {
      const to = dayOf(clock());
      const answer = await history.daily(symbol, windowOf(period, to), { signal });
      const bars = answer.data.bars.filter((bar) => typeof bar.close === "number" && bar.close > 0);
      const through = bars.at(-1)?.date;
      if (bars.length < MIN_BARS || !through) {
        throw new DataError(
          "no_data",
          `${symbol}: ${bars.length} usable daily closes in this window; a forecast needs at least ${MIN_BARS}.`,
          { source: sourceOf(answer) },
        );
      }
      const result = await chronos.forecast(
        {
          series: {
            id: symbol,
            timestamps: bars.map((bar) => bar.date),
            values: bars.map((bar) => bar.close as number),
          },
          prediction_length: horizon,
          quantile_levels,
          frequency: "B",
          ...(model ? { model } : {}),
        },
        { signal },
      );
      const notes = [
        "A zero-shot statistical forecast from these closes alone: no news, filings or macro are read.",
        "probability_up is interpolated from the forecast quantiles, an estimate, not a measured frequency.",
        "Bands widen with the horizon; a forecast is a distribution, not a promise or a target.",
      ];
      return {
        payload: {
          symbol,
          instrument: instrumentLine(answer.data.instrument),
          currency: answer.data.instrument?.currency ?? null,
          context: {
            period,
            points: bars.length,
            from: bars[0]?.date ?? through,
            through,
            source: sourceOf(answer),
          },
          model: result.model,
          family: result.family,
          device: result.device,
          interval: "daily" as const,
          horizon: result.prediction_length,
          as_of: through,
          last_close: result.summary.last_value,
          quantile_levels: result.quantile_levels,
          dates: result.timestamps,
          quantiles: result.quantiles,
          median_final: result.summary.median_final,
          lower_final: result.summary.lower_final,
          upper_final: result.summary.upper_final,
          expected_return: result.summary.expected_return,
          probability_up: result.summary.probability_up,
          band_width: result.summary.band_width,
          cached: result.cached,
          notes,
        },
        provenance: {
          source: `Chronos ${result.model} (${result.family})`,
          subject: symbol,
          as_of: through,
          notes: [`closes: ${sourceOf(answer)}`, ...notes],
        },
        summary: `${symbol} ${horizon}d forecast ${percent(result.summary.expected_return)} median, P(up) ${Math.round(
          result.summary.probability_up * 100,
        )}%`,
      };
    },
    render(payload, { id }) {
      const {
        symbol,
        model,
        horizon,
        as_of,
        last_close,
        context,
        quantile_levels,
        quantiles,
        median_final,
        lower_final,
        upper_final,
        expected_return,
        probability_up,
        band_width,
        dates,
        notes,
      } = payload;
      const price = (value: number) =>
        value.toLocaleString("en-US", { maximumFractionDigits: Math.abs(last_close) < 10 ? 4 : 2 });
      const end = dates?.at(-1);
      const head = [
        `${symbol}: ${model} zero-shot forecast of the next ${horizon} daily sessions, from ${context.points} closes ` +
          `(${context.from} to ${withWeekday(as_of)}, last close ${price(last_close)}). A distribution, not a target.`,
        `Final step${end ? ` (${withWeekday(end)})` : ""}: median ${price(median_final)} (${percent(expected_return)} ` +
          `from the last close), band ${price(lower_final)} to ${price(upper_final)} at the outer quantiles ` +
          `(${(band_width * 100).toFixed(1)}% of the last close). Estimated P(ends higher) ${(probability_up * 100).toFixed(0)}%.`,
        ...quantile_levels.map((level) => {
          const path = quantiles[String(level)] ?? [];
          return `- q${level}: ${path.map(price).join(", ")}`;
        }),
      ];
      return [
        ...head,
        ...notes,
        ...(id
          ? [`Paths above are one value per session; reference them as ${referenceTo(id, "quantiles")}.`]
          : []),
      ];
    },
  });
}
