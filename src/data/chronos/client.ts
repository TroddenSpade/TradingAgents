// Copyright 2026 Tauric Research
// SPDX-License-Identifier: Apache-2.0
/**
 * The Chronos forecast sidecar: a local HTTP service (sidecar/ in this repository) that runs a
 * pretrained Chronos time-series model and answers probabilistic forecasts as JSON. The client
 * validates what it reads, so a sidecar that answers in another form is a source failure, never a
 * figure the agent can quote. No key is involved: the sidecar is meant for localhost.
 */

import { z } from "zod";
import type { DataErrorKind } from "../../contracts/index.js";
import { DataError } from "../errors.js";

/** Where the sidecar is, and which Chronos model it runs unless a call names another. */
export type ChronosConfig = {
  baseURL: string;
  /** A Hugging Face id or local path, such as amazon/chronos-3-small (the sidecar's default). */
  model?: string;
  /** One forecast's budget in milliseconds; model inference on CPU can be slow. */
  timeoutMs?: number;
};

const DEFAULT_TIMEOUT_MS = 60_000;

const SUMMARY = z.object({
  last_value: z.number(),
  last_timestamp: z.string(),
  median_final: z.number(),
  lower_final: z.number(),
  upper_final: z.number(),
  expected_return: z.number(),
  probability_up: z.number().min(0).max(1),
  band_width: z.number().nonnegative(),
});

const RESPONSE = z.object({
  model: z.string(),
  family: z.string(),
  device: z.string(),
  prediction_length: z.number().int().positive(),
  quantile_levels: z.array(z.number()),
  timestamps: z.array(z.string()).nullable(),
  quantiles: z.record(z.string(), z.array(z.number())),
  summary: SUMMARY,
  duration_ms: z.number(),
  cached: z.boolean(),
});

export type ChronosForecast = z.output<typeof RESPONSE>;

export type ChronosRequest = {
  series: { id: string; timestamps: string[]; values: number[] };
  prediction_length: number;
  quantile_levels: number[];
  /** A pandas offset alias ("B" for business days), so the sidecar can date the forecast steps. */
  frequency?: string;
  /** A per-call model override; the sidecar's configured model otherwise. */
  model?: string;
};

/** A failed forecast request, as the data layer reports source failures. */
function failure(kind: DataErrorKind, source: string, detail: string, status?: number): DataError {
  return new DataError(kind, `Chronos forecast: ${detail}`, {
    source,
    ...(status === undefined ? {} : { status }),
    ...(kind === "unavailable" ? { retry: "later" as const } : { retry: "change_request" as const }),
  });
}

export class ChronosClient {
  private readonly baseURL: string;
  private readonly model: string | undefined;
  private readonly timeoutMs: number;
  private readonly fetch: typeof globalThis.fetch;

  constructor(config: ChronosConfig & { fetch?: typeof globalThis.fetch }) {
    this.baseURL = config.baseURL.replace(/\/+$/, "");
    this.model = config.model;
    this.timeoutMs = config.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.fetch = config.fetch ?? globalThis.fetch;
  }

  /** The source name a forecast is recorded under, naming the model that produced it. */
  get source(): string {
    return `Chronos ${this.model ?? "sidecar"}`;
  }

  async forecast(request: ChronosRequest, call: { signal?: AbortSignal } = {}): Promise<ChronosForecast> {
    const model = request.model ?? this.model;
    const body = { ...request, ...(model ? { model } : {}) };
    const timeout = AbortSignal.timeout(this.timeoutMs);
    const signal = call.signal ? AbortSignal.any([call.signal, timeout]) : timeout;
    let response: Response;
    try {
      response = await this.fetch(`${this.baseURL}/forecast`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal,
      });
    } catch (error) {
      const why = error instanceof Error && error.name === "TimeoutError" ? "timed out" : "did not answer";
      throw failure(
        "unavailable",
        this.source,
        `the sidecar at ${this.baseURL} ${why}. Start it (see docs/forecasting.md) or unset the forecast settings.`,
      );
    }
    if (!response.ok) {
      const detail = await response
        .json()
        .then((body: unknown) =>
          typeof body === "object" && body !== null && "detail" in body
            ? String((body as { detail: unknown }).detail)
            : `HTTP ${response.status}`,
        )
        .catch(() => `HTTP ${response.status}`);
      // A rejected request is the caller's to change; a failed backend is a source failure.
      const kind: DataErrorKind =
        response.status === 400 || response.status === 422 ? "invalid" : "unavailable";
      throw failure(kind, this.source, detail, response.status);
    }
    const parsed = RESPONSE.safeParse(await response.json().catch(() => undefined));
    if (!parsed.success) {
      throw failure("unavailable", this.source, "the sidecar answered in a form this client does not read.");
    }
    return parsed.data;
  }
}
