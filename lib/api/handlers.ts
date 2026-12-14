import type { IncomingMessage, ServerResponse } from "node:http";
import {
  ToSinhalaRequestSchema,
  TranslateAndSuggestRequestSchema
} from "../../shared/schemas.js";
import type { HealthResponse, TranscribeResponse } from "../../shared/types.js";
import {
  LlmError,
  resolveLlmClient,
  toSinhalaValidated,
  translateAndSuggestValidated
} from "../llm/index.js";
import { SinhaSpeechHttpAdapter } from "../stt/sinhaspeech.js";
import { resolveEngines } from "../stt/registry.js";
import { SttError, type FetchLike, type LanguageHint, type SttErrorCode } from "../stt/types.js";
import {
  getClientIp,
  MAX_AUDIO_BYTES,
  MAX_JSON_BYTES,
  RateLimiter,
  verifyAccessCode
} from "./security.js";

export interface ApiDeps {
  env?: Record<string, string | undefined>;
  fetchFn?: FetchLike;
  rateLimiter?: RateLimiter;
}

const defaultRateLimiter = new RateLimiter(60, 60_000);
const defaultWarmupRateLimiter = new RateLimiter(10, 60_000);

const FALLBACK_STT_ERROR_CODES = new Set<SttErrorCode>([
  "NETWORK_ERROR",
  "SERVER_ERROR",
  "RATE_LIMIT",
  "AUTH_ERROR",
  "EMPTY_RESPONSE"
]);

function sendTranscribeError(res: ServerResponse, err: unknown): void {
  if (err instanceof SttError) {
    const status =
      err.code === "RATE_LIMIT"
        ? 429
        : err.code === "UNSUPPORTED_FORMAT"
          ? 415
          : err.code === "BAD_REQUEST"
            ? 400
            : 502;
    sendJson(res, status, { error: err.message, code: err.code });
    return;
  }
  sendJson(res, 500, {
    error: err instanceof Error ? err.message : "Unexpected transcription error."
  });
}

const DEFAULT_ALLOWED_CORS_ORIGINS = new Set([
  "https://localhost",
  "http://localhost",
  "capacitor://localhost",
  "https://sinhaline.vercel.app"
]);

const LOCALHOST_ORIGIN_RE = /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i;

export function isAllowedCorsOrigin(
  origin: string | undefined,
  env: Record<string, string | undefined> = {}
): boolean {
  if (!origin) return false;
  const trimmed = origin.trim();
  if (!trimmed) return false;
  if (DEFAULT_ALLOWED_CORS_ORIGINS.has(trimmed)) return true;
  if (LOCALHOST_ORIGIN_RE.test(trimmed)) return true;
  const extra = env.CORS_ALLOWED_ORIGINS?.split(",")
    .map((v) => v.trim())
    .filter(Boolean);
  return Boolean(extra?.includes(trimmed));
}

function applyCorsAndHandlePreflight(
  req: IncomingMessage,
  res: ServerResponse,
  env: Record<string, string | undefined>
): boolean {
  const origin = getHeaderString(req, "origin");
  if (origin && isAllowedCorsOrigin(origin, env)) {
    res.setHeader("Access-Control-Allow-Origin", origin.trim());
    res.setHeader("Vary", "Origin");
    res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.setHeader(
      "Access-Control-Allow-Headers",
      "Content-Type, X-App-Code, X-STT-Engine, X-Language-Hint"
    );
    res.setHeader("Access-Control-Max-Age", "86400");
  }

  if (req.method === "OPTIONS") {
    res.statusCode = 204;
    res.end();
    return true;
  }
  return false;
}

function sendJson(res: ServerResponse, status: number, body: unknown): void {
  const payload = JSON.stringify(body);
  res.statusCode = status;
  res.setHeader("Content-Type", "application/json; charset=utf-8");
  res.setHeader("Cache-Control", "no-store");
  res.end(payload);
}

class PayloadTooLargeError extends Error {
  constructor(maxBytes: number) {
    super(`Request body exceeds ${Math.round(maxBytes / (1024 * 1024) * 10) / 10} MB limit.`);
  }
}

async function readRawBody(
  req: IncomingMessage,
  maxBytes: number
): Promise<Uint8Array> {
  // Support frameworks/tests that pre-populate req.body
  const preBody = (req as IncomingMessage & { body?: unknown }).body;
  if (preBody instanceof Uint8Array) {
    if (preBody.byteLength > maxBytes) {
      throw new PayloadTooLargeError(maxBytes);
    }
    return preBody;
  }
  if (typeof preBody === "string") {
    const buf = Buffer.from(preBody, "utf8");
    if (buf.byteLength > maxBytes) {
      throw new PayloadTooLargeError(maxBytes);
    }
    return new Uint8Array(buf);
  }
  if (preBody && typeof preBody === "object") {
    const buf = Buffer.from(JSON.stringify(preBody), "utf8");
    if (buf.byteLength > maxBytes) {
      throw new PayloadTooLargeError(maxBytes);
    }
    return new Uint8Array(buf);
  }

  return new Promise<Uint8Array>((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    let settled = false;

    const cleanup = () => {
      req.off("data", onData);
      req.off("end", onEnd);
      req.off("error", onError);
    };

    const onData = (chunk: Buffer | string) => {
      if (settled) return;
      const buf = typeof chunk === "string" ? Buffer.from(chunk) : chunk;
      total += buf.byteLength;
      if (total > maxBytes) {
        settled = true;
        cleanup();
        if (typeof req.resume === "function") {
          req.resume();
        }
        reject(new PayloadTooLargeError(maxBytes));
        return;
      }
      chunks.push(buf);
    };

    const onEnd = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve(new Uint8Array(Buffer.concat(chunks)));
    };

    const onError = (err: Error) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };

    req.on("data", onData);
    req.on("end", onEnd);
    req.on("error", onError);
  });
}

function getRequestUrl(req: IncomingMessage): URL {
  const host = req.headers.host || "localhost";
  return new URL(req.url || "/", `http://${host}`);
}

function getHeaderString(
  req: IncomingMessage,
  name: string
): string | undefined {
  const val = req.headers[name.toLowerCase()];
  if (typeof val === "string") return val;
  if (Array.isArray(val)) return val[0];
  return undefined;
}

function enforceAccessAndRateLimit(
  req: IncomingMessage,
  res: ServerResponse,
  env: Record<string, string | undefined>,
  limiter: RateLimiter
): boolean {
  const expectedCode = env.APP_ACCESS_CODE;
  const providedCode = getHeaderString(req, "x-app-code");
  if (!verifyAccessCode(providedCode, expectedCode)) {
    sendJson(res, 401, {
      error: "Invalid or missing app access code. Check Settings."
    });
    return false;
  }

  const clientIp = getClientIp(req);
  const rate = limiter.check(clientIp);
  if (!rate.allowed) {
    res.setHeader("Retry-After", String(rate.retryAfterSec));
    sendJson(res, 429, {
      error: `Too many requests. Please wait ${rate.retryAfterSec}s and try again.`
    });
    return false;
  }

  return true;
}

export async function handleHealth(
  req: IncomingMessage,
  res: ServerResponse,
  deps: ApiDeps = {}
): Promise<void> {
  const env = deps.env ?? process.env;
  if (applyCorsAndHandlePreflight(req, res, env)) {
    return;
  }
  if (req.method && req.method !== "GET") {
    sendJson(res, 405, { error: "Method not allowed" });
    return;
  }

  const { configured } = resolveEngines(env, undefined, deps.fetchFn);
  const llm = resolveLlmClient(env, deps.fetchFn);

  const availableEngines = configured.map((e) => e.meta.id);
  const defaultEngine = availableEngines.includes("sinhaspeech-http")
    ? "sinhaspeech-http"
    : availableEngines.includes("gemini-flash-audio")
      ? "gemini-flash-audio"
      : (availableEngines[0] ?? null);

  const payload: HealthResponse = {
    ok: true,
    availableEngines,
    defaultEngine,
    llmProvider: llm?.provider ?? null,
    llmModel: llm?.model ?? null,
    accessCodeRequired: Boolean(env.APP_ACCESS_CODE?.trim())
  };

  sendJson(res, 200, payload);
}

export async function handleTranscribe(
  req: IncomingMessage,
  res: ServerResponse,
  deps: ApiDeps = {}
): Promise<void> {
  const env = deps.env ?? process.env;
  if (applyCorsAndHandlePreflight(req, res, env)) {
    return;
  }
  if (req.method !== "POST") {
    sendJson(res, 405, { error: "Method not allowed" });
    return;
  }

  const limiter = deps.rateLimiter ?? defaultRateLimiter;
  if (!enforceAccessAndRateLimit(req, res, env, limiter)) {
    return;
  }

  const url = getRequestUrl(req);
  const requestedEngine =
    url.searchParams.get("engine")?.trim() ||
    getHeaderString(req, "x-stt-engine")?.trim() ||
    undefined;
  const rawHint =
    url.searchParams.get("languageHint")?.trim() ||
    getHeaderString(req, "x-language-hint")?.trim();
  const languageHint: LanguageHint =
    rawHint === "si" ? "si" : rawHint === "si-en-live" ? "si-en-live" : "si-en";
  const mimeType = getHeaderString(req, "content-type") || "audio/webm";

  let audioBytes: Uint8Array;
  try {
    audioBytes = await readRawBody(req, MAX_AUDIO_BYTES);
  } catch (err) {
    if (err instanceof PayloadTooLargeError) {
      sendJson(res, 413, { error: err.message });
      return;
    }
    sendJson(res, 400, { error: "Failed to read audio request body." });
    return;
  }

  if (audioBytes.byteLength === 0) {
    sendJson(res, 400, { error: "Empty audio recording received." });
    return;
  }

  let configured: ReturnType<typeof resolveEngines>["configured"];
  try {
    configured = resolveEngines(
      env,
      requestedEngine ? [requestedEngine] : undefined,
      deps.fetchFn
    ).configured;
  } catch (err) {
    sendJson(res, 400, {
      error: err instanceof Error ? err.message : "Invalid STT engine."
    });
    return;
  }

  const selected =
    configured.find((e) => e.meta.id === requestedEngine) ??
    configured.find((e) => e.meta.id === "sinhaspeech-http") ??
    configured.find((e) => e.meta.id === "gemini-flash-audio") ??
    configured[0];

  if (!selected) {
    sendJson(res, 503, {
      error:
        requestedEngine
          ? `Speech engine "${requestedEngine}" is not configured on the server.`
          : "No speech recognition engine is configured on the server."
    });
    return;
  }

  try {
    const result = await selected.adapter.transcribe(audioBytes, mimeType, {
      languageHint
    });
    const responseBody: TranscribeResponse = {
      text: result.text,
      confidence: result.confidence,
      engine: selected.meta.id,
      latencyMs: result.latencyMs
    };
    sendJson(res, 200, responseBody);
  } catch (err) {
    const geminiFallback = configured.find((e) => e.meta.id === "gemini-flash-audio");
    const shouldFallback =
      !requestedEngine &&
      selected.meta.id === "sinhaspeech-http" &&
      err instanceof SttError &&
      FALLBACK_STT_ERROR_CODES.has(err.code) &&
      geminiFallback !== undefined;

    if (shouldFallback && geminiFallback) {
      console.warn(
        `[transcribe] sinhaspeech-http failed (${err.code}), falling back to gemini-flash-audio`
      );
      try {
        const fallbackResult = await geminiFallback.adapter.transcribe(audioBytes, mimeType, {
          languageHint
        });
        const responseBody: TranscribeResponse = {
          text: fallbackResult.text,
          confidence: fallbackResult.confidence,
          engine: geminiFallback.meta.id,
          latencyMs: fallbackResult.latencyMs,
          fallbackFrom: "sinhaspeech-http",
          fallbackReason: err.code
        };
        sendJson(res, 200, responseBody);
        return;
      } catch (fallbackErr) {
        sendTranscribeError(res, fallbackErr);
        return;
      }
    }

    sendTranscribeError(res, err);
  }
}

export async function handleWarmup(
  req: IncomingMessage,
  res: ServerResponse,
  deps: ApiDeps = {}
): Promise<void> {
  const env = deps.env ?? process.env;
  if (applyCorsAndHandlePreflight(req, res, env)) {
    return;
  }
  if (req.method !== "GET" && req.method !== "POST") {
    sendJson(res, 405, { error: "Method not allowed" });
    return;
  }

  const limiter = deps.rateLimiter ?? defaultWarmupRateLimiter;
  if (!enforceAccessAndRateLimit(req, res, env, limiter)) {
    return;
  }

  const { configured } = resolveEngines(env, ["sinhaspeech-http"], deps.fetchFn);
  const adapter = configured[0]?.adapter;
  if (!(adapter instanceof SinhaSpeechHttpAdapter)) {
    sendJson(res, 200, {
      ok: true,
      warmed: false,
      reason: "not-configured"
    });
    return;
  }

  const result = await adapter.warmup(AbortSignal.timeout(25_000));
  sendJson(res, 200, {
    ok: true,
    warmed: result.ok,
    latencyMs: result.latencyMs,
    ...(result.ok ? {} : { reason: "unreachable" })
  });
}

async function readJsonBody(
  req: IncomingMessage
): Promise<{ ok: true; data: unknown } | { ok: false; status: number; error: string }> {
  const preBody = (req as IncomingMessage & { body?: unknown }).body;
  if (preBody !== undefined && preBody !== null && typeof preBody === "object" && !(preBody instanceof Uint8Array)) {
    let serialized: string;
    try {
      serialized = JSON.stringify(preBody);
    } catch {
      return { ok: false, status: 400, error: "Invalid JSON request body." };
    }
    if (Buffer.byteLength(serialized, "utf8") > MAX_JSON_BYTES) {
      return {
        ok: false,
        status: 413,
        error: new PayloadTooLargeError(MAX_JSON_BYTES).message
      };
    }
    return { ok: true, data: preBody };
  }

  let raw: Uint8Array;
  try {
    raw = await readRawBody(req, MAX_JSON_BYTES);
  } catch (err) {
    if (err instanceof PayloadTooLargeError) {
      return { ok: false, status: 413, error: err.message };
    }
    return { ok: false, status: 400, error: "Failed to read JSON request body." };
  }

  try {
    const text = Buffer.from(raw).toString("utf8");
    return { ok: true, data: JSON.parse(text || "{}") };
  } catch {
    return { ok: false, status: 400, error: "Invalid JSON request body." };
  }
}

export async function handleTranslateAndSuggest(
  req: IncomingMessage,
  res: ServerResponse,
  deps: ApiDeps = {}
): Promise<void> {
  const env = deps.env ?? process.env;
  if (applyCorsAndHandlePreflight(req, res, env)) {
    return;
  }
  if (req.method !== "POST") {
    sendJson(res, 405, { error: "Method not allowed" });
    return;
  }

  const limiter = deps.rateLimiter ?? defaultRateLimiter;
  if (!enforceAccessAndRateLimit(req, res, env, limiter)) {
    return;
  }

  const bodyResult = await readJsonBody(req);
  if (!bodyResult.ok) {
    sendJson(res, bodyResult.status, { error: bodyResult.error });
    return;
  }

  const parsed = TranslateAndSuggestRequestSchema.safeParse(bodyResult.data);
  if (!parsed.success) {
    sendJson(res, 400, {
      error: parsed.error.issues.map((i) => i.message).join("; ")
    });
    return;
  }

  const llm = resolveLlmClient(env, deps.fetchFn);
  if (!llm) {
    sendJson(res, 503, {
      error: "No LLM provider configured (set GEMINI_API_KEY or ANTHROPIC_API_KEY)."
    });
    return;
  }

  try {
    const out = await translateAndSuggestValidated(llm, parsed.data);
    sendJson(res, 200, out);
  } catch (err) {
    handleLlmError(res, err);
  }
}

export async function handleToSinhala(
  req: IncomingMessage,
  res: ServerResponse,
  deps: ApiDeps = {}
): Promise<void> {
  const env = deps.env ?? process.env;
  if (applyCorsAndHandlePreflight(req, res, env)) {
    return;
  }
  if (req.method !== "POST") {
    sendJson(res, 405, { error: "Method not allowed" });
    return;
  }

  const limiter = deps.rateLimiter ?? defaultRateLimiter;
  if (!enforceAccessAndRateLimit(req, res, env, limiter)) {
    return;
  }

  const bodyResult = await readJsonBody(req);
  if (!bodyResult.ok) {
    sendJson(res, bodyResult.status, { error: bodyResult.error });
    return;
  }

  const parsed = ToSinhalaRequestSchema.safeParse(bodyResult.data);
  if (!parsed.success) {
    sendJson(res, 400, {
      error: parsed.error.issues.map((i) => i.message).join("; ")
    });
    return;
  }

  const llm = resolveLlmClient(env, deps.fetchFn);
  if (!llm) {
    sendJson(res, 503, {
      error: "No LLM provider configured (set GEMINI_API_KEY or ANTHROPIC_API_KEY)."
    });
    return;
  }

  try {
    const out = await toSinhalaValidated(llm, parsed.data);
    sendJson(res, 200, out);
  } catch (err) {
    handleLlmError(res, err);
  }
}

function handleLlmError(res: ServerResponse, err: unknown): void {
  if (err instanceof LlmError) {
    const status =
      err.code === "RATE_LIMIT"
        ? 429
        : err.code === "BAD_REQUEST"
          ? 400
          : 502;
    sendJson(res, status, { error: err.message, code: err.code });
    return;
  }
  sendJson(res, 500, {
    error: err instanceof Error ? err.message : "Unexpected translation error."
  });
}
