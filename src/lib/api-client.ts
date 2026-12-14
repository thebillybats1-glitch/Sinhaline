import type {
  HealthResponse,
  HistoryTurn,
  ReplyRegister,
  ToSinhalaResponse,
  TranscribeResponse,
  TranslateAndSuggestResponse
} from "../../shared/types";
import { buildApiUrl, resolveApiBaseUrl } from "./platform";

export const DEFAULT_HEALTH_TIMEOUT_MS = 8_000;
export const DEFAULT_WARMUP_TIMEOUT_MS = 25_000;
export const DEFAULT_TRANSCRIBE_TIMEOUT_MS = 45_000;
export const DEFAULT_LIVE_TRANSCRIBE_TIMEOUT_MS = 25_000;
export const DEFAULT_TRANSLATE_TIMEOUT_MS = 20_000;
export const DEFAULT_TO_SINHALA_TIMEOUT_MS = 20_000;

export class ApiClientError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
  }
}

function createTimeoutError(): Error {
  return typeof DOMException !== "undefined"
    ? new DOMException("The operation timed out", "TimeoutError")
    : Object.assign(new Error("The operation timed out"), {
        name: "TimeoutError"
      });
}

export function createAbortError(message = "The operation was aborted"): Error {
  return typeof DOMException !== "undefined"
    ? new DOMException(message, "AbortError")
    : Object.assign(new Error(message), { name: "AbortError" });
}

export function getAbortReason(signal: AbortSignal): unknown {
  return signal.reason !== undefined ? signal.reason : createAbortError();
}

export function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw getAbortReason(signal);
  }
}

async function withTimeout<T>(
  timeoutMs: number | undefined,
  fn: (signal: AbortSignal | undefined) => Promise<T>,
  externalSignal?: AbortSignal
): Promise<T> {
  throwIfAborted(externalSignal);

  const hasTimeout =
    typeof timeoutMs === "number" &&
    Number.isFinite(timeoutMs) &&
    timeoutMs > 0;

  if (!hasTimeout) {
    return fn(externalSignal);
  }

  if (!externalSignal) {
    if (
      typeof AbortSignal !== "undefined" &&
      typeof AbortSignal.timeout === "function"
    ) {
      return fn(AbortSignal.timeout(timeoutMs));
    }
    if (typeof AbortController !== "undefined") {
      const controller = new AbortController();
      const timer = setTimeout(() => {
        controller.abort(createTimeoutError());
      }, timeoutMs);
      try {
        return await fn(controller.signal);
      } finally {
        clearTimeout(timer);
      }
    }
    return fn(undefined);
  }

  if (
    typeof AbortSignal !== "undefined" &&
    typeof AbortSignal.timeout === "function" &&
    typeof AbortSignal.any === "function"
  ) {
    const combined = AbortSignal.any([
      externalSignal,
      AbortSignal.timeout(timeoutMs)
    ]);
    return fn(combined);
  }

  if (typeof AbortController !== "undefined") {
    const controller = new AbortController();
    const onExternalAbort = () => {
      controller.abort(getAbortReason(externalSignal));
    };
    externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    if (externalSignal.aborted) {
      externalSignal.removeEventListener("abort", onExternalAbort);
      throw getAbortReason(externalSignal);
    }
    const timer = setTimeout(() => {
      controller.abort(createTimeoutError());
    }, timeoutMs);
    try {
      return await fn(controller.signal);
    } finally {
      clearTimeout(timer);
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }

  return fn(externalSignal);
}

export function isNetworkUnreachableError(err: unknown): boolean {
  if (err instanceof ApiClientError) {
    return err.status === 0 || err.status === 502 || err.status === 503 || err.status === 504;
  }
  if (err instanceof TypeError) {
    return true;
  }
  if (
    typeof err === "object" &&
    err !== null &&
    "name" in err &&
    (err.name === "AbortError" || err.name === "TimeoutError")
  ) {
    return true;
  }
  if (err instanceof Error) {
    return /network|failed to fetch|load failed|offline|timeout|timed out|abort/i.test(
      err.message
    );
  }
  return false;
}

function buildHeaders(
  accessCode?: string,
  extra?: Record<string, string>
): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  if (accessCode?.trim()) {
    headers["X-App-Code"] = accessCode.trim();
  }
  return headers;
}

async function parseError(res: Response): Promise<ApiClientError> {
  try {
    const data = (await res.json()) as { error?: string };
    return new ApiClientError(data.error || res.statusText || "Request failed", res.status);
  } catch {
    return new ApiClientError(res.statusText || `HTTP ${res.status}`, res.status);
  }
}

export async function fetchHealth(opts?: {
  apiBaseUrl?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
}): Promise<HealthResponse> {
  const baseUrl = resolveApiBaseUrl({ override: opts?.apiBaseUrl });
  return withTimeout(
    opts?.timeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS,
    async (signal) => {
      const res = await fetch(buildApiUrl("/api/health", baseUrl), { signal });
      if (!res.ok) throw await parseError(res);
      return (await res.json()) as HealthResponse;
    },
    opts?.signal
  );
}

export async function warmupStt(
  accessCode?: string,
  apiBaseUrl?: string,
  timeoutMs = DEFAULT_WARMUP_TIMEOUT_MS,
  signal?: AbortSignal
): Promise<void> {
  try {
    const baseUrl = resolveApiBaseUrl({ override: apiBaseUrl });
    await withTimeout(
      timeoutMs,
      async (reqSignal) => {
        await fetch(buildApiUrl("/api/warmup", baseUrl), {
          method: "POST",
          headers: buildHeaders(accessCode),
          signal: reqSignal
        });
      },
      signal
    );
  } catch {
    // Best-effort background warmup; ignore network or offline errors
  }
}

export async function transcribeAudio(params: {
  blob: Blob;
  mimeType: string;
  engine?: string;
  languageHint?: "si" | "si-en" | "si-en-live";
  accessCode?: string;
  apiBaseUrl?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
}): Promise<TranscribeResponse> {
  const query = new URLSearchParams();
  if (params.engine) query.set("engine", params.engine);
  query.set("languageHint", params.languageHint ?? "si-en");

  const baseUrl = resolveApiBaseUrl({ override: params.apiBaseUrl });
  const defaultTimeout =
    params.languageHint === "si-en-live"
      ? DEFAULT_LIVE_TRANSCRIBE_TIMEOUT_MS
      : DEFAULT_TRANSCRIBE_TIMEOUT_MS;

  return withTimeout(
    params.timeoutMs ?? defaultTimeout,
    async (signal) => {
      const res = await fetch(
        buildApiUrl(`/api/transcribe?${query.toString()}`, baseUrl),
        {
          method: "POST",
          headers: buildHeaders(params.accessCode, {
            "Content-Type": params.mimeType || "audio/webm"
          }),
          body: params.blob,
          signal
        }
      );
      if (!res.ok) throw await parseError(res);
      return (await res.json()) as TranscribeResponse;
    },
    params.signal
  );
}

export async function translateAndSuggestApi(params: {
  sinhalaText: string;
  history: HistoryTurn[];
  conversationNote?: string;
  accessCode?: string;
  apiBaseUrl?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
}): Promise<TranslateAndSuggestResponse> {
  const baseUrl = resolveApiBaseUrl({ override: params.apiBaseUrl });
  return withTimeout(
    params.timeoutMs ?? DEFAULT_TRANSLATE_TIMEOUT_MS,
    async (signal) => {
      const res = await fetch(buildApiUrl("/api/translate-and-suggest", baseUrl), {
        method: "POST",
        headers: buildHeaders(params.accessCode, {
          "Content-Type": "application/json"
        }),
        body: JSON.stringify({
          sinhalaText: params.sinhalaText,
          history: params.history,
          conversationNote: params.conversationNote
        }),
        signal
      });
      if (!res.ok) throw await parseError(res);
      return (await res.json()) as TranslateAndSuggestResponse;
    },
    params.signal
  );
}

export async function toSinhalaApi(params: {
  englishText: string;
  register: ReplyRegister;
  history: HistoryTurn[];
  conversationNote?: string;
  accessCode?: string;
  apiBaseUrl?: string;
  timeoutMs?: number;
  signal?: AbortSignal;
}): Promise<ToSinhalaResponse> {
  const baseUrl = resolveApiBaseUrl({ override: params.apiBaseUrl });
  return withTimeout(
    params.timeoutMs ?? DEFAULT_TO_SINHALA_TIMEOUT_MS,
    async (signal) => {
      const res = await fetch(buildApiUrl("/api/to-sinhala", baseUrl), {
        method: "POST",
        headers: buildHeaders(params.accessCode, {
          "Content-Type": "application/json"
        }),
        body: JSON.stringify({
          englishText: params.englishText,
          register: params.register,
          history: params.history,
          conversationNote: params.conversationNote
        }),
        signal
      });
      if (!res.ok) throw await parseError(res);
      return (await res.json()) as ToSinhalaResponse;
    },
    params.signal
  );
}
