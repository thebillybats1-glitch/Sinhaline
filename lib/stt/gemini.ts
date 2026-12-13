import { geminiMimeType } from "./mime.js";
import {
  type FetchLike,
  type LanguageHint,
  type SpeechToText,
  SttError,
  type TranscribeOptions,
  type TranscribeResult
} from "./types.js";

export type GeminiEndpointMode = "ai-studio" | "vertex";

export interface GeminiAdapterConfig {
  apiKey?: string;
  apiKeys?: readonly string[];
  model?: string;
  endpoint?: GeminiEndpointMode;
  retryDelayMs?: number;
  name?: string;
  fetchFn?: FetchLike;
}

interface GeminiPart {
  text?: string;
  thought?: boolean;
}

interface GeminiResponse {
  candidates?: Array<{
    content?: {
      parts?: GeminiPart[];
    };
  }>;
  usageMetadata?: {
    promptTokenCount?: number;
    candidatesTokenCount?: number;
  };
  error?: {
    message?: string;
  };
}

export const DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite";

/**
 * Parses one or more API keys from a string separated by commas, semicolons, or newlines.
 */
export function parseApiKeys(raw?: string): string[] {
  if (!raw) return [];
  return raw
    .split(/[,;\r\n]+/)
    .map((key) => key.trim())
    .filter((key) => key.length > 0);
}

/**
 * Returns true for Vertex AI Express Mode API keys (`AQ....`).
 */
export function isVertexExpressKey(apiKey: string): boolean {
  return apiKey.startsWith("AQ.");
}

/**
 * Builds the Gemini generateContent endpoint for AI Studio (default, works for both `AIza...` and `AQ.` keys)
 * or Vertex AI Express Mode (`endpoint: "vertex"`).
 */
export function buildGeminiEndpoint(
  model: string,
  endpoint: GeminiEndpointMode = "ai-studio"
): string {
  const encodedModel = encodeURIComponent(model);
  if (endpoint === "vertex") {
    return `https://aiplatform.googleapis.com/v1/publishers/google/models/${encodedModel}:generateContent`;
  }
  return `https://generativelanguage.googleapis.com/v1beta/models/${encodedModel}:generateContent`;
}

export class GeminiFlashAudioAdapter implements SpeechToText {
  readonly id = "gemini-flash-audio" as const;
  readonly name: string;
  readonly keyCount: number;
  readonly endpoint: GeminiEndpointMode;
  private readonly model: string;
  private readonly apiKeys: string[];
  private readonly retryDelayMs: number;
  private readonly fetchFn: FetchLike;
  private nextKeyIndex = 0;

  constructor(config: GeminiAdapterConfig) {
    const keys = [
      ...(config.apiKeys ?? []).flatMap((k) => parseApiKeys(k)),
      ...parseApiKeys(config.apiKey)
    ];

    if (keys.length === 0) {
      throw new Error("GeminiFlashAudioAdapter requires at least one API key.");
    }

    this.apiKeys = keys;
    this.keyCount = keys.length;
    this.endpoint = config.endpoint ?? "ai-studio";
    this.model = config.model?.trim() || DEFAULT_GEMINI_MODEL;
    this.retryDelayMs = config.retryDelayMs ?? 1000;
    this.name =
      config.name ??
      (this.keyCount > 1
        ? `Google Gemini (${this.model}, ${this.keyCount} keys)`
        : `Google Gemini (${this.model})`);
    this.fetchFn = config.fetchFn ?? fetch;
  }

  async transcribe(
    audio: Uint8Array,
    mimeType: string,
    opts?: TranscribeOptions
  ): Promise<TranscribeResult> {
    const normalizedMime = geminiMimeType(mimeType);
    const payload = {
      contents: [
        {
          role: "user",
          parts: [
            { text: buildTranscriptionPrompt(opts?.languageHint) },
            {
              inlineData: {
                mimeType: normalizedMime,
                data: Buffer.from(audio).toString("base64")
              }
            }
          ]
        }
      ],
      generationConfig: {
        temperature: 0
      }
    };

    const bodyJson = JSON.stringify(payload);
    const startIdx = this.nextKeyIndex % this.apiKeys.length;
    this.nextKeyIndex = (startIdx + 1) % this.apiKeys.length;

    let lastError: SttError | undefined;
    const url = buildGeminiEndpoint(this.model, this.endpoint);
    const startedAt = performance.now();
    const maxAttempts = Math.max(this.apiKeys.length, 3);
    const authFailedKeyIndices = new Set<number>();
    const triedKeyIndices = new Set<number>();
    let keyCursor = startIdx;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      let keyIdx = -1;
      for (let step = 0; step < this.apiKeys.length; step++) {
        const candidateIdx = (keyCursor + step) % this.apiKeys.length;
        if (!authFailedKeyIndices.has(candidateIdx)) {
          keyIdx = candidateIdx;
          keyCursor = (candidateIdx + 1) % this.apiKeys.length;
          break;
        }
      }
      if (keyIdx === -1) {
        break;
      }
      triedKeyIndices.add(keyIdx);
      const apiKey = this.apiKeys[keyIdx]!;

      let response: Response;
      try {
        response = await this.fetchFn(url, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "x-goog-api-key": apiKey
          },
          body: bodyJson,
          signal: opts?.signal ?? AbortSignal.timeout(45_000)
        });
      } catch (error) {
        throw new SttError(
          `Gemini network error (${this.model}): ${error instanceof Error ? error.message : String(error)}`,
          {
            code: "NETWORK_ERROR",
            engineId: this.id,
            cause: error
          }
        );
      }

      const latencyMs = Math.round(performance.now() - startedAt);

      if (!response.ok) {
        const detail = sanitizeErrorDetail(
          await readGeminiError(response),
          this.apiKeys
        );
        const sttError = mapGeminiHttpError(response.status, detail);
        const isTransientServer =
          sttError.code === "SERVER_ERROR" &&
          (response.status === 500 ||
            response.status === 502 ||
            response.status === 503 ||
            response.status === 504);

        if (sttError.code === "AUTH_ERROR") {
          authFailedKeyIndices.add(keyIdx);
          if (attempt < maxAttempts - 1 && triedKeyIndices.size < this.apiKeys.length) {
            lastError = sttError;
            continue;
          }
          throw sttError;
        }

        if (attempt < maxAttempts - 1 && (sttError.code === "RATE_LIMIT" || isTransientServer)) {
          lastError = sttError;
          if (this.retryDelayMs > 0) {
            const backoffMs =
              sttError.code === "RATE_LIMIT"
                ? this.retryDelayMs * 2 ** attempt
                : this.retryDelayMs * (attempt + 1);
            await delayMs(backoffMs);
          }
          continue;
        }
        throw sttError;
      }

      let data: GeminiResponse;
      try {
        data = (await response.json()) as GeminiResponse;
      } catch (error) {
        throw new SttError("Gemini returned invalid JSON response", {
          code: "SERVER_ERROR",
          engineId: this.id,
          status: response.status,
          cause: error
        });
      }

      const parts = data.candidates?.[0]?.content?.parts ?? [];
      const text = parts
        .filter((part) => part.thought !== true && typeof part.text === "string")
        .map((part) => part.text ?? "")
        .join("")
        .trim();

      return {
        text,
        latencyMs,
        inputTokens: data.usageMetadata?.promptTokenCount,
        outputTokens: data.usageMetadata?.candidatesTokenCount
      };
    }

    throw (
      lastError ??
      new SttError("Gemini request failed across all configured API keys", {
        code: "RATE_LIMIT",
        engineId: this.id
      })
    );
  }
}

function buildTranscriptionPrompt(languageHint?: LanguageHint): string {
  if (languageHint === "si-en-live") {
    return [
      "Transcribe the attached live conversation audio clip verbatim.",
      "This audio comes from a hands-free room/street microphone where English and Sinhala (or Singlish) speakers may alternate rapidly or talk over each other (overlapping speech).",
      "Rules:",
      "- Separate overlapping or alternating Sinhala/Singlish speech and English speech onto separate lines using [SI] and [EN] tags whenever both appear in the same clip:",
      "  [SI] <verbatim Sinhala/Singlish speech in Sinhala Unicode script + natural English loanwords>",
      "  [EN] <verbatim English speaker speech in English>",
      "- If only a single Sinhala or Singlish speaker is talking (including everyday English loanwords inside a Sinhala sentence), output that verbatim transcript cleanly without extra tags.",
      "- If only pure English speech is present, prefix it with [EN] on a single line.",
      "- CRITICAL: Use ONLY Sinhala Unicode script (සිංහල, U+0D80–U+0DFF) and English Latin letters (A–Z). NEVER output Telugu, Kannada, Tamil, Malayalam, or Devanagari/Hindi characters, even if the clip is short or noisy.",
      "- Do NOT translate Sinhala into English.",
      "- Do NOT add explanations, commentary, markdown, quotes, or timestamps.",
      "- Output ONLY the verbatim transcript text. If the audio is silent, background noise, or completely unintelligible, return an empty string."
    ].join("\n");
  }

  const modeNote =
    languageHint === "si-en"
      ? "The speaker is using spoken Sinhala mixed with English loanwords (Singlish)."
      : "The speaker is speaking Sinhala (possibly with occasional everyday English loanwords).";

  return [
    "Transcribe the attached audio verbatim.",
    modeNote,
    "Rules:",
    "- Write Sinhala words in Sinhala Unicode script.",
    "- Write English loanwords naturally in English letters (or Sinhala script only if clearly spoken in Sinhala phonology).",
    "- CRITICAL: Use ONLY Sinhala Unicode script (සිංහල, U+0D80–U+0DFF) and English Latin letters (A–Z) for English loanwords. NEVER output Telugu, Kannada, Tamil, Malayalam, or Devanagari/Hindi characters, even if the clip is very short or unclear.",
    "- Do NOT translate into English.",
    "- Do NOT add explanations, commentary, markdown, quotes, speaker labels, or timestamps.",
    "- Output ONLY the verbatim transcript text. If the audio is silent or completely unintelligible, return an empty string."
  ].join("\n");
}

function delayMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function sanitizeErrorDetail(
  detail: string,
  apiKeys: readonly string[]
): string {
  let sanitized = detail;
  for (const key of apiKeys) {
    if (key && sanitized.includes(key)) {
      sanitized = sanitized.split(key).join("[REDACTED_KEY]");
    }
  }
  return sanitized;
}

async function readGeminiError(response: Response): Promise<string> {
  try {
    const raw = await response.text();
    if (!raw) return response.statusText || `HTTP ${response.status}`;
    try {
      const parsed = JSON.parse(raw) as GeminiResponse;
      return parsed.error?.message || raw;
    } catch {
      return raw;
    }
  } catch {
    return response.statusText || `HTTP ${response.status}`;
  }
}

function mapGeminiHttpError(status: number, detail: string): SttError {
  if (status === 401 || status === 403) {
    return new SttError(`Gemini auth error (${status}): ${detail}`, {
      code: "AUTH_ERROR",
      engineId: "gemini-flash-audio",
      status
    });
  }
  if (status === 429) {
    return new SttError(`Gemini rate limit (${status}): ${detail}`, {
      code: "RATE_LIMIT",
      engineId: "gemini-flash-audio",
      status
    });
  }
  if (status === 415 || (status === 400 && /mime|unsupported|audio|format|codec/i.test(detail))) {
    return new SttError(`Gemini unsupported audio format (${status}): ${detail}`, {
      code: "UNSUPPORTED_FORMAT",
      engineId: "gemini-flash-audio",
      status
    });
  }
  if (status >= 400 && status < 500) {
    return new SttError(`Gemini bad request (${status}): ${detail}`, {
      code: "BAD_REQUEST",
      engineId: "gemini-flash-audio",
      status
    });
  }
  return new SttError(`Gemini server error (${status}): ${detail}`, {
    code: "SERVER_ERROR",
    engineId: "gemini-flash-audio",
    status
  });
}
