import {
  buildGeminiEndpoint,
  DEFAULT_GEMINI_MODEL,
  type GeminiEndpointMode,
  parseApiKeys
} from "../stt/gemini.js";
import type { FetchLike } from "../stt/types.js";
import { LlmError, type LlmClient } from "./types.js";

export interface GeminiLlmConfig {
  apiKey?: string;
  apiKeys?: readonly string[];
  model?: string;
  endpoint?: GeminiEndpointMode;
  retryDelayMs?: number;
  fetchFn?: FetchLike;
}

interface GeminiResponse {
  candidates?: Array<{
    content?: {
      parts?: Array<{
        text?: string;
        thought?: boolean;
      }>;
    };
  }>;
  error?: {
    message?: string;
  };
}

export class GeminiLlmClient implements LlmClient {
  readonly provider = "gemini" as const;
  readonly model: string;
  readonly endpoint: GeminiEndpointMode;
  private readonly apiKeys: string[];
  private readonly retryDelayMs: number;
  private readonly fetchFn: FetchLike;
  private nextKeyIndex = 0;

  constructor(config: GeminiLlmConfig) {
    const keys = [
      ...(config.apiKeys ?? []).flatMap((k) => parseApiKeys(k)),
      ...parseApiKeys(config.apiKey)
    ];
    if (keys.length === 0) {
      throw new Error("GeminiLlmClient requires at least one API key.");
    }
    this.apiKeys = keys;
    this.model = config.model?.trim() || DEFAULT_GEMINI_MODEL;
    this.endpoint = config.endpoint ?? "ai-studio";
    this.retryDelayMs = config.retryDelayMs ?? 1000;
    this.fetchFn = config.fetchFn ?? fetch;
  }

  async generateJson(systemPrompt: string, userPrompt: string): Promise<string> {
    const url = buildGeminiEndpoint(this.model, this.endpoint);
    const bodyJson = JSON.stringify({
      systemInstruction: {
        parts: [{ text: systemPrompt }]
      },
      contents: [
        {
          role: "user",
          parts: [{ text: userPrompt }]
        }
      ],
      generationConfig: {
        temperature: 0.2,
        responseMimeType: "application/json"
      }
    });

    const startIdx = this.nextKeyIndex % this.apiKeys.length;
    this.nextKeyIndex = (startIdx + 1) % this.apiKeys.length;
    const maxAttempts = Math.max(this.apiKeys.length, 3);
    const authFailedKeyIndices = new Set<number>();
    const triedKeyIndices = new Set<number>();
    let keyCursor = startIdx;

    let lastError: LlmError | undefined;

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
          signal: AbortSignal.timeout(45_000)
        });
      } catch (error) {
        throw new LlmError(
          `Gemini LLM network error (${this.model}): ${error instanceof Error ? error.message : String(error)}`,
          {
            code: "NETWORK_ERROR",
            provider: this.provider,
            cause: error
          }
        );
      }

      if (!response.ok) {
        const detail = sanitizeKeys(await readGeminiError(response), this.apiKeys);
        const llmError = mapGeminiHttpError(response.status, detail);
        const isTransientServer =
          llmError.code === "SERVER_ERROR" &&
          (response.status === 500 ||
            response.status === 502 ||
            response.status === 503 ||
            response.status === 504);

        if (llmError.code === "AUTH_ERROR") {
          authFailedKeyIndices.add(keyIdx);
          if (attempt < maxAttempts - 1 && triedKeyIndices.size < this.apiKeys.length) {
            lastError = llmError;
            continue;
          }
          throw llmError;
        }

        if (attempt < maxAttempts - 1 && (llmError.code === "RATE_LIMIT" || isTransientServer)) {
          lastError = llmError;
          if (this.retryDelayMs > 0) {
            const backoffMs =
              llmError.code === "RATE_LIMIT"
                ? this.retryDelayMs * 2 ** attempt
                : this.retryDelayMs * (attempt + 1);
            await sleep(backoffMs);
          }
          continue;
        }
        throw llmError;
      }

      let data: GeminiResponse;
      try {
        data = (await response.json()) as GeminiResponse;
      } catch (error) {
        throw new LlmError("Gemini LLM returned invalid JSON envelope", {
          code: "SERVER_ERROR",
          provider: this.provider,
          status: response.status,
          cause: error
        });
      }

      const parts = data.candidates?.[0]?.content?.parts ?? [];
      return parts
        .filter((part) => part.thought !== true && typeof part.text === "string")
        .map((part) => part.text ?? "")
        .join("")
        .trim();
    }

    throw (
      lastError ??
      new LlmError("Gemini LLM failed across all configured keys", {
        code: "RATE_LIMIT",
        provider: this.provider
      })
    );
  }
}

function sanitizeKeys(detail: string, keys: readonly string[]): string {
  let out = detail;
  for (const key of keys) {
    if (key && out.includes(key)) {
      out = out.split(key).join("[REDACTED_KEY]");
    }
  }
  return out;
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

function mapGeminiHttpError(status: number, detail: string): LlmError {
  if (status === 401 || status === 403) {
    return new LlmError(`Gemini auth error (${status}): ${detail}`, {
      code: "AUTH_ERROR",
      provider: "gemini",
      status
    });
  }
  if (status === 429) {
    return new LlmError(`Gemini rate limit (${status}): ${detail}`, {
      code: "RATE_LIMIT",
      provider: "gemini",
      status
    });
  }
  if (status >= 400 && status < 500) {
    return new LlmError(`Gemini bad request (${status}): ${detail}`, {
      code: "BAD_REQUEST",
      provider: "gemini",
      status
    });
  }
  return new LlmError(`Gemini server error (${status}): ${detail}`, {
    code: "SERVER_ERROR",
    provider: "gemini",
    status
  });
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
