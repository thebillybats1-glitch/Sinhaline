import type { z } from "zod";
import {
  ToSinhalaRequestSchema,
  ToSinhalaResponseSchema,
  TranslateAndSuggestRequestSchema,
  TranslateAndSuggestResponseSchema
} from "../../shared/schemas.js";
import type {
  ToSinhalaResponse,
  TranslateAndSuggestResponse
} from "../../shared/types.js";
import {
  DEFAULT_GEMINI_MODEL,
  type GeminiEndpointMode,
  parseApiKeys
} from "../stt/gemini.js";
import type { FetchLike } from "../stt/types.js";
import { AnthropicLlmClient, DEFAULT_ANTHROPIC_MODEL } from "./anthropic-llm.js";
import { GeminiLlmClient } from "./gemini-llm.js";
import {
  OfflineTranslationPipeline,
  type OfflineTranslateAndSuggestResult
} from "./offline/offline-translator.js";
import {
  buildToSinhalaPrompts,
  buildTranslateAndSuggestPrompts
} from "./prompts.js";
import { LlmError, type LlmClient } from "./types.js";

export function resolveLlmClient(
  env: Record<string, string | undefined>,
  fetchFn?: FetchLike
): LlmClient | null {
  const preferred = env.LLM_PROVIDER?.trim().toLowerCase();
  const geminiKeys = parseApiKeys(env.GEMINI_API_KEY);
  const anthropicKey = env.ANTHROPIC_API_KEY?.trim();

  if (preferred === "anthropic") {
    if (!anthropicKey) return null;
    return new AnthropicLlmClient({
      apiKey: anthropicKey,
      model: env.ANTHROPIC_MODEL?.trim() || DEFAULT_ANTHROPIC_MODEL,
      fetchFn
    });
  }

  if (geminiKeys.length > 0) {
    const rawEndpoint = env.GEMINI_ENDPOINT?.trim().toLowerCase();
    const endpoint: GeminiEndpointMode =
      rawEndpoint === "vertex" ? "vertex" : "ai-studio";
    const model =
      env.GEMINI_LLM_MODEL?.trim() ||
      env.GEMINI_MODEL?.trim() ||
      DEFAULT_GEMINI_MODEL;

    return new GeminiLlmClient({
      apiKeys: geminiKeys,
      model,
      endpoint,
      fetchFn
    });
  }

  if (anthropicKey) {
    return new AnthropicLlmClient({
      apiKey: anthropicKey,
      model: env.ANTHROPIC_MODEL?.trim() || DEFAULT_ANTHROPIC_MODEL,
      fetchFn
    });
  }

  return null;
}

function extractOutermostJsonObject(text: string): string | null {
  const start = text.indexOf("{");
  if (start === -1) return null;

  let depth = 0;
  let inString = false;
  let escaped = false;

  for (let i = start; i < text.length; i++) {
    const ch = text[i]!;
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }

    if (ch === '"') {
      inString = true;
    } else if (ch === "{") {
      depth++;
    } else if (ch === "}") {
      depth--;
      if (depth === 0) {
        return text.slice(start, i + 1).trim();
      }
    }
  }

  return null;
}

export function extractJsonPayload(raw: string): string {
  const trimmed = raw.trim();
  const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
  if (fenced && fenced[1]) {
    return fenced[1].trim();
  }
  const balanced = extractOutermostJsonObject(trimmed);
  return balanced ?? trimmed;
}

export function stripJsonCodeFences(raw: string): string {
  return extractJsonPayload(raw);
}

async function generateValidatedJson<T>(
  client: LlmClient,
  systemPrompt: string,
  userPrompt: string,
  schema: z.ZodType<T, z.ZodTypeDef, unknown>
): Promise<T> {
  let attemptPrompt = userPrompt;
  let lastErrorMsg = "Invalid JSON response";

  for (let attempt = 0; attempt < 2; attempt++) {
    const raw = await client.generateJson(systemPrompt, attemptPrompt);
    const cleaned = extractJsonPayload(raw);

    let parsedJson: unknown;
    try {
      parsedJson = JSON.parse(cleaned);
    } catch (err) {
      lastErrorMsg = `Malformed JSON: ${err instanceof Error ? err.message : String(err)}`;
      attemptPrompt = `${userPrompt}\n\nYour previous output was not valid JSON (${lastErrorMsg}). Return ONLY valid JSON matching the schema.`;
      continue;
    }

    const validated = schema.safeParse(parsedJson);
    if (validated.success) {
      return validated.data;
    }

    lastErrorMsg = validated.error.issues
      .map((i) => `${i.path.join(".") || "root"}: ${i.message}`)
      .join("; ");
    attemptPrompt = `${userPrompt}\n\nYour previous JSON failed schema validation (${lastErrorMsg}). Fix the fields and return ONLY valid JSON.`;
  }

  throw new LlmError(
    `LLM failed schema validation after retry: ${lastErrorMsg}`,
    {
      code: "VALIDATION_ERROR",
      provider: client.provider
    }
  );
}

export async function translateAndSuggestValidated(
  client: LlmClient,
  req: z.infer<typeof TranslateAndSuggestRequestSchema>
): Promise<TranslateAndSuggestResponse> {
  const { systemPrompt, userPrompt } = buildTranslateAndSuggestPrompts(req);
  return generateValidatedJson(
    client,
    systemPrompt,
    userPrompt,
    TranslateAndSuggestResponseSchema
  );
}

export async function translateAndSuggest(
  client: LlmClient,
  input: z.infer<typeof TranslateAndSuggestRequestSchema>
): Promise<TranslateAndSuggestResponse> {
  const req = TranslateAndSuggestRequestSchema.parse(input);
  return translateAndSuggestValidated(client, req);
}

export async function toSinhalaValidated(
  client: LlmClient,
  req: z.infer<typeof ToSinhalaRequestSchema>
): Promise<ToSinhalaResponse> {
  const { systemPrompt, userPrompt } = buildToSinhalaPrompts(req);
  const result = await generateValidatedJson(
    client,
    systemPrompt,
    userPrompt,
    ToSinhalaResponseSchema
  );
  return {
    ...result,
    register: req.register
  };
}

export async function toSinhala(
  client: LlmClient,
  input: z.infer<typeof ToSinhalaRequestSchema>
): Promise<ToSinhalaResponse> {
  const req = ToSinhalaRequestSchema.parse(input);
  return toSinhalaValidated(client, req);
}

const FALLBACK_LLM_ERROR_CODES = new Set([
  "NETWORK_ERROR",
  "SERVER_ERROR",
  "RATE_LIMIT"
]);

/**
 * Translates via the online LLM when available, automatically falling back to
 * the two-layer `OfflineTranslationPipeline` (local model -> Singlish + phrasebook)
 * if the online LLM is unconfigured or unreachable.
 */
export async function translateAndSuggestWithFallback(
  client: LlmClient | null,
  input: z.infer<typeof TranslateAndSuggestRequestSchema>,
  offlinePipeline: OfflineTranslationPipeline = new OfflineTranslationPipeline()
): Promise<
  TranslateAndSuggestResponse & {
    translationEngine?: OfflineTranslateAndSuggestResult["translationEngine"] | "online";
  }
> {
  if (!client) {
    return offlinePipeline.translateAndSuggest(input);
  }
  try {
    const online = await translateAndSuggest(client, input);
    return {
      ...online,
      translationEngine: "online"
    };
  } catch (err) {
    if (err instanceof LlmError && FALLBACK_LLM_ERROR_CODES.has(err.code)) {
      return offlinePipeline.translateAndSuggest(input);
    }
    throw err;
  }
}
