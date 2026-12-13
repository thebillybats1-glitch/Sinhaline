import { describe, expect, it, vi } from "vitest";
import { AnthropicLlmClient } from "../lib/llm/anthropic-llm.js";
import { GeminiLlmClient } from "../lib/llm/gemini-llm.js";
import { buildTranslateAndSuggestPrompts } from "../lib/llm/prompts.js";
import {
  extractJsonPayload,
  resolveLlmClient,
  stripJsonCodeFences,
  toSinhala,
  translateAndSuggest
} from "../lib/llm/service.js";
import { GeminiFlashAudioAdapter } from "../lib/stt/gemini.js";
import { LlmError } from "../lib/llm/types.js";

describe("LLM prompt builder & helpers", () => {
  it("escapes XML special characters inside untrusted transcript and history", () => {
    const { userPrompt } = buildTranslateAndSuggestPrompts({
      sinhalaText: "මට <script> & 'bus' එක ඕනෙ",
      conversationNote: "Landlord <test>",
      history: [
        {
          speaker: "me",
          sinhalaText: "හරි",
          englishText: "Okay"
        }
      ]
    });

    expect(userPrompt).toContain("&lt;script&gt; &amp; &apos;bus&apos;");
    expect(userPrompt).toContain("&lt;test&gt;");
    expect(userPrompt).toContain("<history>");
    expect(userPrompt).toContain("<transcript>");
  });

  it("instructs translator to preserve separated [SI] and [EN] overlapping speech", () => {
    const { systemPrompt } = buildTranslateAndSuggestPrompts({
      sinhalaText: "[SI] රුපියල් පන්සීයයි\n[EN] Wait, is that with the meter?",
      history: []
    });
    expect(systemPrompt).toContain("OVERLAPPING SPEECH");
    expect(systemPrompt).toContain("[SI]");
    expect(systemPrompt).toContain("[EN]");
  });

  it("strips markdown JSON code fences cleanly and extracts JSON surrounded by prose", () => {
    expect(stripJsonCodeFences("```json\n{\"a\":1}\n```")).toBe("{\"a\":1}");
    expect(
      extractJsonPayload(
        "Sure! Here is the translation:\n```json\n{\"englishText\":\"Hello\"}\n```\nHope that helps."
      )
    ).toBe('{"englishText":"Hello"}');
    expect(
      extractJsonPayload(
        'Here is your JSON: {"englishText":"Hi {friend}","nested":{"ok":true}} Let me know!'
      )
    ).toBe('{"englishText":"Hi {friend}","nested":{"ok":true}}');
  });
});

describe("translateAndSuggest and toSinhala", () => {
  it("retries once when the model returns malformed JSON and succeeds on valid Zod output", async () => {
    let calls = 0;
    const mockClient = {
      provider: "gemini" as const,
      model: "gemini-3.5-flash-lite",
      generateJson: vi.fn(async () => {
        calls++;
        if (calls === 1) {
          return "not valid json {";
        }
        return JSON.stringify({
          englishText: "I missed the bus so I'll be late.",
          isUncertain: false,
          suggestedReplies: [
            {
              english: "No problem, take your time.",
              sinhala: "ප්‍රශ්නයක් නෑ, හිමින් එන්න.",
              singlish: "prashnayak nae, himin enna",
              tone: "polite"
            },
            {
              english: "Okay, let me know when you arrive.",
              sinhala: "හරි, ආවම කියන්න.",
              singlish: "hari, aawama kiyanna",
              tone: "casual"
            }
          ]
        });
      })
    };

    const res = await translateAndSuggest(mockClient, {
      sinhalaText: "මගේ bus එක miss වුණා",
      history: []
    });

    expect(calls).toBe(2);
    expect(res.englishText).toBe("I missed the bus so I'll be late.");
    expect(res.suggestedReplies).toHaveLength(2);
  });

  it("throws VALIDATION_ERROR if both attempts fail schema validation", async () => {
    const badClient = {
      provider: "gemini" as const,
      model: "gemini-3.5-flash-lite",
      generateJson: vi.fn(async () => JSON.stringify({ englishText: "Only 1 field" }))
    };

    await expect(
      translateAndSuggest(badClient, {
        sinhalaText: "හරි",
        history: []
      })
    ).rejects.toMatchObject({
      name: "LlmError",
      code: "VALIDATION_ERROR"
    });
    expect(badClient.generateJson).toHaveBeenCalledTimes(2);
  });

  it("validates toSinhala output and preserves requested register", async () => {
    const okClient = {
      provider: "anthropic" as const,
      model: "claude-sonnet-5-5",
      generateJson: vi.fn(async () =>
        JSON.stringify({
          sinhalaText: "මට පොඩ්ඩක් වතුර එකක් දෙන්න පුළුවන්ද?",
          singlishText: "mata poddak wathura ekak denna puluwanda?",
          register: "polite"
        })
      )
    };

    const res = await toSinhala(okClient, {
      englishText: "Could you give me some water?",
      register: "polite",
      history: []
    });

    expect(res.register).toBe("polite");
    expect(res.sinhalaText).toContain("වතුර");
  });
});

describe("GeminiLlmClient and AnthropicLlmClient", () => {
  it("rotates keys and retries HTTP 503 on GeminiLlmClient", async () => {
    const usedKeys: string[] = [];
    const mockFetch = vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      const headers = init?.headers as Record<string, string>;
      usedKeys.push(headers["x-goog-api-key"] ?? "");
      if (usedKeys.length === 1) {
        return new Response("High demand", { status: 503 });
      }
      return new Response(
        JSON.stringify({
          candidates: [
            {
              content: {
                parts: [
                  { thought: true, text: "hidden thinking" },
                  { text: '{"sinhalaText":"හරි","singlishText":"hari","register":"casual"}' }
                ]
              }
            }
          ]
        }),
        { status: 200 }
      );
    });

    const client = new GeminiLlmClient({
      apiKeys: ["AQ.k1", "AQ.k2"],
      retryDelayMs: 0,
      fetchFn: mockFetch
    });

    const raw = await client.generateJson("sys", "user");
    expect(usedKeys).toEqual(["AQ.k1", "AQ.k2"]);
    expect(raw).toBe('{"sinhalaText":"හරි","singlishText":"hari","register":"casual"}');
  });

  it("does not redundantly retry a single Gemini key on AUTH_ERROR and applies exponential backoff on RATE_LIMIT", async () => {
    // 1. Single-key AUTH_ERROR on GeminiLlmClient: should fail immediately after 1 call
    const authFetch = vi.fn(async () => new Response("Invalid API key", { status: 401 }));
    const llmSingle = new GeminiLlmClient({
      apiKeys: ["AQ.only-key"],
      retryDelayMs: 5,
      fetchFn: authFetch
    });
    await expect(llmSingle.generateJson("sys", "user")).rejects.toMatchObject({
      code: "AUTH_ERROR"
    });
    expect(authFetch).toHaveBeenCalledTimes(1);

    // 2. Single-key AUTH_ERROR on GeminiFlashAudioAdapter: should fail immediately after 1 call
    const sttAuthFetch = vi.fn(async () => new Response("Forbidden", { status: 403 }));
    const sttSingle = new GeminiFlashAudioAdapter({
      apiKeys: ["AQ.only-key"],
      retryDelayMs: 5,
      fetchFn: sttAuthFetch
    });
    await expect(
      sttSingle.transcribe(new Uint8Array([1, 2, 3]), "audio/webm")
    ).rejects.toMatchObject({
      code: "AUTH_ERROR"
    });
    expect(sttAuthFetch).toHaveBeenCalledTimes(1);

    // 3. Single-key RATE_LIMIT backoff on GeminiLlmClient and GeminiFlashAudioAdapter
    const delays: number[] = [];
    const realSetTimeout = globalThis.setTimeout;
    const timeoutSpy = vi
      .spyOn(globalThis, "setTimeout")
      .mockImplementation(((fn: (...args: unknown[]) => void, ms?: number, ...args: unknown[]) => {
        if (typeof ms === "number" && ms > 0) {
          delays.push(ms);
        }
        return realSetTimeout(fn, 0, ...args);
      }) as typeof setTimeout);

    try {
      const rateLimitLlmFetch = vi.fn(async () => new Response("Too many requests", { status: 429 }));
      const rateLlm = new GeminiLlmClient({
        apiKeys: ["AQ.only-key"],
        retryDelayMs: 100,
        fetchFn: rateLimitLlmFetch
      });
      await expect(rateLlm.generateJson("sys", "user")).rejects.toMatchObject({
        code: "RATE_LIMIT"
      });
      expect(rateLimitLlmFetch).toHaveBeenCalledTimes(3);
      expect(delays).toEqual([100, 200]);

      delays.length = 0;
      const rateLimitSttFetch = vi.fn(async () => new Response("Too many requests", { status: 429 }));
      const rateStt = new GeminiFlashAudioAdapter({
        apiKeys: ["AQ.only-key"],
        retryDelayMs: 50,
        fetchFn: rateLimitSttFetch
      });
      await expect(
        rateStt.transcribe(new Uint8Array([1, 2, 3]), "audio/webm")
      ).rejects.toMatchObject({
        code: "RATE_LIMIT"
      });
      expect(rateLimitSttFetch).toHaveBeenCalledTimes(3);
      expect(delays).toEqual([50, 100]);
    } finally {
      timeoutSpy.mockRestore();
    }
  });

  it("parses Anthropic messages response", async () => {
    const mockFetch = vi.fn(async () =>
      new Response(
        JSON.stringify({
          content: [{ type: "text", text: '{"ok":true}' }]
        }),
        { status: 200 }
      )
    );

    const client = new AnthropicLlmClient({
      apiKey: "sk-ant-test",
      fetchFn: mockFetch
    });
    const out = await client.generateJson("sys", "user");
    expect(out).toBe('{"ok":true}');
  });

  it("resolveLlmClient defaults to Gemini and switches to Anthropic when configured", () => {
    const gem = resolveLlmClient({ GEMINI_API_KEY: "AQ.one,AQ.two" });
    expect(gem?.provider).toBe("gemini");

    const ant = resolveLlmClient({
      GEMINI_API_KEY: "AQ.one",
      LLM_PROVIDER: "anthropic",
      ANTHROPIC_API_KEY: "sk-ant-123"
    });
    expect(ant?.provider).toBe("anthropic");
    expect(LlmError).toBeDefined();
  });
});
