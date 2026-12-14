import { EventEmitter } from "node:events";
import type { IncomingMessage, ServerResponse } from "node:http";
import { describe, expect, it, vi } from "vitest";
import {
  handleHealth,
  handleToSinhala,
  handleTranscribe,
  handleTranslateAndSuggest,
  handleWarmup,
  isAllowedCorsOrigin
} from "../lib/api/handlers.js";
import { RateLimiter } from "../lib/api/security.js";
import {
  ToSinhalaRequestSchema,
  TranslateAndSuggestRequestSchema
} from "../shared/schemas.js";

function createMockReq(opts: {
  method: string;
  url: string;
  headers?: Record<string, string>;
  body?: Uint8Array | string | Record<string, unknown>;
}): IncomingMessage {
  const emitter = new EventEmitter() as IncomingMessage & { body?: unknown };
  emitter.method = opts.method;
  emitter.url = opts.url;
  emitter.headers = Object.fromEntries(
    Object.entries(opts.headers ?? {}).map(([k, v]) => [k.toLowerCase(), v])
  );
  emitter.socket = { remoteAddress: "127.0.0.1" } as IncomingMessage["socket"];
  if (opts.body !== undefined) {
    emitter.body = opts.body;
  }
  return emitter;
}

function createMockRes() {
  const headers = new Map<string, string>();
  let rawBody = "";

  const res = {
    statusCode: 200,
    setHeader(name: string, value: string) {
      headers.set(name.toLowerCase(), String(value));
    },
    end(chunk?: string | Buffer) {
      if (chunk) rawBody += chunk.toString();
    }
  } as unknown as ServerResponse;

  return {
    res,
    headers,
    json: () => JSON.parse(rawBody) as Record<string, unknown>
  };
}

describe("API handlers", () => {
  it("GET /api/health reports available STT engines and LLM provider", async () => {
    const req = createMockReq({ method: "GET", url: "/api/health" });
    const mock = createMockRes();

    await handleHealth(req, mock.res, {
      env: {
        GEMINI_API_KEY: "AQ.k1,AQ.k2",
        GEMINI_MODEL: "gemini-3.5-flash-lite",
        APP_ACCESS_CODE: "secret123"
      }
    });

    expect(mock.res.statusCode).toBe(200);
    expect(mock.json()).toEqual({
      ok: true,
      availableEngines: ["gemini-flash-audio"],
      defaultEngine: "gemini-flash-audio",
      llmProvider: "gemini",
      llmModel: "gemini-3.5-flash-lite",
      accessCodeRequired: true
    });
  });

  it("POST /api/transcribe enforces APP_ACCESS_CODE and 4 MB limit", async () => {
    const badAuthReq = createMockReq({
      method: "POST",
      url: "/api/transcribe",
      headers: { "content-type": "audio/webm" },
      body: new Uint8Array([1, 2, 3])
    });
    const badAuthRes = createMockRes();

    await handleTranscribe(badAuthReq, badAuthRes.res, {
      env: { GEMINI_API_KEY: "AQ.k1", APP_ACCESS_CODE: "pass123" },
      rateLimiter: new RateLimiter(60, 60_000)
    });
    expect(badAuthRes.res.statusCode).toBe(401);

    const tooBig = new Uint8Array(4 * 1024 * 1024 + 10);
    const bigReq = createMockReq({
      method: "POST",
      url: "/api/transcribe",
      headers: { "content-type": "audio/webm", "x-app-code": "pass123" },
      body: tooBig
    });
    const bigRes = createMockRes();

    await handleTranscribe(bigReq, bigRes.res, {
      env: { GEMINI_API_KEY: "AQ.k1", APP_ACCESS_CODE: "pass123" },
      rateLimiter: new RateLimiter(60, 60_000)
    });
    expect(bigRes.res.statusCode).toBe(413);
  });

  it("POST /api/transcribe succeeds with mocked Gemini fetch and enforces rate limit", async () => {
    const mockFetch = vi.fn(async () =>
      new Response(
        JSON.stringify({
          candidates: [{ content: { parts: [{ text: "ඔව් හරි" }] } }]
        }),
        { status: 200 }
      )
    );

    const limiter = new RateLimiter(1, 60_000);

    const req1 = createMockReq({
      method: "POST",
      url: "/api/transcribe?engine=gemini-flash-audio",
      headers: { "content-type": "audio/webm;codecs=opus" },
      body: new Uint8Array([10, 20, 30])
    });
    const res1 = createMockRes();

    await handleTranscribe(req1, res1.res, {
      env: { GEMINI_API_KEY: "AQ.k1" },
      fetchFn: mockFetch,
      rateLimiter: limiter
    });

    expect(res1.res.statusCode).toBe(200);
    expect(res1.json()).toMatchObject({
      text: "ඔව් හරි",
      engine: "gemini-flash-audio"
    });

    const req2 = createMockReq({
      method: "POST",
      url: "/api/transcribe",
      headers: { "content-type": "audio/webm" },
      body: new Uint8Array([10, 20, 30])
    });
    const res2 = createMockRes();

    await handleTranscribe(req2, res2.res, {
      env: { GEMINI_API_KEY: "AQ.k1" },
      fetchFn: mockFetch,
      rateLimiter: limiter
    });
    expect(res2.res.statusCode).toBe(429);
  });

  it("POST /api/translate-and-suggest and /api/to-sinhala return Zod-validated JSON", async () => {
    const translateFetch = vi.fn(async () =>
      new Response(
        JSON.stringify({
          candidates: [
            {
              content: {
                parts: [
                  {
                    text: JSON.stringify({
                      englishText: "How much to go to Kollupitiya?",
                      isUncertain: false,
                      suggestedReplies: [
                        {
                          english: "Okay, let's go.",
                          sinhala: "හරි, යමු.",
                          singlish: "hari, yamu",
                          tone: "casual"
                        },
                        {
                          english: "Can you make it 500 rupees?",
                          sinhala: "රුපියල් පන්සීයකට යන්න පුළුවන්ද?",
                          singlish: "rupiyal panseeyakata yanna puluwanda?",
                          tone: "polite"
                        }
                      ]
                    })
                  }
                ]
              }
            }
          ]
        }),
        { status: 200 }
      )
    );

    const req1 = createMockReq({
      method: "POST",
      url: "/api/translate-and-suggest",
      body: { sinhalaText: "කොල්ලුපිටියට කීයද?", history: [] }
    });
    const res1 = createMockRes();

    await handleTranslateAndSuggest(req1, res1.res, {
      env: { GEMINI_API_KEY: "AQ.k1" },
      fetchFn: translateFetch,
      rateLimiter: new RateLimiter(60, 60_000)
    });
    expect(res1.res.statusCode).toBe(200);
    expect(res1.json().englishText).toBe("How much to go to Kollupitiya?");

    const toSiFetch = vi.fn(async () =>
      new Response(
        JSON.stringify({
          candidates: [
            {
              content: {
                parts: [
                  {
                    text: JSON.stringify({
                      sinhalaText: "කරුණාකරලා මෙතනින් නවත්තන්න.",
                      singlishText: "karunaakaralaa methanin nawaththanna.",
                      register: "polite"
                    })
                  }
                ]
              }
            }
          ]
        }),
        { status: 200 }
      )
    );

    const req2 = createMockReq({
      method: "POST",
      url: "/api/to-sinhala",
      body: { englishText: "Please stop here.", register: "polite", history: [] }
    });
    const res2 = createMockRes();

    await handleToSinhala(req2, res2.res, {
      env: { GEMINI_API_KEY: "AQ.k1" },
      fetchFn: toSiFetch,
      rateLimiter: new RateLimiter(60, 60_000)
    });
    expect(res2.res.statusCode).toBe(200);
    expect(res2.json()).toEqual({
      sinhalaText: "කරුණාකරලා මෙතනින් නවත්තන්න.",
      singlishText: "karunaakaralaa methanin nawaththanna.",
      register: "polite"
    });
  });

  it("POST /api/transcribe falls back to gemini-flash-audio when sinhaspeech-http fails in auto mode", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("modal.run")) {
        return new Response("upstream error", { status: 502 });
      }
      return new Response(
        JSON.stringify({
          candidates: [{ content: { parts: [{ text: "ඔව් හරි" }] } }]
        }),
        { status: 200 }
      );
    });

    const env = {
      SINHASPEECH_API_URL: "https://x--sinhaline-stt-whisper-web.modal.run/transcribe",
      SINHASPEECH_API_TOKEN: "tok",
      GEMINI_API_KEY: "AQ.k1"
    };

    try {
      const autoReq = createMockReq({
        method: "POST",
        url: "/api/transcribe",
        headers: { "content-type": "audio/webm" },
        body: new Uint8Array([10, 20, 30])
      });
      const autoRes = createMockRes();
      await handleTranscribe(autoReq, autoRes.res, {
        env,
        fetchFn: mockFetch,
        rateLimiter: new RateLimiter(60, 60_000)
      });
      expect(autoRes.res.statusCode).toBe(200);
      expect(autoRes.json()).toMatchObject({
        text: "ඔව් හරි",
        engine: "gemini-flash-audio",
        fallbackFrom: "sinhaspeech-http",
        fallbackReason: "SERVER_ERROR"
      });

      const explicitReq = createMockReq({
        method: "POST",
        url: "/api/transcribe?engine=sinhaspeech-http",
        headers: { "content-type": "audio/webm" },
        body: new Uint8Array([10, 20, 30])
      });
      const explicitRes = createMockRes();
      await handleTranscribe(explicitReq, explicitRes.res, {
        env,
        fetchFn: mockFetch,
        rateLimiter: new RateLimiter(60, 60_000)
      });
      expect(explicitRes.res.statusCode).toBe(502);
      expect(explicitRes.json().fallbackFrom).toBeUndefined();
    } finally {
      warnSpy.mockRestore();
    }
  });

  it("GET/POST /api/warmup handles unconfigured, configured, and APP_ACCESS_CODE auth", async () => {
    const unconfReq = createMockReq({ method: "POST", url: "/api/warmup" });
    const unconfRes = createMockRes();
    await handleWarmup(unconfReq, unconfRes.res, {
      env: { GEMINI_API_KEY: "AQ.k1" },
      rateLimiter: new RateLimiter(10, 60_000)
    });
    expect(unconfRes.res.statusCode).toBe(200);
    expect(unconfRes.json()).toEqual({
      ok: true,
      warmed: false,
      reason: "not-configured"
    });

    const unauthReq = createMockReq({ method: "POST", url: "/api/warmup" });
    const unauthRes = createMockRes();
    await handleWarmup(unauthReq, unauthRes.res, {
      env: {
        APP_ACCESS_CODE: "pass123",
        SINHASPEECH_API_URL: "https://x--sinhaline-stt-whisper-web.modal.run/transcribe"
      },
      rateLimiter: new RateLimiter(10, 60_000)
    });
    expect(unauthRes.res.statusCode).toBe(401);

    const mockFetch = vi.fn(async () => new Response('{"ok":true}', { status: 200 }));
    const confReq = createMockReq({
      method: "POST",
      url: "/api/warmup",
      headers: { "x-app-code": "pass123" }
    });
    const confRes = createMockRes();
    await handleWarmup(confReq, confRes.res, {
      env: {
        APP_ACCESS_CODE: "pass123",
        SINHASPEECH_API_URL: "https://x--sinhaline-stt-whisper-web.modal.run/transcribe",
        SINHASPEECH_API_TOKEN: "modal_tok"
      },
      fetchFn: mockFetch,
      rateLimiter: new RateLimiter(10, 60_000)
    });
    expect(confRes.res.statusCode).toBe(200);
    expect(confRes.json()).toMatchObject({ ok: true, warmed: true });
    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [url, init] = mockFetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("https://x--sinhaline-stt-whisper-web.modal.run/health");
    expect((init.headers as Record<string, string>).Authorization).toBe("Bearer modal_tok");
  });

  it("handles CORS preflight and allows Capacitor and Sinhaline origins", async () => {
    expect(isAllowedCorsOrigin("https://localhost")).toBe(true);
    expect(isAllowedCorsOrigin("capacitor://localhost")).toBe(true);
    expect(isAllowedCorsOrigin("https://sinhaline.vercel.app")).toBe(true);
    expect(isAllowedCorsOrigin("http://localhost:5173")).toBe(true);
    expect(isAllowedCorsOrigin("https://evil.example.com")).toBe(false);
    expect(
      isAllowedCorsOrigin("https://custom.example.com", {
        CORS_ALLOWED_ORIGINS: "https://custom.example.com"
      })
    ).toBe(true);

    const preflightReq = createMockReq({
      method: "OPTIONS",
      url: "/api/transcribe",
      headers: { origin: "https://localhost" }
    });
    const preflightRes = createMockRes();
    await handleTranscribe(preflightReq, preflightRes.res, {
      env: { GEMINI_API_KEY: "AQ.k1" }
    });
    expect(preflightRes.res.statusCode).toBe(204);
    expect(preflightRes.headers.get("access-control-allow-origin")).toBe("https://localhost");
    expect(preflightRes.headers.get("access-control-allow-headers")).toContain("X-App-Code");

    const capReq = createMockReq({
      method: "GET",
      url: "/api/health",
      headers: { origin: "capacitor://localhost" }
    });
    const capRes = createMockRes();
    await handleHealth(capReq, capRes.res, { env: { GEMINI_API_KEY: "AQ.k1" } });
    expect(capRes.res.statusCode).toBe(200);
    expect(capRes.headers.get("access-control-allow-origin")).toBe("capacitor://localhost");

    const blockedReq = createMockReq({
      method: "GET",
      url: "/api/health",
      headers: { origin: "https://evil.example.com" }
    });
    const blockedRes = createMockRes();
    await handleHealth(blockedReq, blockedRes.res, { env: { GEMINI_API_KEY: "AQ.k1" } });
    expect(blockedRes.res.statusCode).toBe(200);
    expect(blockedRes.headers.get("access-control-allow-origin")).toBeUndefined();
  });

  it("enforces MAX_JSON_BYTES on pre-parsed req.body objects", async () => {
    const oversizedPayload = {
      sinhalaText: "a".repeat(260 * 1024),
      history: []
    };
    const req = createMockReq({
      method: "POST",
      url: "/api/translate-and-suggest",
      body: oversizedPayload
    });
    const res = createMockRes();

    await handleTranslateAndSuggest(req, res.res, {
      env: { GEMINI_API_KEY: "AQ.k1" },
      rateLimiter: new RateLimiter(60, 60_000)
    });

    expect(res.res.statusCode).toBe(413);
    expect(String(res.json().error)).toContain("exceeds");
  });

  it("avoids double Zod parsing between API handlers and LLM service", async () => {
    const translateParseSpy = vi.spyOn(TranslateAndSuggestRequestSchema, "parse");
    const toSiParseSpy = vi.spyOn(ToSinhalaRequestSchema, "parse");
    const mockFetch = vi.fn(async (input: RequestInfo | URL) => {
      const bodyStr =
        typeof input === "string" ? input : input.toString();
      void bodyStr;
      return new Response(
        JSON.stringify({
          candidates: [
            {
              content: {
                parts: [
                  {
                    text: JSON.stringify({
                      englishText: "Okay",
                      isUncertain: false,
                      suggestedReplies: [
                        { english: "Yes", sinhala: "ඔව්", singlish: "ow", tone: "short" },
                        { english: "Thanks", sinhala: "ස්තූතියි", singlish: "sthuthiyi", tone: "polite" }
                      ]
                    })
                  }
                ]
              }
            }
          ]
        }),
        { status: 200 }
      );
    });

    try {
      const req1 = createMockReq({
        method: "POST",
        url: "/api/translate-and-suggest",
        body: { sinhalaText: "හරි", history: [] }
      });
      const res1 = createMockRes();
      await handleTranslateAndSuggest(req1, res1.res, {
        env: { GEMINI_API_KEY: "AQ.k1" },
        fetchFn: mockFetch,
        rateLimiter: new RateLimiter(60, 60_000)
      });
      expect(res1.res.statusCode).toBe(200);
      expect(translateParseSpy).not.toHaveBeenCalled();

      const toSiFetch = vi.fn(async () =>
        new Response(
          JSON.stringify({
            candidates: [
              {
                content: {
                  parts: [
                    {
                      text: JSON.stringify({
                        sinhalaText: "හරි",
                        singlishText: "hari",
                        register: "polite"
                      })
                    }
                  ]
                }
              }
            ]
          }),
          { status: 200 }
        )
      );
      const req2 = createMockReq({
        method: "POST",
        url: "/api/to-sinhala",
        body: { englishText: "Okay", register: "polite", history: [] }
      });
      const res2 = createMockRes();
      await handleToSinhala(req2, res2.res, {
        env: { GEMINI_API_KEY: "AQ.k1" },
        fetchFn: toSiFetch,
        rateLimiter: new RateLimiter(60, 60_000)
      });
      expect(res2.res.statusCode).toBe(200);
      expect(toSiParseSpy).not.toHaveBeenCalled();
    } finally {
      translateParseSpy.mockRestore();
      toSiParseSpy.mockRestore();
    }
  });

  it("throttles RateLimiter stale-bucket eviction when buckets exceed 500", () => {
    const limiter = new RateLimiter(10, 1_000, 5_000);
    // Insert 501 distinct keys at t=1000 (triggers initial cleanup at t=1000, nothing stale yet)
    for (let i = 0; i < 501; i++) {
      limiter.check(`ip-${i}`, 1_000);
    }
    expect(limiter.size).toBe(501);

    // At t=3000 (> windowMs=1000 so earlier buckets are stale, but < cleanupIntervalMs=5000),
    // eviction is throttled and does not scan yet
    limiter.check("ip-fresh-1", 3_000);
    expect(limiter.size).toBe(502);

    // At t=6000 (nowMs - lastCleanupMs >= 5000), stale buckets are evicted
    limiter.check("ip-fresh-2", 6_000);
    expect(limiter.size).toBe(1);
  });

  it("detaches stream listeners and resumes on oversized streaming payloads (413)", async () => {
    const req = createMockReq({
      method: "POST",
      url: "/api/translate-and-suggest",
      headers: { "content-type": "application/json" }
    }) as IncomingMessage & { resume: ReturnType<typeof vi.fn> };
    req.resume = vi.fn(() => req);
    const res = createMockRes();

    const handlerPromise = handleTranslateAndSuggest(req, res.res, {
      env: { GEMINI_API_KEY: "AQ.k1" },
      rateLimiter: new RateLimiter(60, 60_000)
    });

    // Emit an oversized chunk (> 256 KB MAX_JSON_BYTES)
    req.emit("data", Buffer.alloc(300_000, "a"));
    req.emit("end");

    await handlerPromise;

    expect(res.res.statusCode).toBe(413);
    expect(req.resume).toHaveBeenCalledTimes(1);
    expect(req.listenerCount("data")).toBe(0);
    expect(req.listenerCount("end")).toBe(0);
    expect(req.listenerCount("error")).toBe(0);
  });
});
