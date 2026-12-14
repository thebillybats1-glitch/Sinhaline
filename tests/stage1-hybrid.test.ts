import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  DEFAULT_LIVE_TRANSCRIBE_TIMEOUT_MS,
  DEFAULT_TRANSCRIBE_TIMEOUT_MS,
  fetchHealth,
  isNetworkUnreachableError,
  toSinhalaApi,
  transcribeAudio,
  translateAndSuggestApi,
  warmupStt
} from "../src/lib/api-client.js";
import {
  ensureWav16kBytes,
  OfflineUnavailableError,
  resolveEffectiveRoute,
  toSinhalaHybrid,
  transcribeHybrid,
  translateAndSuggestHybrid,
  type OfflineSttProvider,
  type OfflineTranslateProvider
} from "../src/lib/hybrid-client.js";
import {
  DEFAULT_VAD_ASSET_BASE_PATH,
  SILERO_SENSITIVITY_PRESETS,
  startLiveVadSession,
  type LiveAudioSegment,
  type MicVadCreateOptions
} from "../src/lib/live-audio.js";
import {
  buildApiUrl,
  DEFAULT_CAPACITOR_API_BASE_URL,
  isCapacitorNative,
  resolveApiBaseUrl
} from "../src/lib/platform.js";

describe("Capacitor platform & API URL resolution", () => {
  it("defaults to relative /api on web and sinhaline.vercel.app on Capacitor", () => {
    expect(resolveApiBaseUrl({ isNative: false, envBaseUrl: "" })).toBe("");
    expect(buildApiUrl("/api/health", "")).toBe("/api/health");

    expect(resolveApiBaseUrl({ isNative: true, envBaseUrl: "" })).toBe(
      DEFAULT_CAPACITOR_API_BASE_URL
    );
    expect(buildApiUrl("/api/transcribe", DEFAULT_CAPACITOR_API_BASE_URL)).toBe(
      "https://sinhaline.vercel.app/api/transcribe"
    );
  });

  it("applies override precedence: Settings > VITE_API_BASE_URL > Capacitor default", () => {
    expect(
      resolveApiBaseUrl({
        isNative: true,
        envBaseUrl: "https://staging.example.com/"
      })
    ).toBe("https://staging.example.com");

    expect(
      resolveApiBaseUrl({
        isNative: true,
        envBaseUrl: "https://staging.example.com/",
        override: "https://custom.example.com///"
      })
    ).toBe("https://custom.example.com");
  });

  it("detects Capacitor native platform safely", () => {
    expect(isCapacitorNative(undefined, {})).toBe(false);
    expect(isCapacitorNative(undefined, { VITE_CAPACITOR: "1" })).toBe(true);
    expect(
      isCapacitorNative({ Capacitor: { isNativePlatform: () => true } }, {})
    ).toBe(true);
    expect(
      isCapacitorNative({ location: { protocol: "capacitor:" } }, {})
    ).toBe(true);
  });
});

describe("Hybrid online/offline STT & translation routing", () => {
  const wavBlob = new Blob([new Uint8Array([82, 73, 70, 70, 0, 0, 0, 0])], {
    type: "audio/wav"
  });

  it("resolves effective route based on connectivity mode", () => {
    expect(resolveEffectiveRoute({ isOnline: true, connectivityMode: "auto" })).toBe("online");
    expect(resolveEffectiveRoute({ isOnline: false, connectivityMode: "auto" })).toBe("offline");
    expect(resolveEffectiveRoute({ isOnline: true, connectivityMode: "offline" })).toBe("offline");
    expect(resolveEffectiveRoute({ isOnline: false, connectivityMode: "online" })).toBe("online");
  });

  it("routes online Hold-to-Record to default/Modal and Live Listen to gemini-flash-audio", async () => {
    const onlineMock = vi.fn(async (p) => ({
      text: "හරි",
      engine: p.engine ?? "sinhaspeech-http",
      latencyMs: 120
    }));

    const ptt = await transcribeHybrid({
      blob: wavBlob,
      mimeType: "audio/wav",
      mode: "ptt",
      isOnline: true,
      connectivityMode: "auto",
      onlineTranscribeFn: onlineMock,
      offlineSttProvider: null
    });
    expect(ptt.engine).toBe("sinhaspeech-http");
    expect(onlineMock).toHaveBeenLastCalledWith(
      expect.objectContaining({
        engine: undefined,
        languageHint: "si-en"
      })
    );

    const live = await transcribeHybrid({
      blob: wavBlob,
      mimeType: "audio/wav",
      mode: "live",
      isOnline: true,
      connectivityMode: "auto",
      preferredPttEngine: "sinhaspeech-http",
      onlineTranscribeFn: onlineMock,
      offlineSttProvider: null
    });
    expect(live.engine).toBe("gemini-flash-audio");
    expect(onlineMock).toHaveBeenLastCalledWith(
      expect.objectContaining({
        engine: "gemini-flash-audio",
        languageHint: "si-en-live"
      })
    );
  });

  it("routes offline PTT & Live Listen directly to on-device Whisper and falls back on network failure", async () => {
    const offlineStt: OfflineSttProvider = {
      id: "whisper-native",
      isReady: () => true,
      transcribe: vi.fn(async () => ({
        text: "කොහෙද යන්නේ",
        engine: "whisper-native",
        latencyMs: 310
      }))
    };

    const onlineNeverCalled = vi.fn();
    const offlineLive = await transcribeHybrid({
      blob: wavBlob,
      mimeType: "audio/wav",
      mode: "live",
      isOnline: false,
      connectivityMode: "auto",
      onlineTranscribeFn: onlineNeverCalled,
      offlineSttProvider: offlineStt
    });
    expect(onlineNeverCalled).not.toHaveBeenCalled();
    expect(offlineLive.engine).toBe("whisper-native");
    expect(offlineLive.text).toBe("කොහෙද යන්නේ");

    const networkFailOnline = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    const autoFallback = await transcribeHybrid({
      blob: wavBlob,
      mimeType: "audio/wav",
      mode: "ptt",
      isOnline: true,
      connectivityMode: "auto",
      onlineTranscribeFn: networkFailOnline,
      offlineSttProvider: offlineStt
    });
    expect(autoFallback.engine).toBe("whisper-native");
    expect(autoFallback.fallbackFrom).toBe("sinhaspeech-http");
    expect(autoFallback.fallbackReason).toBe("OFFLINE_FALLBACK");
  });

  it("throws OfflineUnavailableError when offline and no local STT model is ready", async () => {
    await expect(
      transcribeHybrid({
        blob: wavBlob,
        mimeType: "audio/wav",
        mode: "live",
        isOnline: false,
        connectivityMode: "auto",
        offlineSttProvider: null
      })
    ).rejects.toBeInstanceOf(OfflineUnavailableError);
  });

  it("falls back to offline translator when /api/translate-and-suggest or /api/to-sinhala is unreachable", async () => {
    const offlineTranslate: OfflineTranslateProvider = {
      id: "offline-rules",
      isReady: () => true,
      translateAndSuggest: vi.fn(async () => ({
        englishText: "How much is this?",
        isUncertain: true,
        translationEngine: "offline-rules",
        suggestedReplies: [
          { english: "Okay", sinhala: "හරි", singlish: "hari", tone: "short" as const },
          { english: "Thank you", sinhala: "ස්තූතියි", singlish: "sthuthiyi", tone: "polite" as const }
        ]
      })),
      toSinhala: vi.fn(async () => ({
        sinhalaText: "මේක කීයද?",
        singlishText: "meka keeyada?",
        register: "polite" as const
      }))
    };

    const failingFetch = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });

    const tr = await translateAndSuggestHybrid({
      sinhalaText: "මේක කීයද?",
      history: [],
      isOnline: true,
      connectivityMode: "auto",
      onlineTranslateFn: failingFetch,
      offlineTranslateProvider: offlineTranslate
    });
    expect(tr.translationEngine).toBe("offline-rules");
    expect(tr.englishText).toBe("How much is this?");

    const si = await toSinhalaHybrid({
      englishText: "How much is this?",
      register: "polite",
      history: [],
      isOnline: false,
      connectivityMode: "auto",
      onlineToSinhalaFn: failingFetch,
      offlineTranslateProvider: offlineTranslate
    });
    expect(si.sinhalaText).toBe("මේක කීයද?");
  });

  it("avoids duplicate isReady() checks on auto-fallback paths and preserves network context on phrasebook miss", async () => {
    const sttIsReady = vi.fn(async () => true);
    const offlineStt: OfflineSttProvider = {
      id: "whisper-native",
      isReady: sttIsReady,
      transcribe: vi.fn(async () => ({
        text: "හරි",
        engine: "whisper-native",
        latencyMs: 180
      }))
    };

    const translateIsReady = vi.fn(async () => true);
    const offlineTranslate: OfflineTranslateProvider = {
      id: "offline-rules",
      isReady: translateIsReady,
      translateAndSuggest: vi.fn(async () => ({
        englishText: "Okay",
        isUncertain: false,
        translationEngine: "offline-rules",
        suggestedReplies: [
          { english: "Yes", sinhala: "ඔව්", singlish: "ow", tone: "short" as const },
          { english: "Thanks", sinhala: "ස්තූතියි", singlish: "sthuthiyi", tone: "polite" as const }
        ]
      })),
      toSinhala: vi.fn(async () => {
        throw new Error("That custom English phrase is not in the offline phrasebook.");
      })
    };

    const networkFail = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });

    await transcribeHybrid({
      blob: wavBlob,
      mimeType: "audio/wav",
      mode: "ptt",
      isOnline: true,
      connectivityMode: "auto",
      onlineTranscribeFn: networkFail,
      offlineSttProvider: offlineStt
    });
    expect(sttIsReady).toHaveBeenCalledTimes(1);

    await translateAndSuggestHybrid({
      sinhalaText: "හරි",
      history: [],
      isOnline: true,
      connectivityMode: "auto",
      onlineTranslateFn: networkFail,
      offlineTranslateProvider: offlineTranslate
    });
    expect(translateIsReady).toHaveBeenCalledTimes(1);

    translateIsReady.mockClear();
    await expect(
      toSinhalaHybrid({
        englishText: "Unusual custom sentence",
        register: "polite",
        history: [],
        isOnline: true,
        connectivityMode: "auto",
        onlineToSinhalaFn: networkFail,
        offlineTranslateProvider: offlineTranslate
      })
    ).rejects.toThrow(/network unreachable.*not in the offline phrasebook/i);
    expect(translateIsReady).toHaveBeenCalledTimes(1);
  });

  it("wraps decodeAudioData errors in ensureWav16kBytes with OfflineUnavailableError", async () => {
    const originalWindow = globalThis.window;
    class FailingDecodeAudioContext {
      decodeAudioData = vi.fn(async () => {
        throw new DOMException("Unable to decode audio data", "EncodingError");
      });
      close = vi.fn(async () => {});
    }
    Object.defineProperty(globalThis, "window", {
      value: { AudioContext: FailingDecodeAudioContext },
      configurable: true,
      writable: true
    });

    try {
      const webmBlob = new Blob([new Uint8Array([1, 2, 3, 4])], { type: "audio/webm" });
      await expect(ensureWav16kBytes(webmBlob, "audio/webm")).rejects.toMatchObject({
        name: "OfflineUnavailableError",
        code: "OFFLINE_UNAVAILABLE",
        message: expect.stringContaining("Could not decode recorded audio (audio/webm)")
      });
    } finally {
      Object.defineProperty(globalThis, "window", {
        value: originalWindow,
        configurable: true,
        writable: true
      });
    }
  });

  it("treats TimeoutError and AbortError as network-unreachable and triggers offline fallback", async () => {
    expect(
      isNetworkUnreachableError(new DOMException("The operation timed out", "TimeoutError"))
    ).toBe(true);
    expect(
      isNetworkUnreachableError(new DOMException("The operation was aborted", "AbortError"))
    ).toBe(true);

    const timeoutFail = vi.fn(async () => {
      throw new DOMException("The operation timed out", "TimeoutError");
    });

    const offlineStt: OfflineSttProvider = {
      id: "whisper-native",
      isReady: async () => true,
      transcribe: vi.fn(async () => ({
        text: "හරි",
        engine: "whisper-native",
        latencyMs: 120
      }))
    };

    const offlineTranslate: OfflineTranslateProvider = {
      id: "offline-rules",
      isReady: async () => true,
      translateAndSuggest: vi.fn(async () => ({
        englishText: "Okay",
        isUncertain: false,
        translationEngine: "offline-rules",
        suggestedReplies: [
          { english: "Yes", sinhala: "ඔව්", singlish: "ow", tone: "short" as const },
          { english: "Thanks", sinhala: "ස්තූතියි", singlish: "sthuthiyi", tone: "polite" as const }
        ]
      })),
      toSinhala: vi.fn(async () => ({
        sinhalaText: "හරි",
        singlishText: "hari",
        register: "polite" as const
      }))
    };

    const sttRes = await transcribeHybrid({
      blob: wavBlob,
      mimeType: "audio/wav",
      mode: "ptt",
      isOnline: true,
      connectivityMode: "auto",
      onlineTranscribeFn: timeoutFail,
      offlineSttProvider: offlineStt
    });
    expect(sttRes.engine).toBe("whisper-native");

    const trRes = await translateAndSuggestHybrid({
      sinhalaText: "හරි",
      history: [],
      isOnline: true,
      connectivityMode: "auto",
      onlineTranslateFn: timeoutFail,
      offlineTranslateProvider: offlineTranslate
    });
    expect(trRes.translationEngine).toBe("offline-rules");
  });

  it("attaches AbortSignal.timeout to API client fetch calls", async () => {
    const signals: Array<AbortSignal | null | undefined> = [];
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async (_input, init) => {
        signals.push(init?.signal);
        return new Response(
          JSON.stringify({
            ok: true,
            availableEngines: [],
            defaultEngine: null,
            llmProvider: null,
            llmModel: null,
            accessCodeRequired: false,
            text: "හරි",
            engine: "gemini-flash-audio",
            latencyMs: 10,
            englishText: "Okay",
            isUncertain: false,
            suggestedReplies: [],
            sinhalaText: "හරි",
            singlishText: "hari",
            register: "polite"
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      });

    try {
      await fetchHealth({ apiBaseUrl: "https://example.test", timeoutMs: 2_500 });
      await transcribeAudio({
        blob: wavBlob,
        mimeType: "audio/wav",
        apiBaseUrl: "https://example.test",
        timeoutMs: 2_500
      });
      await translateAndSuggestApi({
        sinhalaText: "හරි",
        history: [],
        apiBaseUrl: "https://example.test",
        timeoutMs: 2_500
      });
      await toSinhalaApi({
        englishText: "Okay",
        register: "polite",
        history: [],
        apiBaseUrl: "https://example.test",
        timeoutMs: 2_500
      });

      expect(fetchSpy).toHaveBeenCalledTimes(4);
      for (const sig of signals) {
        expect(sig).toBeInstanceOf(AbortSignal);
      }
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it("uses 45s PTT / 25s Live transcribe timeouts and falls back to AbortController when AbortSignal.timeout is unavailable", async () => {
    expect(DEFAULT_TRANSCRIBE_TIMEOUT_MS).toBe(45_000);
    expect(DEFAULT_LIVE_TRANSCRIBE_TIMEOUT_MS).toBe(25_000);

    const originalTimeout = AbortSignal.timeout;
    Object.defineProperty(AbortSignal, "timeout", {
      value: undefined,
      configurable: true,
      writable: true
    });

    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(
        (_input, init) =>
          new Promise<Response>((_resolve, reject) => {
            const signal = init?.signal;
            expect(signal).toBeInstanceOf(AbortSignal);
            signal?.addEventListener("abort", () => {
              reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
            });
          })
      );

    try {
      let caught: unknown;
      try {
        await transcribeAudio({
          blob: wavBlob,
          mimeType: "audio/wav",
          languageHint: "si-en-live",
          apiBaseUrl: "https://example.test",
          timeoutMs: 25
        });
      } catch (err) {
        caught = err;
      }

      expect(caught).toBeDefined();
      expect(isNetworkUnreachableError(caught)).toBe(true);
    } finally {
      fetchSpy.mockRestore();
      Object.defineProperty(AbortSignal, "timeout", {
        value: originalTimeout,
        configurable: true,
        writable: true
      });
    }
  });

  it("rejects immediately on pre-aborted external AbortSignal and aborts in-flight fetch calls (with and without AbortSignal.any)", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");

    try {
      const preAborted = new AbortController();
      const customReason = new DOMException("User cancelled", "AbortError");
      preAborted.abort(customReason);

      await expect(
        fetchHealth({ apiBaseUrl: "https://example.test", signal: preAborted.signal })
      ).rejects.toBe(customReason);
      await expect(
        transcribeAudio({
          blob: wavBlob,
          mimeType: "audio/wav",
          apiBaseUrl: "https://example.test",
          signal: preAborted.signal
        })
      ).rejects.toBe(customReason);
      await expect(
        translateAndSuggestApi({
          sinhalaText: "හරි",
          history: [],
          apiBaseUrl: "https://example.test",
          signal: preAborted.signal
        })
      ).rejects.toBe(customReason);
      await expect(
        toSinhalaApi({
          englishText: "Okay",
          register: "polite",
          history: [],
          apiBaseUrl: "https://example.test",
          signal: preAborted.signal
        })
      ).rejects.toBe(customReason);
      await warmupStt(undefined, "https://example.test", 5_000, preAborted.signal);
      expect(fetchSpy).not.toHaveBeenCalled();

      // Mid-flight cancellation with native AbortSignal.any (when available)
      const ctrl1 = new AbortController();
      let capturedSignal1: AbortSignal | null | undefined;
      fetchSpy.mockImplementationOnce(
        (_input, init) =>
          new Promise<Response>((_resolve, reject) => {
            capturedSignal1 = init?.signal;
            capturedSignal1?.addEventListener("abort", () => {
              reject(capturedSignal1?.reason ?? new DOMException("Aborted", "AbortError"));
            });
          })
      );
      const p1 = transcribeAudio({
        blob: wavBlob,
        mimeType: "audio/wav",
        apiBaseUrl: "https://example.test",
        timeoutMs: 30_000,
        signal: ctrl1.signal
      });
      ctrl1.abort(new DOMException("Cancelled mid-flight", "AbortError"));
      await expect(p1).rejects.toMatchObject({ name: "AbortError" });
      expect(capturedSignal1?.aborted).toBe(true);

      // Mid-flight cancellation fallback when AbortSignal.any is unavailable
      const originalAny = AbortSignal.any;
      Object.defineProperty(AbortSignal, "any", {
        value: undefined,
        configurable: true,
        writable: true
      });
      try {
        const ctrl2 = new AbortController();
        let capturedSignal2: AbortSignal | null | undefined;
        fetchSpy.mockImplementationOnce(
          (_input, init) =>
            new Promise<Response>((_resolve, reject) => {
              capturedSignal2 = init?.signal;
              capturedSignal2?.addEventListener("abort", () => {
                reject(capturedSignal2?.reason ?? new DOMException("Aborted", "AbortError"));
              });
            })
        );
        const p2 = translateAndSuggestApi({
          sinhalaText: "හරි",
          history: [],
          apiBaseUrl: "https://example.test",
          timeoutMs: 30_000,
          signal: ctrl2.signal
        });
        ctrl2.abort(new DOMException("Cancelled via fallback", "AbortError"));
        await expect(p2).rejects.toMatchObject({ name: "AbortError" });
        expect(capturedSignal2?.aborted).toBe(true);
      } finally {
        Object.defineProperty(AbortSignal, "any", {
          value: originalAny,
          configurable: true,
          writable: true
        });
      }
    } finally {
      fetchSpy.mockRestore();
    }
  });

  it("rethrows immediately without offline fallback in hybrid-client when external signal aborts", async () => {
    const sttIsReady = vi.fn(async () => true);
    const offlineSttTranscribe = vi.fn(async () => ({
      text: "හරි",
      engine: "whisper-native",
      latencyMs: 100
    }));
    const offlineStt: OfflineSttProvider = {
      id: "whisper-native",
      isReady: sttIsReady,
      transcribe: offlineSttTranscribe
    };

    const translateIsReady = vi.fn(async () => true);
    const offlineTranslateFn = vi.fn(async () => ({
      englishText: "Okay",
      isUncertain: false,
      translationEngine: "offline-rules",
      suggestedReplies: []
    }));
    const offlineToSinhalaFn = vi.fn(async () => ({
      sinhalaText: "හරි",
      singlishText: "hari",
      register: "polite" as const
    }));
    const offlineTranslate: OfflineTranslateProvider = {
      id: "offline-rules",
      isReady: translateIsReady,
      translateAndSuggest: offlineTranslateFn,
      toSinhala: offlineToSinhalaFn
    };

    // 1. Pre-aborted signal skips both online and offline even when offline
    const preAborted = new AbortController();
    preAborted.abort(new DOMException("Stopped", "AbortError"));
    const onlineNeverCalled = vi.fn();

    await expect(
      transcribeHybrid({
        blob: wavBlob,
        mimeType: "audio/wav",
        mode: "live",
        isOnline: false,
        connectivityMode: "offline",
        signal: preAborted.signal,
        onlineTranscribeFn: onlineNeverCalled,
        offlineSttProvider: offlineStt
      })
    ).rejects.toMatchObject({ name: "AbortError" });

    await expect(
      translateAndSuggestHybrid({
        sinhalaText: "හරි",
        history: [],
        isOnline: false,
        connectivityMode: "offline",
        signal: preAborted.signal,
        onlineTranslateFn: onlineNeverCalled,
        offlineTranslateProvider: offlineTranslate
      })
    ).rejects.toMatchObject({ name: "AbortError" });

    await expect(
      toSinhalaHybrid({
        englishText: "Okay",
        register: "polite",
        history: [],
        isOnline: false,
        connectivityMode: "offline",
        signal: preAborted.signal,
        onlineToSinhalaFn: onlineNeverCalled,
        offlineTranslateProvider: offlineTranslate
      })
    ).rejects.toMatchObject({ name: "AbortError" });

    expect(onlineNeverCalled).not.toHaveBeenCalled();
    expect(sttIsReady).not.toHaveBeenCalled();
    expect(offlineSttTranscribe).not.toHaveBeenCalled();
    expect(translateIsReady).not.toHaveBeenCalled();
    expect(offlineTranslateFn).not.toHaveBeenCalled();
    expect(offlineToSinhalaFn).not.toHaveBeenCalled();

    // 2. Mid-flight abort in auto mode rethrows without triggering offline fallback
    const makeAbortableOnline = () =>
      vi.fn(
        ({ signal }: { signal?: AbortSignal }) =>
          new Promise<never>((_resolve, reject) => {
            signal?.addEventListener("abort", () => {
              reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
            });
          })
      );

    const sttCtrl = new AbortController();
    const sttPromise = transcribeHybrid({
      blob: wavBlob,
      mimeType: "audio/wav",
      mode: "live",
      isOnline: true,
      connectivityMode: "auto",
      signal: sttCtrl.signal,
      onlineTranscribeFn: makeAbortableOnline(),
      offlineSttProvider: offlineStt
    });
    sttCtrl.abort(new DOMException("Live stopped", "AbortError"));
    await expect(sttPromise).rejects.toMatchObject({ name: "AbortError" });

    const trCtrl = new AbortController();
    const trPromise = translateAndSuggestHybrid({
      sinhalaText: "හරි",
      history: [],
      isOnline: true,
      connectivityMode: "auto",
      signal: trCtrl.signal,
      onlineTranslateFn: makeAbortableOnline(),
      offlineTranslateProvider: offlineTranslate
    });
    trCtrl.abort(new DOMException("Live stopped", "AbortError"));
    await expect(trPromise).rejects.toMatchObject({ name: "AbortError" });

    const siCtrl = new AbortController();
    const siPromise = toSinhalaHybrid({
      englishText: "Okay",
      register: "polite",
      history: [],
      isOnline: true,
      connectivityMode: "auto",
      signal: siCtrl.signal,
      onlineToSinhalaFn: makeAbortableOnline(),
      offlineTranslateProvider: offlineTranslate
    });
    siCtrl.abort(new DOMException("Cancelled", "AbortError"));
    await expect(siPromise).rejects.toMatchObject({ name: "AbortError" });

    expect(sttIsReady).not.toHaveBeenCalled();
    expect(offlineSttTranscribe).not.toHaveBeenCalled();
    expect(translateIsReady).not.toHaveBeenCalled();
    expect(offlineTranslateFn).not.toHaveBeenCalled();
    expect(offlineToSinhalaFn).not.toHaveBeenCalled();
  });
});

describe("Silero ONNX VAD primary + automatic VadSegmenter fallback", () => {
  const originalWindow = globalThis.window;
  const originalNavigator = globalThis.navigator;

  afterEach(() => {
    vi.restoreAllMocks();
    Object.defineProperty(globalThis, "window", {
      value: originalWindow,
      configurable: true,
      writable: true
    });
    Object.defineProperty(globalThis, "navigator", {
      value: originalNavigator,
      configurable: true,
      writable: true
    });
  });

  function installMockWebAudio() {
    const mockTrack = {
      readyState: "live",
      onended: null as (() => void) | null,
      stop: vi.fn()
    };
    const mockStream = {
      getTracks: () => [mockTrack]
    } as unknown as MediaStream;

    const getUserMedia = vi.fn(async () => mockStream);

    class MockAudioContext {
      sampleRate = 16_000;
      state = "running";
      destination = {};
      resume = vi.fn(async () => {});
      close = vi.fn(async () => {});
      createMediaStreamSource = vi.fn(() => ({
        connect: vi.fn(),
        disconnect: vi.fn()
      }));
      createBiquadFilter = vi.fn(() => ({
        type: "highpass",
        frequency: { value: 0 },
        Q: { value: 0 },
        connect: vi.fn(),
        disconnect: vi.fn()
      }));
      createGain = vi.fn(() => ({
        gain: { value: 0 },
        connect: vi.fn(),
        disconnect: vi.fn()
      }));
      createScriptProcessor = vi.fn(() => ({
        onaudioprocess: null,
        connect: vi.fn(),
        disconnect: vi.fn()
      }));
    }

    Object.defineProperty(globalThis, "window", {
      value: {
        AudioContext: MockAudioContext
      },
      configurable: true,
      writable: true
    });
    Object.defineProperty(globalThis, "navigator", {
      value: {
        mediaDevices: { getUserMedia }
      },
      configurable: true,
      writable: true
    });

    return { getUserMedia, mockTrack };
  }

  it("bundles local Silero ONNX + ORT WASM assets in public/vad", () => {
    const vadDir = path.resolve("public", "vad");
    for (const file of [
      "silero_vad_v5.onnx",
      "vad.worklet.bundle.min.js",
      "ort-wasm-simd-threaded.wasm",
      "ort-wasm-simd-threaded.mjs"
    ]) {
      const fullPath = path.join(vadDir, file);
      expect(fs.existsSync(fullPath), `Expected bundled asset ${file}`).toBe(true);
      expect(fs.statSync(fullPath).size).toBeGreaterThan(0);
    }
  });

  it("initializes Silero VAD with local /vad/ assets, echo cancellation, and TTS suppression", async () => {
    const { getUserMedia } = installMockWebAudio();
    let capturedOpts: MicVadCreateOptions | null = null;
    const micStart = vi.fn(async () => {});
    const micPause = vi.fn(async () => {});
    const micDestroy = vi.fn(async () => {});
    const micSetOptions = vi.fn();

    const segments: LiveAudioSegment[] = [];
    let ttsSpeaking = false;

    const session = await startLiveVadSession({
      sensitivity: "noisy",
      shouldSuppressCapture: () => ttsSpeaking,
      onSegment: (seg) => segments.push(seg),
      micVadFactory: async (opts) => {
        capturedOpts = opts;
        return {
          start: micStart,
          pause: micPause,
          destroy: micDestroy,
          setOptions: micSetOptions
        };
      }
    });

    expect(session.backend).toBe("silero");
    expect(getUserMedia).toHaveBeenCalledWith({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true
      }
    });
    expect(capturedOpts).not.toBeNull();
    expect(capturedOpts!.model).toBe("v5");
    expect(capturedOpts!.baseAssetPath).toBe(DEFAULT_VAD_ASSET_BASE_PATH);
    expect(capturedOpts!.onnxWASMBasePath).toBe(DEFAULT_VAD_ASSET_BASE_PATH);
    expect(capturedOpts!.positiveSpeechThreshold).toBe(
      SILERO_SENSITIVITY_PRESETS.noisy.positiveSpeechThreshold
    );

    // Speech emitted while NOT suppressed produces a 16kHz WAV blob
    capturedOpts!.onSpeechStart();
    capturedOpts!.onSpeechEnd(new Float32Array(16_000));
    expect(segments).toHaveLength(1);
    expect(segments[0]!.mimeType).toBe("audio/wav");
    expect(segments[0]!.durationMs).toBe(1000);

    // Speech during TTS playback is discarded to prevent self-transcription
    ttsSpeaking = true;
    capturedOpts!.onSpeechStart();
    capturedOpts!.onSpeechEnd(new Float32Array(16_000));
    expect(segments).toHaveLength(1);

    session.setSensitivity("quiet");
    expect(micSetOptions).toHaveBeenCalledWith(SILERO_SENSITIVITY_PRESETS.quiet);

    await session.stop({ flush: false });
    expect(micDestroy).toHaveBeenCalledTimes(1);
  });

  it("automatically falls back to energy VadSegmenter when Silero ONNX initialization fails", async () => {
    installMockWebAudio();
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});

    const session = await startLiveVadSession({
      sensitivity: "balanced",
      onSegment: () => {},
      micVadFactory: async () => {
        throw new Error("WASM init failed");
      }
    });

    expect(session.backend).toBe("energy");
    expect(warnSpy).toHaveBeenCalled();
    await session.stop({ flush: false });
  });

  it("destroys MicVAD before falling back to energy VAD if micVad.start() throws", async () => {
    installMockWebAudio();
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    const micDestroy = vi.fn(async () => {});

    const session = await startLiveVadSession({
      sensitivity: "balanced",
      onSegment: () => {},
      micVadFactory: async () => ({
        start: vi.fn(async () => {
          throw new Error("AudioWorklet start failed");
        }),
        pause: vi.fn(async () => {}),
        destroy: micDestroy,
        setOptions: vi.fn()
      })
    });

    expect(micDestroy).toHaveBeenCalledTimes(1);
    expect(session.backend).toBe("energy");
    expect(warnSpy).toHaveBeenCalled();
    await session.stop({ flush: false });
  });
});
