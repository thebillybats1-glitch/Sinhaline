import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import type {
  HistoryTurn,
  TranscribeResponse,
  TranslateAndSuggestResponse
} from "../shared/types.js";
import type { LiveAudioSegment } from "../src/lib/live-audio.js";
import {
  isNoiseOnlyTranscript,
  LiveTurnQueue,
  type LiveListenTransport
} from "../src/lib/live-queue.js";
import {
  computeRms,
  createVadConfig,
  downsamplePcm,
  encodeWav16kMono,
  TARGET_VAD_SAMPLE_RATE,
  VAD_SENSITIVITY_PRESETS,
  VadSegmenter
} from "../src/lib/vad.js";

function makeConstantFrame(length: number, amplitude: number): Float32Array {
  const frame = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    // Alternating sign avoids zero-DC quirks while keeping exact RMS === |amplitude|
    frame[i] = i % 2 === 0 ? amplitude : -amplitude;
  }
  return frame;
}

function makeDummySegment(durationMs = 1500): LiveAudioSegment {
  return {
    blob: new Blob([new Uint8Array([1, 2, 3, 4])], { type: "audio/wav" }),
    mimeType: "audio/wav",
    durationMs,
    speechMs: durationMs,
    reason: "silence"
  };
}

describe("Browser VAD PCM & WAV encoding", () => {
  it("computes RMS accurately and downsamples 48 kHz to 16 kHz", () => {
    const frame = makeConstantFrame(480, 0.25);
    expect(computeRms(frame)).toBeCloseTo(0.25, 5);

    const dc48k = new Float32Array(4800).fill(0.5);
    const pcm16k = downsamplePcm(dc48k, 48_000, TARGET_VAD_SAMPLE_RATE);
    expect(pcm16k.length).toBe(1600);
    expect(pcm16k[0]).toBeCloseTo(0.5, 5);
    expect(pcm16k[1599]).toBeCloseTo(0.5, 5);
  });

  it("encodes valid 16 kHz mono 16-bit PCM RIFF/WAVE headers with clipping guards", () => {
    const samples = new Float32Array([0, 0.5, -0.5, 1.5, -1.5]);
    const buf = encodeWav16kMono(samples, TARGET_VAD_SAMPLE_RATE);
    const view = new DataView(buf);

    const ascii = (start: number, len: number) =>
      String.fromCharCode(...new Uint8Array(buf, start, len));

    expect(buf.byteLength).toBe(44 + samples.length * 2);
    expect(ascii(0, 4)).toBe("RIFF");
    expect(ascii(8, 4)).toBe("WAVE");
    expect(ascii(12, 4)).toBe("fmt ");
    expect(ascii(36, 4)).toBe("data");
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(16_000);
    expect(view.getUint16(34, true)).toBe(16); // 16-bit
    expect(view.getUint32(40, true)).toBe(samples.length * 2);

    // Clamped Int16 values
    expect(view.getInt16(44, true)).toBe(0);
    expect(view.getInt16(44 + 6, true)).toBe(32767);
    expect(view.getInt16(44 + 8, true)).toBe(-32768);
  });
});

describe("VadSegmenter state machine", () => {
  const sampleRate = 16_000;
  // 100 ms frames = 1600 samples at 16 kHz
  const frameLen = 1600;

  it("scales sensitivity thresholds monotonically from quiet -> balanced -> noisy", () => {
    const q = createVadConfig(sampleRate, "quiet");
    const b = createVadConfig(sampleRate, "balanced");
    const n = createVadConfig(sampleRate, "noisy");

    expect(q.minSpeechRms).toBeLessThan(b.minSpeechRms);
    expect(b.minSpeechRms).toBeLessThan(n.minSpeechRms);
    expect(Object.keys(VAD_SENSITIVITY_PRESETS)).toEqual([
      "quiet",
      "balanced",
      "noisy"
    ]);
  });

  it("ignores silence and brief transient clicks shorter than minSpeechMs", () => {
    const vad = new VadSegmenter(
      createVadConfig(sampleRate, "balanced", {
        speechConfirmMs: 150,
        minSpeechMs: 450,
        silenceMs: 500
      })
    );

    // 1 second of quiet background
    for (let i = 0; i < 10; i++) {
      const res = vad.pushFrame(makeConstantFrame(frameLen, 0.004));
      expect(res.isSpeaking).toBe(false);
      expect(res.segment).toBeUndefined();
    }

    // 100 ms brief click (below 150 ms confirm threshold)
    const click = vad.pushFrame(makeConstantFrame(frameLen, 0.2));
    expect(click.isSpeaking).toBe(false);
    expect(click.segment).toBeUndefined();

    // Back to silence
    for (let i = 0; i < 6; i++) {
      const res = vad.pushFrame(makeConstantFrame(frameLen, 0.004));
      expect(res.segment).toBeUndefined();
    }
  });

  it("prepends pre-speech ring buffer and emits a segment after trailing silence", () => {
    const vad = new VadSegmenter(
      createVadConfig(sampleRate, "balanced", {
        preSpeechMs: 300,
        speechConfirmMs: 100,
        minSpeechMs: 400,
        silenceMs: 500
      })
    );

    // 500 ms ambient silence fills the 300 ms pre-speech buffer
    for (let i = 0; i < 5; i++) {
      vad.pushFrame(makeConstantFrame(frameLen, 0.003));
    }

    // 700 ms speech
    for (let i = 0; i < 7; i++) {
      const res = vad.pushFrame(makeConstantFrame(frameLen, 0.12));
      expect(res.isSpeaking).toBe(true);
      expect(res.segment).toBeUndefined();
    }

    // 500 ms trailing silence triggers finalize
    let emitted = undefined;
    for (let i = 0; i < 5; i++) {
      const res = vad.pushFrame(makeConstantFrame(frameLen, 0.003));
      if (res.segment) emitted = res.segment;
    }

    expect(emitted).toBeDefined();
    expect(emitted!.reason).toBe("silence");
    expect(emitted!.speechMs).toBeGreaterThanOrEqual(700);
    // Total duration includes ~300ms pre-speech + 700ms speech + 500ms silence
    expect(emitted!.durationMs).toBeGreaterThanOrEqual(1400);
  });

  it("splits continuous speech at maxSegmentMs while preserving tail overlap", () => {
    const vad = new VadSegmenter(
      createVadConfig(sampleRate, "balanced", {
        preSpeechMs: 200,
        speechConfirmMs: 100,
        minSpeechMs: 400,
        silenceMs: 800,
        maxSegmentMs: 1000,
        overlapMs: 300
      })
    );

    const emitFrames: number[] = [];
    const segments = [];
    // Push 2200 ms of continuous loud speech without pauses:
    // - Segment 1 emits at frame 10 (1000 ms)
    // - Segment 2 starts with 300 ms tail overlap, so it emits at frame 17 (700 ms new)
    // - Frames 18..22 accumulate 500 ms new speech (+ 300 ms overlap = 800 ms)
    for (let i = 1; i <= 22; i++) {
      const res = vad.pushFrame(makeConstantFrame(frameLen, 0.15));
      if (res.segment) {
        emitFrames.push(i);
        segments.push(res.segment);
      }
    }

    expect(segments).toHaveLength(2);
    expect(emitFrames).toEqual([10, 17]);
    expect(segments[0]!.reason).toBe("max_length");
    expect(segments[0]!.durationMs).toBeGreaterThanOrEqual(1000);
    expect(segments[1]!.reason).toBe("max_length");
    expect(segments[1]!.durationMs).toBeGreaterThanOrEqual(1000);

    // Flush the remaining 500 ms of speech (+ 300 ms overlap) when user stops
    const flushed = vad.flush();
    expect(flushed).toBeDefined();
    expect(flushed!.reason).toBe("manual_flush");
    expect(flushed!.speechMs).toBeGreaterThanOrEqual(500);
    expect(flushed!.durationMs).toBeGreaterThanOrEqual(800);
  });
});

describe("LiveTurnQueue pipelining and resilience", () => {
  it("filters empty, punctuation-only, and bare tag transcripts as noise", () => {
    expect(isNoiseOnlyTranscript("")).toBe(true);
    expect(isNoiseOnlyTranscript("   ... !?  ")).toBe(true);
    expect(isNoiseOnlyTranscript("[SI]")).toBe(true);
    expect(isNoiseOnlyTranscript("[EN] ...")).toBe(true);
    expect(isNoiseOnlyTranscript("[SI] හරි")).toBe(false);
    expect(isNoiseOnlyTranscript("හරි")).toBe(false);
    expect(isNoiseOnlyTranscript("OK")).toBe(false);
  });

  it("runs STT concurrently while preserving strict translation history order", async () => {
    const sttResolvers: Array<(res: TranscribeResponse) => void> = [];
    const seenHistories: HistoryTurn[][] = [];
    const turns = new Map<
      string,
      { sinhalaText: string; englishText: string; status: string }
    >();

    const transport: LiveListenTransport = {
      transcribe: vi.fn(
        () =>
          new Promise<TranscribeResponse>((resolve) => {
            sttResolvers.push(resolve);
          })
      ),
      translateAndSuggest: vi.fn(
        async ({
          sinhalaText,
          history
        }: {
          sinhalaText: string;
          history: HistoryTurn[];
          conversationNote?: string;
        }) => {
          seenHistories.push(history.map((h) => ({ ...h })));
        return {
          englishText: `EN(${sinhalaText})`,
          isUncertain: false,
          suggestedReplies: [
            {
              english: "Okay",
              sinhala: "හරි",
              singlish: "hari",
              tone: "short"
            },
            {
              english: "Thank you",
              sinhala: "ස්තූතියි",
              singlish: "sthuthiyi",
              tone: "polite"
            }
          ]
        } satisfies TranslateAndSuggestResponse;
      })
    };

    let seq = 0;
    const queue = new LiveTurnQueue(
      transport,
      {
        getHistory: (excludeId) =>
          Array.from(turns.entries())
            .filter(([id, t]) => id !== excludeId && t.status === "ready")
            .map(([, t]) => ({
              speaker: "them" as const,
              sinhalaText: t.sinhalaText,
              englishText: t.englishText
            })),
        getConversationNote: () => "Tuk-tuk ride",
        createPlaceholderTurn: ({ id }) => {
          turns.set(id, { sinhalaText: "", englishText: "", status: "transcribing" });
        },
        updateTurnTranscribed: (id, stt) => {
          turns.set(id, {
            sinhalaText: stt.text,
            englishText: "",
            status: "translating"
          });
        },
        updateTurnTranslated: (id, tr) => {
          const prev = turns.get(id)!;
          turns.set(id, {
            ...prev,
            englishText: tr.englishText,
            status: "ready"
          });
        },
        removeTurn: (id) => {
          turns.delete(id);
        },
        markTurnError: (id) => {
          const prev = turns.get(id)!;
          turns.set(id, { ...prev, status: "error" });
        }
      },
      {
        maxPending: 4,
        maxConcurrentStt: 2,
        makeTurnId: () => `t${++seq}`
      }
    );

    expect(queue.enqueue(makeDummySegment(1200))).toBe(true);
    expect(queue.enqueue(makeDummySegment(1300))).toBe(true);

    // Both STT calls launched immediately in parallel
    expect(transport.transcribe).toHaveBeenCalledTimes(2);

    // Resolve turn 2's STT FIRST (out of order!)
    sttResolvers[1]!({
      text: "රුපියල් පන්සීයයි",
      engine: "sinhaspeech-http",
      latencyMs: 900
    });
    await Promise.resolve();
    // Turn 2 must wait for Turn 1 before translating so history order is preserved
    expect(transport.translateAndSuggest).toHaveBeenCalledTimes(0);

    // Now resolve turn 1's STT
    sttResolvers[0]!({
      text: "කොහෙද යන්නේ",
      engine: "sinhaspeech-http",
      latencyMs: 1400
    });

    // Wait for async queue drain
    await vi.waitFor(() => {
      expect(turns.get("t2")?.status).toBe("ready");
    });

    expect(seenHistories).toHaveLength(2);
    expect(seenHistories[0]).toEqual([]);
    expect(seenHistories[1]).toEqual([
      {
        speaker: "them",
        sinhalaText: "කොහෙද යන්නේ",
        englishText: "EN(කොහෙද යන්නේ)"
      }
    ]);
    expect(queue.getPendingCount()).toBe(0);
  });

  it("drops noise-only segments silently, enforces maxPending, and halts on 401 auth errors", async () => {
    const removed: string[] = [];
    const authErrors: string[] = [];
    const nonFatal: string[] = [];

    const transport: LiveListenTransport = {
      transcribe: vi
        .fn()
        .mockResolvedValueOnce({
          text: " ... ",
          engine: "sinhaspeech-http",
          latencyMs: 200
        })
        .mockRejectedValueOnce(Object.assign(new Error("Unauthorized"), { status: 401 })),
      translateAndSuggest: vi.fn()
    };

    let seq = 0;
    const queue = new LiveTurnQueue(
      transport,
      {
        getHistory: () => [],
        getConversationNote: () => undefined,
        createPlaceholderTurn: () => {},
        updateTurnTranscribed: () => {},
        updateTurnTranslated: () => {},
        removeTurn: (id) => removed.push(id),
        markTurnError: () => {},
        onAuthError: (msg) => authErrors.push(msg),
        onNonFatalError: (msg) => nonFatal.push(msg)
      },
      {
        maxPending: 2,
        maxConcurrentStt: 1,
        makeTurnId: () => `n${++seq}`
      }
    );

    expect(queue.enqueue(makeDummySegment())).toBe(true);
    expect(queue.enqueue(makeDummySegment())).toBe(true);
    // Third segment hits maxPending=2 cap
    expect(queue.enqueue(makeDummySegment())).toBe(false);
    expect(nonFatal.length).toBe(1);

    await vi.waitFor(() => {
      expect(authErrors).toEqual(["Unauthorized"]);
    });
    expect(removed).toContain("n1");
    expect(removed).toContain("n2");
    expect(transport.translateAndSuggest).not.toHaveBeenCalled();
  });

  it("never emits a transient double-count when enqueuing a single segment", async () => {
    const counts: number[] = [];
    const transport: LiveListenTransport = {
      transcribe: vi.fn(async () => ({
        text: "හරි",
        engine: "sinhaspeech-http",
        latencyMs: 100
      })),
      translateAndSuggest: vi.fn(async () => ({
        englishText: "Okay",
        isUncertain: false,
        suggestedReplies: [
          { english: "Yes", sinhala: "ඔව්", singlish: "ow", tone: "short" as const },
          { english: "Thanks", sinhala: "ස්තූතියි", singlish: "sthuthiyi", tone: "polite" as const }
        ]
      }))
    };

    const queue = new LiveTurnQueue(transport, {
      getHistory: () => [],
      getConversationNote: () => undefined,
      createPlaceholderTurn: () => {},
      updateTurnTranscribed: () => {},
      updateTurnTranslated: () => {},
      removeTurn: () => {},
      markTurnError: () => {},
      onPendingCountChange: (count) => counts.push(count)
    });

    expect(queue.enqueue(makeDummySegment())).toBe(true);
    await vi.waitFor(() => {
      expect(queue.getPendingCount()).toBe(0);
    });

    expect(counts).toEqual([1, 0]);
  });

  it("settles pending sttStartQueue and active sttResultPromises on dispose() without hanging", async () => {
    const removed: string[] = [];
    const counts: number[] = [];
    const neverResolving = () => new Promise<TranscribeResponse>(() => {});

    const transport: LiveListenTransport = {
      transcribe: vi.fn(neverResolving),
      translateAndSuggest: vi.fn()
    };

    let seq = 0;
    const queue = new LiveTurnQueue(
      transport,
      {
        getHistory: () => [],
        getConversationNote: () => undefined,
        createPlaceholderTurn: () => {},
        updateTurnTranscribed: () => {},
        updateTurnTranslated: () => {},
        removeTurn: (id) => removed.push(id),
        markTurnError: () => {},
        onPendingCountChange: (count) => counts.push(count)
      },
      { maxPending: 4, maxConcurrentStt: 1, makeTurnId: () => `d${++seq}` }
    );

    expect(queue.enqueue(makeDummySegment())).toBe(true);
    expect(queue.enqueue(makeDummySegment())).toBe(true);
    expect(queue.enqueue(makeDummySegment())).toBe(true);
    // Only 1 STT started immediately; 2 are waiting in sttStartQueue
    expect(transport.transcribe).toHaveBeenCalledTimes(1);

    queue.dispose();
    // Allow microtasks to flush so pumpTranslateQueue unwinds
    await Promise.resolve();
    await Promise.resolve();

    expect(removed).toEqual(["d1", "d2", "d3"]);
    expect(queue.getPendingCount()).toBe(0);
    expect(counts[counts.length - 1]).toBe(0);
    expect(queue.enqueue(makeDummySegment())).toBe(false);
  });

  it("catches throwing callbacks inside pumpTranslateQueue without unhandled rejections", async () => {
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      const transport: LiveListenTransport = {
        transcribe: vi
          .fn()
          .mockResolvedValueOnce({ text: "...", engine: "sinhaspeech-http", latencyMs: 50 })
          .mockRejectedValueOnce(new Error("STT boom"))
          .mockResolvedValueOnce({ text: "හරි", engine: "sinhaspeech-http", latencyMs: 50 }),
        translateAndSuggest: vi.fn(async () => ({
          englishText: "Okay",
          isUncertain: false,
          suggestedReplies: [
            { english: "Yes", sinhala: "ඔව්", singlish: "ow", tone: "short" as const },
            { english: "Thanks", sinhala: "ස්තූතියි", singlish: "sthuthiyi", tone: "polite" as const }
          ]
        }))
      };

      const queue = new LiveTurnQueue(transport, {
        getHistory: () => [],
        getConversationNote: () => undefined,
        createPlaceholderTurn: () => {},
        updateTurnTranscribed: () => {
          throw new Error("transcribed callback boom");
        },
        updateTurnTranslated: () => {
          throw new Error("translated callback boom");
        },
        removeTurn: () => {
          throw new Error("remove callback boom");
        },
        markTurnError: () => {
          throw new Error("error callback boom");
        }
      });

      queue.enqueue(makeDummySegment());
      queue.enqueue(makeDummySegment());
      queue.enqueue(makeDummySegment());

      await vi.waitFor(() => {
        expect(queue.getPendingCount()).toBe(0);
      });

      expect(transport.translateAndSuggest).toHaveBeenCalledTimes(1);
      expect(warnSpy).toHaveBeenCalled();
    } finally {
      warnSpy.mockRestore();
    }
  });

  it("aborts in-flight /api/transcribe and /api/translate-and-suggest signals on dispose()", async () => {
    const sttSignals: Array<AbortSignal | undefined> = [];
    const translateSignals: Array<AbortSignal | undefined> = [];
    const removed: string[] = [];
    const errors: string[] = [];

    // Part A: dispose while 2 STT calls are in flight
    const sttTransport: LiveListenTransport = {
      transcribe: vi.fn(
        (_seg, signal) =>
          new Promise<TranscribeResponse>((_resolve, reject) => {
            sttSignals.push(signal);
            signal?.addEventListener("abort", () => {
              reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
            });
          })
      ),
      translateAndSuggest: vi.fn()
    };

    let seq = 0;
    const sttQueue = new LiveTurnQueue(
      sttTransport,
      {
        getHistory: () => [],
        getConversationNote: () => undefined,
        createPlaceholderTurn: () => {},
        updateTurnTranscribed: () => {},
        updateTurnTranslated: () => {},
        removeTurn: (id) => removed.push(id),
        markTurnError: (_id, msg) => errors.push(msg),
        onNonFatalError: (msg) => errors.push(msg)
      },
      { maxPending: 4, maxConcurrentStt: 2, makeTurnId: () => `s${++seq}` }
    );

    expect(sttQueue.enqueue(makeDummySegment())).toBe(true);
    expect(sttQueue.enqueue(makeDummySegment())).toBe(true);
    expect(sttSignals).toHaveLength(2);
    expect(sttSignals[0]?.aborted).toBe(false);
    expect(sttSignals[1]?.aborted).toBe(false);

    sttQueue.dispose();
    expect(sttSignals[0]?.aborted).toBe(true);
    expect(sttSignals[1]?.aborted).toBe(true);
    await Promise.resolve();
    await Promise.resolve();
    expect(removed).toEqual(["s1", "s2"]);
    expect(errors).toEqual([]);
    expect(sttTransport.translateAndSuggest).not.toHaveBeenCalled();

    // Part B: dispose while translateAndSuggest is in flight
    removed.length = 0;
    const trTransport: LiveListenTransport = {
      transcribe: vi.fn(async () => ({
        text: "කොහෙද යන්නේ",
        engine: "gemini-flash-audio",
        latencyMs: 120
      })),
      translateAndSuggest: vi.fn(
        ({ signal }) =>
          new Promise<TranslateAndSuggestResponse>((_resolve, reject) => {
            translateSignals.push(signal);
            signal?.addEventListener("abort", () => {
              reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
            });
          })
      )
    };

    const trQueue = new LiveTurnQueue(
      trTransport,
      {
        getHistory: () => [],
        getConversationNote: () => undefined,
        createPlaceholderTurn: () => {},
        updateTurnTranscribed: () => {},
        updateTurnTranslated: () => {},
        removeTurn: (id) => removed.push(id),
        markTurnError: (_id, msg) => errors.push(msg),
        onNonFatalError: (msg) => errors.push(msg)
      },
      { maxPending: 4, maxConcurrentStt: 2, makeTurnId: () => `tr${++seq}` }
    );

    expect(trQueue.enqueue(makeDummySegment())).toBe(true);
    await vi.waitFor(() => {
      expect(translateSignals).toHaveLength(1);
    });
    expect(translateSignals[0]?.aborted).toBe(false);

    trQueue.dispose();
    expect(translateSignals[0]?.aborted).toBe(true);
    await Promise.resolve();
    await Promise.resolve();
    expect(removed).toEqual(["tr3"]);
    expect(errors).toEqual([]);
  });

  it("guards Live Listen startup/cancellation race and target-conversation history lookup in App.tsx", () => {
    const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf8");
    expect(appSrc).toContain("startingLiveRef");
    expect(appSrc).toContain("liveStartSeqRef");
    expect(appSrc).toContain("liveStartupPromiseRef");
    expect(appSrc).toContain("conversationsRef");
    expect(appSrc).toContain("liveStartSeqRef.current !== startSeq");
    expect(appSrc).toContain("liveQueueRef.current !== queue");
    expect(appSrc).toContain("await session.stop({ flush: opts?.flush ?? true }).catch(() => {})");
    expect(appSrc).toContain("await session.stop({ flush: false }).catch(() => {})");
    expect(appSrc).toContain("conversationsRef.current.find(");
  });
});
