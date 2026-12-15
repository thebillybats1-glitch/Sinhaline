import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  CapacitorOfflineModelTranslator,
  clearUserSlangEntries,
  DEFAULT_LITERT_LM_TRANSLATE_MODEL,
  formatCombinedSlangHintsForPrompt,
  formatSpeakerContextPrompt,
  matchExactPhraseOrSlang,
  OfflineTranslateModelManager,
  OfflineTranslationPipeline,
  searchCombinedSlang,
  upsertUserSlangEntry,
  type OfflineTranslateStatusResult,
  type SinhalineOfflineTranslatePlugin
} from "../lib/llm/offline/index.js";
import {
  createDefaultManifest,
  serializeOfflineManifest,
  upsertManifestModel
} from "../lib/stt/offline-manifest.js";
import type {
  HistoryTurn,
  UserSlangEntry,
  UtteranceLatencyTelemetry
} from "../shared/types.js";
import { LiveTurnQueue, type LiveListenTransport } from "../src/lib/live-queue.js";
import type { LiveAudioSegment } from "../src/lib/live-audio.js";
import {
  buildUtteranceLatencyTelemetry,
  parseLatencyTelemetry,
  persistClipLatencyTelemetry,
  serializeLatencyTelemetry
} from "../src/lib/native-live-audio.js";

function makeSegment(audioEndMs: number, clipId?: string): LiveAudioSegment {
  return {
    blob: new Blob([new Uint8Array(64)], { type: "audio/wav" }),
    mimeType: "audio/wav",
    durationMs: 1200,
    speechMs: 900,
    reason: "silence",
    audioEndMs,
    clipId
  };
}

function createLiteRtMockPlugin(): {
  plugin: SinhalineOfflineTranslatePlugin;
  translateCalls: Array<{ text: string; contextPrompt?: string }>;
  userSlang: Map<string, UserSlangEntry>;
} {
  const manifest = upsertManifestModel(
    createDefaultManifest(),
    DEFAULT_LITERT_LM_TRANSLATE_MODEL,
    { setActive: true }
  );
  const state: OfflineTranslateStatusResult = {
    supported: true,
    nativeBackendReady: true,
    supportedRuntimes: ["litert-lm"],
    modelsDir: "/data/user/0/lk.sinhaline.app/files/models",
    manifestJson: serializeOfflineManifest(manifest),
    installedFiles: [
      {
        filename: DEFAULT_LITERT_LM_TRANSLATE_MODEL.filename,
        sizeBytes: 1_850_000_000
      }
    ],
    loadedModelId: null,
    loadedFilename: null,
    loadedRuntime: null
  };

  const translateCalls: Array<{ text: string; contextPrompt?: string }> = [];
  const userSlang = new Map<string, UserSlangEntry>();

  const plugin: SinhalineOfflineTranslatePlugin = {
    getStatus: vi.fn(async () => ({ ...state, installedFiles: [...state.installedFiles] })),
    saveManifest: vi.fn(async ({ manifestJson }) => {
      state.manifestJson = manifestJson;
      return { ok: true };
    }),
    downloadModel: vi.fn(async ({ filename }) => ({
      filename,
      sizeBytes: 1_850_000_000,
      sha256: "a".repeat(64),
      path: `${state.modelsDir}/${filename}`
    })),
    importModel: vi.fn(async ({ filename }) => ({
      cancelled: false,
      filename: filename ?? DEFAULT_LITERT_LM_TRANSLATE_MODEL.filename,
      sizeBytes: 1_850_000_000,
      sha256: "b".repeat(64),
      path: `${state.modelsDir}/${filename ?? DEFAULT_LITERT_LM_TRANSLATE_MODEL.filename}`
    })),
    deleteModel: vi.fn(async () => ({ deleted: true })),
    loadModel: vi.fn(async (opts) => {
      const filename = opts?.filename ?? DEFAULT_LITERT_LM_TRANSLATE_MODEL.filename;
      const modelId = opts?.modelId ?? DEFAULT_LITERT_LM_TRANSLATE_MODEL.id;
      state.loadedFilename = filename;
      state.loadedModelId = modelId;
      state.loadedRuntime = opts?.runtime ?? "litert-lm";
      return {
        loaded: true,
        modelId,
        filename,
        loadTimeMs: 420
      };
    }),
    unloadModel: vi.fn(async () => {
      state.loadedFilename = null;
      state.loadedModelId = null;
      state.loadedRuntime = null;
      return { unloaded: true };
    }),
    translate: vi.fn(async ({ text, contextPrompt }) => {
      translateCalls.push({ text, contextPrompt });
      return {
        translatedText: "Bro, let's grab iced coffee.",
        latencyMs: 310,
        translateDoneMs: 1_700_000_002_000,
        modelId: state.loadedModelId ?? DEFAULT_LITERT_LM_TRANSLATE_MODEL.id,
        runtime: "litert-lm" as const
      };
    }),
    upsertUserSlang: vi.fn(async (opts) => {
      const id = opts.id ?? `usr_${userSlang.size + 1}`;
      const entry: UserSlangEntry = {
        id,
        sinhala: opts.sinhala ?? "",
        singlish: opts.singlish ?? "",
        variants: opts.variants ?? "",
        english: opts.english,
        register: opts.register ?? "casual",
        context: opts.context ?? "",
        source: "user-slang",
        score: 1.5,
        updatedAt: Date.now()
      };
      userSlang.set(id, entry);
      return { entry };
    }),
    searchUserSlang: vi.fn(async ({ query, limit = 10 }) => {
      const q = query.toLowerCase();
      const entries = Array.from(userSlang.values())
        .filter((e) => `${e.sinhala} ${e.singlish} ${e.variants} ${e.english}`.toLowerCase().includes(q))
        .slice(0, limit);
      return { entries };
    }),
    listUserSlang: vi.fn(async ({ limit = 200 } = {}) => ({
      entries: Array.from(userSlang.values()).slice(0, limit)
    })),
    deleteUserSlang: vi.fn(async ({ id }) => ({
      deleted: userSlang.delete(id)
    })),
    addListener: vi.fn(async () => ({ remove: async () => {} }))
  };

  return { plugin, translateCalls, userSlang };
}

describe("Milestone 3: Offline-First Serialized Whisper -> LiteRT-LM, User Slang FTS & Latency Telemetry", () => {
  afterEach(() => {
    clearUserSlangEntries();
  });

  it("configures Gemma 4 E2B LiteRT-LM default model, Backend.CPU, enable_thinking=False, and model serialization in Kotlin", () => {
    expect(DEFAULT_LITERT_LM_TRANSLATE_MODEL.filename).toBe("gemma-4-E2B-it.litertlm");
    expect(DEFAULT_LITERT_LM_TRANSLATE_MODEL.runtime).toBe("litert-lm");

    const backendSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/translate/LiteRtLmTranslateBackend.kt"),
      "utf8"
    );
    expect(backendSrc).toContain('DEFAULT_MODEL_FILENAME = "gemma-4-E2B-it.litertlm"');
    expect(backendSrc).toContain("Backend\\$CPU");
    expect(backendSrc).toContain('"enable_thinking" to DEFAULT_ENABLE_THINKING');
    expect(backendSrc).toContain("DEFAULT_ENABLE_THINKING = false");
    expect(backendSrc).toContain("fun onTrimMemory(level: Int)");

    const coordinatorSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/OfflineModelCoordinator.kt"),
      "utf8"
    );
    expect(coordinatorSrc).toContain("fun <T> withSttExclusive");
    expect(coordinatorSrc).toContain("fun <T> withTranslateExclusive");
    expect(coordinatorSrc).toContain("fun onTrimMemory(level: Int)");

    const sttSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/stt/SinhalineOfflineSttPlugin.kt"),
      "utf8"
    );
    expect(sttSrc).toContain("OfflineModelCoordinator.withSttExclusive");
    expect(sttSrc).toContain('ret.put("sttDoneMs", sttDoneMs)');

    const translateSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/translate/SinhalineOfflineTranslatePlugin.kt"),
      "utf8"
    );
    expect(translateSrc).toContain("OfflineModelCoordinator.withTranslateExclusive");
    expect(translateSrc).toContain('ret.put("translateDoneMs", translateDoneMs)');
    expect(translateSrc).toContain("fun upsertUserSlang(call: PluginCall)");
    expect(translateSrc).toContain("fun searchUserSlang(call: PluginCall)");
    expect(translateSrc).toContain("fun deleteUserSlang(call: PluginCall)");

    const slangSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/translate/ColomboSlangFtsStore.kt"),
      "utf8"
    );
    expect(slangSrc).toContain('USER_FTS_TABLE = "user_slang_fts"');
    expect(slangSrc).toContain("CREATE VIRTUAL TABLE IF NOT EXISTS $USER_FTS_TABLE USING fts5");
    expect(slangSrc).toContain("fun searchCombinedSlang");
    expect(slangSrc).toContain("fun formatSlangHintsForPrompt");

    const vaultSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/live/UtteranceVaultStore.kt"),
      "utf8"
    );
    expect(vaultSrc).toContain('"audio_end_ms"');
    expect(vaultSrc).toContain('"stt_done_ms"');
    expect(vaultSrc).toContain('"translate_done_ms"');
    expect(vaultSrc).toContain("fun updateClipLatency");

    const livePluginSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/live/LiveAudioDiarizerPlugin.kt"),
      "utf8"
    );
    expect(livePluginSrc).toContain("fun recordLatencyTelemetry(call: PluginCall)");
  });

  it("strictly serializes Whisper STT -> Gemma Translation in LiveTurnQueue and records latency telemetry", async () => {
    const events: string[] = [];
    const recordedTelemetry: Array<{
      turnId: string;
      telemetry: UtteranceLatencyTelemetry;
      clipId?: string;
    }> = [];

    let turnCounter = 0;
    const transport: LiveListenTransport = {
      transcribe: vi.fn(async (seg) => {
        const idx = seg.clipId;
        events.push(`stt-start:${idx}`);
        await new Promise((r) => setTimeout(r, 15));
        events.push(`stt-end:${idx}`);
        return {
          text: `මචං turn ${idx}`,
          engine: "whisper-native",
          latencyMs: 15,
          sttDoneMs: (seg.audioEndMs ?? 1000) + 150
        };
      }),
      translateAndSuggest: vi.fn(async ({ sinhalaText }) => {
        events.push(`tr-start:${sinhalaText}`);
        await new Promise((r) => setTimeout(r, 15));
        events.push(`tr-end:${sinhalaText}`);
        return {
          englishText: `Translated ${sinhalaText}`,
          isUncertain: false,
          translateDoneMs: 2_000,
          suggestedReplies: [
            { english: "Okay", sinhala: "හරි", singlish: "hari", tone: "casual" as const },
            { english: "Thanks", sinhala: "ස්තුතියි", singlish: "sthuthiyi", tone: "polite" as const }
          ]
        };
      })
    };

    const doneTurns: string[] = [];
    const queue = new LiveTurnQueue(
      transport,
      {
        getHistory: () => [],
        getConversationNote: () => undefined,
        createPlaceholderTurn: () => {},
        updateTurnTranscribed: () => {},
        updateTurnTranslated: (id) => {
          doneTurns.push(id);
        },
        removeTurn: () => {},
        markTurnError: () => {},
        onLatencyTelemetry: (turnId, telemetry, clipId) => {
          recordedTelemetry.push({ turnId, telemetry, clipId });
        }
      },
      {
        serializeSttAndTranslate: true,
        makeTurnId: () => `t${++turnCounter}`
      }
    );

    queue.enqueue(makeSegment(1_000, "clip-1"));
    queue.enqueue(makeSegment(1_500, "clip-2"));

    await vi.waitFor(() => {
      expect(doneTurns).toEqual(["t1", "t2"]);
    });

    // Strict serialization: Turn 1 STT + Translate must finish before Turn 2 STT starts
    expect(events).toEqual([
      "stt-start:clip-1",
      "stt-end:clip-1",
      "tr-start:මචං turn clip-1",
      "tr-end:මචං turn clip-1",
      "stt-start:clip-2",
      "stt-end:clip-2",
      "tr-start:මචං turn clip-2",
      "tr-end:මචං turn clip-2"
    ]);

    const finalClip1 = recordedTelemetry
      .filter((r) => r.clipId === "clip-1")
      .at(-1)?.telemetry;
    expect(finalClip1).toBeDefined();
    expect(finalClip1?.audio_end_ms).toBe(1_000);
    expect(finalClip1?.stt_done_ms).toBe(1_150);
    expect(finalClip1?.translate_done_ms).toBe(2_000);
    expect(finalClip1?.total_e2e_ms).toBe(1_000);
    expect(finalClip1?.stt_engine).toBe("whisper-native");
  });

  it("passes 2-turn speaker context and prioritized user slang hints to LiteRT-LM translation", async () => {
    const { plugin, translateCalls } = createLiteRtMockPlugin();
    const manager = new OfflineTranslateModelManager(plugin);

    await manager.upsertUserSlang({
      id: "usr_kade",
      sinhala: "කඩේ",
      singlish: "kade",
      variants: "kadee kadeta",
      english: "corner shop / canteen",
      register: "casual",
      context: "Office cafeteria slang"
    });

    const history: HistoryTurn[] = [
      {
        speaker: "them",
        speakerLabel: "Male 1",
        sinhalaText: "පළමු හැරීම",
        englishText: "Oldest turn that should be trimmed"
      },
      {
        speaker: "them",
        speakerLabel: "Female 1",
        sinhalaText: "කොහෙද යන්නේ?",
        englishText: "Where are we going?"
      },
      {
        speaker: "me",
        speakerLabel: "Me",
        sinhalaText: "කඩේට යමු",
        englishText: "Let's go to the canteen"
      }
    ];

    const speakerBlock = formatSpeakerContextPrompt(history, 2);
    expect(speakerBlock).not.toContain("Oldest turn");
    expect(speakerBlock).toContain("Female 1");
    expect(speakerBlock).toContain("Me");

    const pipeline = new OfflineTranslationPipeline({
      modelTranslator: new CapacitorOfflineModelTranslator(plugin)
    });

    const res = await pipeline.translateAndSuggest({
      sinhalaText: "මචං කඩේට යමු",
      history,
      conversationNote: "Colombo cafeteria"
    });

    expect(res.translationEngine).toBe("offline-model");
    expect(res.translateDoneMs).toBe(1_700_000_002_000);
    expect(translateCalls).toHaveLength(1);
    const prompt = translateCalls[0]!.contextPrompt ?? "";
    expect(prompt).toContain("Conversation Note: Colombo cafeteria");
    expect(prompt).toContain("Female 1");
    expect(prompt).toContain("Me");
    expect(prompt).not.toContain("Oldest turn");
    expect(prompt).toContain("[User]");
    expect(prompt).toContain("corner shop / canteen");
  });

  it("prioritizes user_slang_fts entries over built-in Colombo slang and supports delete", async () => {
    upsertUserSlangEntry({
      id: "usr_override_machan",
      sinhala: "මචං",
      singlish: "machan",
      variants: "mchn",
      english: "close colleague",
      register: "casual",
      context: "Custom user meaning"
    });

    const exact = matchExactPhraseOrSlang("machan");
    expect(exact?.provenance.source).toBe("user-slang");
    expect(exact?.entry.english).toBe("close colleague");

    const combined = await searchCombinedSlang("machan patta", { limit: 4 });
    expect(combined[0]?.source).toBe("user-slang");
    expect(combined[0]?.entry.english).toBe("close colleague");
    expect(combined.some((h) => h.source === "colombo-slang" && h.entry.id === "cmb_patta")).toBe(true);

    const hintBlock = await formatCombinedSlangHintsForPrompt("machan patta", 4);
    expect(hintBlock).toContain("[User]");
    expect(hintBlock).toContain("[Colombo]");

    const { plugin } = createLiteRtMockPlugin();
    const manager = new OfflineTranslateModelManager(plugin);
    const saved = await manager.upsertUserSlang({
      id: "usr_temp",
      sinhala: "ෂේප්",
      singlish: "shape",
      variants: "shep",
      english: "manageable / sorted",
      register: "casual"
    });
    expect(saved.source).toBe("user-slang");
    expect((await manager.searchUserSlang({ query: "shape" })).length).toBe(1);
    expect(await manager.deleteUserSlang("usr_temp")).toBe(true);
    expect((await manager.searchUserSlang({ query: "shape" })).length).toBe(0);
  });

  it("builds, serializes, parses, and safely no-ops clip latency telemetry persistence off-Android", async () => {
    const telemetry = buildUtteranceLatencyTelemetry({
      audioEndMs: 10_000,
      sttDoneMs: 10_650,
      translateDoneMs: 11_400,
      sttEngine: "whisper-native",
      translationEngine: "offline-model"
    });
    expect(telemetry).toEqual({
      audio_end_ms: 10_000,
      stt_done_ms: 10_650,
      translate_done_ms: 11_400,
      stt_latency_ms: 650,
      translate_latency_ms: 750,
      total_e2e_ms: 1_400,
      stt_engine: "whisper-native",
      translation_engine: "offline-model"
    });

    const json = serializeLatencyTelemetry(telemetry);
    expect(parseLatencyTelemetry(json)).toEqual(telemetry);
    expect(parseLatencyTelemetry("invalid-json")).toBeNull();

    const persisted = await persistClipLatencyTelemetry("clip-99", telemetry);
    expect(persisted.persisted).toBe(false);
    expect(JSON.parse(persisted.latencyJson)).toEqual(telemetry);
  });
});
