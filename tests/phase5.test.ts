import { readFile } from "node:fs/promises";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Conversation, Turn } from "../shared/types.js";
import {
  OFFLINE_PHRASEBOOK,
  type OfflinePhraseEntry
} from "../lib/llm/offline/offline-phrasebook.js";
import {
  OfflineTranslateModelManager,
  type SinhalineOfflineTranslatePlugin
} from "../lib/llm/index.js";
import {
  OfflineSttModelManager
} from "../lib/stt/native-whisper.js";
import type {
  SinhalineOfflineSttPlugin
} from "../lib/stt/offline-plugin.js";
import {
  PHRASEBOOK_CATEGORIES,
  filterPhrasebookEntries,
  phraseEntryToSuggestedReply
} from "../src/components/PhrasebookDrawer";
import { loadConversations, saveConversations } from "../src/lib/storage.js";
import {
  getSinhalaTtsStatus,
  isTtsSpeaking,
  refreshNativeSinhalaTtsStatus,
  speakSinhala,
  stopSpeaking,
  subscribeVoicesChanged,
  type SinhalineTtsPluginLike,
  type SpeechSynthesisLike
} from "../src/lib/tts.js";

function makeTurn(id: string, overrides: Partial<Turn> = {}): Turn {
  return {
    id,
    speaker: "them",
    createdAt: "2026-12-14T00:00:00.000Z",
    sinhalaText: `ආයුබෝවන් ${id}`,
    englishText: `Hello ${id}`,
    status: "ready",
    ...overrides
  };
}

function makeConversation(
  id: string,
  updatedAt: string,
  turns: Turn[]
): Conversation {
  return {
    id,
    title: `Conversation ${id}`,
    startedAt: updatedAt,
    updatedAt,
    defaultRegister: "polite",
    turns
  };
}

class MemoryStorage {
  private store = new Map<string, string>();
  public maxBytes: number | null = null;
  public quotaErrorFactory: () => unknown = () => {
    const err = new Error("Storage quota exceeded");
    err.name = "QuotaExceededError";
    return err;
  };
  public forceError: unknown = null;

  getItem(key: string): string | null {
    return this.store.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    if (this.forceError) {
      throw this.forceError;
    }
    if (this.maxBytes !== null && value.length > this.maxBytes) {
      throw this.quotaErrorFactory();
    }
    this.store.set(key, value);
  }

  removeItem(key: string): void {
    this.store.delete(key);
  }

  clear(): void {
    this.store.clear();
  }
}

describe("Phase 5 storage resilience", () => {
  let mockStorage: MemoryStorage;

  beforeEach(() => {
    mockStorage = new MemoryStorage();
    vi.stubGlobal("localStorage", mockStorage);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("returns { ok: true } when saving succeeds without hitting quota", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1")
    ]);
    const res = saveConversations([conv]);
    expect(res).toEqual({ ok: true });
    expect(loadConversations()).toHaveLength(1);
  });

  it("progressively prunes oldest turns from oldest conversations on QuotaExceededError", () => {
    const oldConv = makeConversation("old", "2026-12-13T10:00:00.000Z", [
      makeTurn("old-1", { sinhalaText: "අ".repeat(400), englishText: "A".repeat(400) }),
      makeTurn("old-2", { sinhalaText: "ආ".repeat(400), englishText: "B".repeat(400) })
    ]);
    const newConv = makeConversation("new", "2026-12-14T10:00:00.000Z", [
      makeTurn("new-1", { sinhalaText: "ඉ".repeat(200), englishText: "C".repeat(200) }),
      makeTurn("new-2", { sinhalaText: "ඊ".repeat(200), englishText: "D".repeat(200) })
    ]);

    const fullSize = JSON.stringify([newConv, oldConv]).length;
    const newestOnlySize = JSON.stringify([newConv]).length;
    // Allow enough space for newest conversation + part of oldConv, forcing pruning
    mockStorage.maxBytes = Math.floor((fullSize + newestOnlySize) / 2);

    const res = saveConversations([oldConv, newConv]);
    expect(res).toEqual({ ok: true, pruned: true });

    // Caller's input arrays must not be mutated
    expect(oldConv.turns).toHaveLength(2);
    expect(newConv.turns).toHaveLength(2);

    const saved = loadConversations();
    expect(saved[0]?.id).toBe("new");
    expect(saved[0]?.turns.map((t) => t.id)).toEqual(["new-1", "new-2"]);
  });

  it("detects quota errors by DOMException code 22, code 1014, or /quota/i message", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1", { englishText: "x".repeat(300) }),
      makeTurn("t2", { englishText: "y".repeat(50) })
    ]);
    const singleTurnSize = JSON.stringify([
      { ...conv, turns: [conv.turns[1]!] }
    ]).length;
    mockStorage.maxBytes = singleTurnSize + 10;

    for (const factory of [
      () => ({ code: 22 }),
      () => ({ code: 1014 }),
      () => new Error("The quota has been exceeded.")
    ]) {
      mockStorage.clear();
      mockStorage.quotaErrorFactory = factory;
      const res = saveConversations([conv]);
      expect(res).toEqual({ ok: true, pruned: true });
      const saved = loadConversations();
      expect(saved[0]?.turns.map((t) => t.id)).toEqual(["t2"]);
    }
  });

  it("returns { ok: false, error } without throwing when quota still fails after max pruning", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1"),
      makeTurn("t2")
    ]);
    mockStorage.maxBytes = 10; // Too small even for 1 turn

    const res = saveConversations([conv]);
    expect(res.ok).toBe(false);
    expect(res.error).toMatch(/quota/i);
  });

  it("returns { ok: false, error } without throwing on non-quota storage errors", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t1")
    ]);
    mockStorage.forceError = new Error("SecurityError: storage disabled");

    const res = saveConversations([conv]);
    expect(res.ok).toBe(false);
    expect(res.error).toContain("SecurityError");
  });

  it("recovers turns stuck in transcribing or translating on loadConversations()", () => {
    const conv = makeConversation("c1", "2026-12-14T10:00:00.000Z", [
      makeTurn("t-ready", { status: "ready" }),
      makeTurn("t-transcribing", {
        status: "transcribing",
        sinhalaText: "",
        englishText: ""
      }),
      makeTurn("t-translating", {
        status: "translating",
        sinhalaText: "කොහොමද?",
        englishText: ""
      }),
      makeTurn("t-error", {
        status: "error",
        errorMessage: "Network timeout"
      })
    ]);
    mockStorage.setItem("st_conversations_v1", JSON.stringify([conv]));

    const loaded = loadConversations();
    const turns = loaded[0]!.turns;
    expect(turns[0]?.status).toBe("ready");
    expect(turns[1]?.status).toBe("error");
    expect(turns[1]?.errorMessage).toBe("Interrupted before completion");
    expect(turns[2]?.status).toBe("error");
    expect(turns[2]?.errorMessage).toBe("Interrupted before completion");
    expect(turns[2]?.sinhalaText).toBe("කොහොමද?");
    expect(turns[3]?.status).toBe("error");
    expect(turns[3]?.errorMessage).toBe("Network timeout");
  });
});

describe("Phase 5 one-tap retry & storage warning wiring", () => {
  it("wires inline Retry button on failed turns in ConversationScreen and ChatBubble", async () => {
    const convSrc = await readFile(
      path.resolve("src/components/ConversationScreen.tsx"),
      "utf8"
    );
    const bubbleSrc = await readFile(
      path.resolve("src/components/ChatBubble.tsx"),
      "utf8"
    );
    expect(convSrc).toContain("onRetryTurn?: (turn: Turn) => void;");
    expect(bubbleSrc).toContain("onRetryTurn?: (turn: Turn) => void;");
    expect(bubbleSrc).toContain("isThem && isError");
    expect(bubbleSrc).toContain("e.stopPropagation();");
    expect(bubbleSrc).toContain("onRetryTurn?.(turn);");
    expect(bubbleSrc).toContain("<span>Retry</span>");
  });

  it("wires handleRetryTurn, conditional userEdited, and storage warning banner in App.tsx", async () => {
    const src = await readFile(path.resolve("src/App.tsx"), "utf8");
    expect(src).toContain("const handleRetryTurn = async (turn: Turn) =>");
    expect(src).toContain("onRetryTurn={(t) => void handleRetryTurn(t)}");
    expect(src).toContain("editedSinhala.trim() !== t.sinhalaText.trim()");
    expect(src).toContain("userEdited: didEditSinhala ? true : t.userEdited");
    expect(src).toContain("const result = saveConversations(conversations);");
    expect(src).toContain("storageWarning");
    expect(src).toContain('aria-label="Dismiss storage warning"');
  });
});

describe("Phase 5 offline phrasebook filtering & reply conversion", () => {
  it("exposes all expected category tabs", () => {
    expect(PHRASEBOOK_CATEGORIES.map((c) => c.id)).toEqual([
      "all",
      "tuktuk",
      "cafe",
      "landlord",
      "shop",
      "directions",
      "general",
      "emergency"
    ]);
  });

  it("returns all entries for category=all with empty query and filters cleanly by category", () => {
    const all = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      category: "all",
      query: ""
    });
    expect(all).toHaveLength(OFFLINE_PHRASEBOOK.length);

    for (const cat of [
      "tuktuk",
      "cafe",
      "landlord",
      "shop",
      "directions",
      "general",
      "emergency"
    ] as const) {
      const filtered = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
        category: cat
      });
      expect(filtered.length).toBeGreaterThan(0);
      expect(filtered.every((e) => e.category === cat)).toBe(true);
    }
  });

  it("supports live search across English, Sinhala, Singlish, and aliases", () => {
    const byEnglish = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      query: "METER?"
    });
    expect(byEnglish.some((e) => e.id === "tt_meter")).toBe(true);

    const bySinhala = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      query: "බිල ගේන්න"
    });
    expect(bySinhala.some((e) => e.id === "cafe_bill")).toBe(true);

    const bySinglish = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      query: "keeyada"
    });
    expect(bySinglish.some((e) => e.id === "shop_how_much")).toBe(true);

    const byAlias = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      query: "vegetarian"
    });
    expect(byAlias.some((e) => e.id === "cafe_no_meat")).toBe(true);
  });

  it("combines category filtering with search queries", () => {
    const cafeBills = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      category: "cafe",
      query: "bill"
    });
    expect(cafeBills.some((e) => e.id === "cafe_bill")).toBe(true);
    expect(cafeBills.every((e) => e.category === "cafe")).toBe(true);

    const tuktukBills = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      category: "tuktuk",
      query: "bill"
    });
    expect(tuktukBills).toHaveLength(0);
  });

  it("converts an OfflinePhraseEntry into a valid SuggestedReply", () => {
    const politeEntry = OFFLINE_PHRASEBOOK.find((e) => e.id === "tt_meter")!;
    expect(phraseEntryToSuggestedReply(politeEntry)).toEqual({
      english: politeEntry.english,
      sinhala: politeEntry.sinhala,
      singlish: politeEntry.singlish,
      tone: "polite"
    });

    const casualEntry = OFFLINE_PHRASEBOOK.find((e) => e.id === "tt_turn_left")!;
    expect(phraseEntryToSuggestedReply(casualEntry)).toEqual({
      english: casualEntry.english,
      sinhala: casualEntry.sinhala,
      singlish: casualEntry.singlish,
      tone: "casual"
    });
  });

  it("handles punctuation-only/tag-only queries and multi-token matching edge cases", () => {
    const punctuated = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      category: "tuktuk",
      query: "??? [EN] ---"
    });
    const expectedTuktuk = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
      category: "tuktuk"
    });
    expect(punctuated).toEqual(expectedTuktuk);

    const customEntries: OfflinePhraseEntry[] = [
      {
        id: "cross_field_1",
        category: "shop",
        sinhala: "කීයද?",
        singlish: "keeyada",
        english: "How much",
        register: "formal"
      },
      {
        id: "no_match_1",
        category: "shop",
        sinhala: "ස්තුතියි",
        singlish: "sthuthiyi",
        english: "Thank you"
      }
    ];

    const crossFieldHit = filterPhrasebookEntries(customEntries, {
      query: "much keeyada"
    });
    expect(crossFieldHit.map((e) => e.id)).toEqual(["cross_field_1"]);

    const missingTokenMiss = filterPhrasebookEntries(customEntries, {
      query: "much nonexistent"
    });
    expect(missingTokenMiss).toHaveLength(0);

    expect(filterPhrasebookEntries([], { query: "meter" })).toEqual([]);
  });

  it("does not mutate the input phrasebook array or entries", () => {
    const snapshot = OFFLINE_PHRASEBOOK.map((entry) => ({
      ...entry,
      sinhalaAliases: entry.sinhalaAliases ? [...entry.sinhalaAliases] : undefined,
      englishAliases: entry.englishAliases ? [...entry.englishAliases] : undefined
    }));
    const inputCopy = OFFLINE_PHRASEBOOK.map((entry) => ({
      ...entry,
      sinhalaAliases: entry.sinhalaAliases ? [...entry.sinhalaAliases] : undefined,
      englishAliases: entry.englishAliases ? [...entry.englishAliases] : undefined
    }));

    const result = filterPhrasebookEntries(inputCopy, {
      category: "cafe",
      query: "miris"
    });
    expect(result.length).toBeGreaterThan(0);
    expect(inputCopy).toEqual(snapshot);
  });

  it("defaults tone to polite for formal or unspecified registers", () => {
    const formalEntry: OfflinePhraseEntry = {
      id: "formal_sample",
      category: "general",
      sinhala: "ආයුබෝවන්.",
      singlish: "aayubowan.",
      english: "Greetings.",
      register: "formal"
    };
    expect(phraseEntryToSuggestedReply(formalEntry)).toEqual({
      english: "Greetings.",
      sinhala: "ආයුබෝවන්.",
      singlish: "aayubowan.",
      tone: "polite"
    });

    const unspecifiedEntry: OfflinePhraseEntry = {
      id: "undefined_register_sample",
      category: "general",
      sinhala: "කොහොමද?",
      singlish: "kohomada?",
      english: "How are you?"
    };
    expect(phraseEntryToSuggestedReply(unspecifiedEntry).tone).toBe("polite");
  });
});

describe("Phase 5 SettingsScreen model switcher & PhrasebookDrawer wiring", () => {
  it("renders manifest models and wires setActiveSttModel and setActiveTranslateModel in SettingsScreen", async () => {
    const src = await readFile(
      path.resolve("src/components/SettingsScreen.tsx"),
      "utf8"
    );
    expect(src).toContain("offlineOverview?.manifest.models");
    expect(src).toContain("translateOverview?.manifest.models");
    expect(src).toContain("offlineSttManager.setActiveSttModel(model.id)");
    expect(src).toContain("offlineTranslateManager.setActiveTranslateModel(model.id)");
    expect(src).toContain("Set active");
    expect(src).toContain("Active");
  });

  it("wires Phrasebook button in ConversationScreen and PhrasebookDrawer in App.tsx", async () => {
    const convSrc = await readFile(
      path.resolve("src/components/ConversationScreen.tsx"),
      "utf8"
    );
    expect(convSrc).toContain("onOpenPhrasebook: () => void;");
    expect(convSrc).toContain("onClick={onOpenPhrasebook}");
    expect(convSrc).toContain("<span>Phrasebook</span>");

    const appSrc = await readFile(path.resolve("src/App.tsx"), "utf8");
    expect(appSrc).toContain('import { PhrasebookDrawer } from "./components/PhrasebookDrawer";');
    expect(appSrc).toContain("onOpenPhrasebook={() => setShowPhrasebook(true)}");
    expect(appSrc).toContain("<PhrasebookDrawer");
    expect(appSrc).toContain("onSelectPhrase={handleSelectSuggestedReply}");
  });

  it("wires error handling, active model badges, and drawer reset/preset props", async () => {
    const settingsSrc = await readFile(
      path.resolve("src/components/SettingsScreen.tsx"),
      "utf8"
    );
    expect(settingsSrc).toContain("handleSelectActiveSttModel");
    expect(settingsSrc).toContain("handleSelectActiveTranslateModel");
    expect(settingsSrc).toContain("Could not switch active STT model.");
    expect(settingsSrc).toContain("Could not switch active translation model.");
    expect(settingsSrc).toContain("installedFiles");

    const appSrc = await readFile(path.resolve("src/App.tsx"), "utf8");
    expect(appSrc).toContain("const [showPhrasebook, setShowPhrasebook] = useState(false);");
    expect(appSrc).toContain("setShowPhrasebook(false);");
    expect(appSrc).toContain("initialCategory={activeConversation.presetId ?? \"all\"}");
    expect(appSrc).toContain("showSinglish={settings.showSinglish}");
    expect(appSrc).toContain("setScreen(\"reply\");");
  });

  it("wires Escape-to-close and ReplyComposer handoff in PhrasebookDrawer", async () => {
    const drawerSrc = await readFile(
      path.resolve("src/components/PhrasebookDrawer.tsx"),
      "utf8"
    );
    expect(drawerSrc).toContain('e.key === "Escape"');
    expect(drawerSrc).toContain("onSelectPhrase(phraseEntryToSuggestedReply(entry));");
    expect(drawerSrc).toContain("onClose();");
  });
});

describe("Phase 5 Android native reliability & Capacitor TTS fallback", () => {
  afterEach(() => {
    stopSpeaking(null, null);
    vi.unstubAllGlobals();
  });

  it("uses SinhalineTts fallback when Web Speech has no Sinhala voice and tracks speaking state", async () => {
    const emptySynth: SpeechSynthesisLike = {
      getVoices: () => [{ name: "English US", lang: "en-US" }],
      speak: vi.fn(),
      cancel: vi.fn()
    };

    let resolveSpeak!: (val: { completed?: boolean }) => void;
    const nativeTts: SinhalineTtsPluginLike = {
      getStatus: vi.fn(async () => ({
        supported: true,
        hasSinhalaVoice: true,
        voiceName: "si-lk-x-sfg-local",
        lang: "si-LK"
      })),
      speak: vi.fn(
        () =>
          new Promise<{ completed?: boolean }>((resolve) => {
            resolveSpeak = resolve;
          })
      ),
      stop: vi.fn(async () => ({ stopped: true }))
    };

    vi.stubGlobal("window", {
      Capacitor: {
        isNativePlatform: () => true,
        Plugins: {
          SinhalineTts: nativeTts
        }
      }
    });

    const refreshed = await refreshNativeSinhalaTtsStatus(nativeTts);
    expect(refreshed?.hasSinhalaVoice).toBe(true);
    expect(refreshed?.voiceName).toBe("si-lk-x-sfg-local");

    const status = getSinhalaTtsStatus(emptySynth, nativeTts);
    expect(status.supported).toBe(true);
    expect(status.hasSinhalaVoice).toBe(true);
    expect(status.voice?.lang).toBe("si-LK");

    vi.useFakeTimers();
    try {
      let ended = false;
      const result = speakSinhala("ආයුබෝවන්", {
        synth: emptySynth,
        nativePlugin: nativeTts,
        onEnd: () => {
          ended = true;
        }
      });

      expect(result).toEqual({ ok: true, voiceName: "si-lk-x-sfg-local" });
      expect(nativeTts.speak).toHaveBeenCalledWith(
        expect.objectContaining({
          text: "ආයුබෝවන්",
          rate: 0.92,
          pitch: 1.0
        })
      );
      expect(isTtsSpeaking()).toBe(true);

      resolveSpeak({ completed: true });
      await vi.waitFor(() => {
        expect(ended).toBe(true);
      });
      vi.advanceTimersByTime(300);
      expect(isTtsSpeaking()).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops active native TTS playback cleanly and resets speaking state", () => {
    vi.useFakeTimers();
    try {
      const nativeTts: SinhalineTtsPluginLike = {
        getStatus: vi.fn(async () => ({
          supported: true,
          hasSinhalaVoice: true,
          voiceName: "si-LK",
          lang: "si-LK"
        })),
        speak: vi.fn(() => new Promise<{ completed?: boolean }>(() => {})),
        stop: vi.fn(async () => ({ stopped: true }))
      };

      const res = speakSinhala("කීයද?", {
        synth: null,
        nativePlugin: nativeTts
      });
      expect(res.ok).toBe(true);
      expect(isTtsSpeaking()).toBe(true);

      stopSpeaking(null, nativeTts);
      expect(nativeTts.stop).toHaveBeenCalledTimes(1);
      vi.advanceTimersByTime(300);
      expect(isTtsSpeaking()).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("verifies download cancellation, Range resume, trimMemory, and SinhalineTts native wiring", async () => {
    const sttSrc = await readFile(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/stt/SinhalineOfflineSttPlugin.kt"),
      "utf8"
    );
    const translateSrc = await readFile(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/translate/SinhalineOfflineTranslatePlugin.kt"),
      "utf8"
    );
    const mainActivitySrc = await readFile(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/MainActivity.java"),
      "utf8"
    );
    const ttsPluginSrc = await readFile(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/tts/SinhalineTtsPlugin.kt"),
      "utf8"
    );

    for (const pluginSrc of [sttSrc, translateSrc]) {
      expect(pluginSrc).toContain("downloadCancelled");
      expect(pluginSrc).toContain("AtomicBoolean");
      expect(pluginSrc).toContain("fun cancelDownload(call: PluginCall)");
      expect(pluginSrc).toContain("Range");
      expect(pluginSrc).toContain("bytes=");
      expect(pluginSrc).toContain("HttpURLConnection.HTTP_PARTIAL");
      expect(pluginSrc).toContain("FileOutputStream(partFile, appendMode)");
      expect(pluginSrc).toContain("computeSha256(partFile)");
      expect(pluginSrc).toContain("fun onTrimMemory(level: Int)");
      expect(pluginSrc).toContain("ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW");
    }

    expect(sttSrc).toContain("releaseContextLocked()");
    expect(translateSrc).toContain("unloadLocked()");

    expect(mainActivitySrc).toContain("onTrimMemory(int level)");
    expect(mainActivitySrc).toContain("onLowMemory()");
    expect(mainActivitySrc).toContain("getBridge()");
    expect(mainActivitySrc).toContain("SinhalineTtsPlugin.class");

    expect(ttsPluginSrc).toContain('@CapacitorPlugin(name = "SinhalineTts")');
    expect(ttsPluginSrc).toContain("fun getStatus(call: PluginCall)");
    expect(ttsPluginSrc).toContain("fun speak(call: PluginCall)");
    expect(ttsPluginSrc).toContain("fun stop(call: PluginCall)");
    expect(ttsPluginSrc).toContain('"si"');
    expect(ttsPluginSrc).toContain('"LK"');
  });

  it("covers HTTP Range resume, 200 fallback, and SHA-256 mismatch cleanup logic in Kotlin plugins", async () => {
    const sttSrc = await readFile(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/stt/SinhalineOfflineSttPlugin.kt"),
      "utf8"
    );
    const translateSrc = await readFile(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/translate/SinhalineOfflineTranslatePlugin.kt"),
      "utf8"
    );

    for (const src of [sttSrc, translateSrc]) {
      // Existing .part byte length is checked and sent via Range header
      expect(src).toContain('val existingBytes = if (partFile.exists() && partFile.isFile) partFile.length() else 0L');
      expect(src).toContain('setRequestProperty("Range", "bytes=$existingBytes-")');
      // 206 Partial Content appends; 200 OK resets offset to 0 without appending
      expect(src).toContain("val appendMode = (code == HttpURLConnection.HTTP_PARTIAL) && existingBytes > 0L");
      expect(src).toContain("val baseOffset = if (appendMode) existingBytes else 0L");
      expect(src).toContain("val totalBytes = if (contentLen > 0L) baseOffset + contentLen else -1L");
      // Full .part file is hashed and deleted only when expectedSha256 mismatches
      expect(src).toMatch(/val (actualSha|sha256) = computeSha256\(partFile\)/);
      expect(src).toMatch(/!expectedSha256\.isNullOrEmpty\(\) && (actualSha|sha256) != expectedSha256/);
      expect(src).toContain("partFile.delete()");
    }
  });

  it("handles native TTS status refresh, listener notifications, and error fallback cleanly", async () => {
    await refreshNativeSinhalaTtsStatus(null);
    expect(await refreshNativeSinhalaTtsStatus(null)).toBeNull();

    const listenersNotified: number[] = [];
    let count = 0;
    const unsubscribe = subscribeVoicesChanged(() => {
      count += 1;
      listenersNotified.push(count);
    }, null);

    let resolveStatus!: (val: {
      supported: boolean;
      hasSinhalaVoice: boolean;
      voiceName?: string;
      lang?: string;
    }) => void;
    const nativeTts: SinhalineTtsPluginLike = {
      getStatus: vi.fn(
        () =>
          new Promise<{
            supported: boolean;
            hasSinhalaVoice: boolean;
            voiceName?: string;
            lang?: string;
          }>((resolve) => {
            resolveStatus = resolve;
          })
      ),
      speak: vi.fn(async () => ({ completed: true })),
      stop: vi.fn(async () => ({ stopped: true }))
    };

    vi.stubGlobal("window", {
      Capacitor: {
        isNativePlatform: () => true,
        Plugins: {
          SinhalineTts: nativeTts
        }
      }
    });

    // Concurrent refreshes deduplicate against the in-flight getStatus() promise
    const p1 = refreshNativeSinhalaTtsStatus(nativeTts);
    const p2 = refreshNativeSinhalaTtsStatus(nativeTts);
    expect(nativeTts.getStatus).toHaveBeenCalledTimes(1);

    resolveStatus({
      supported: true,
      hasSinhalaVoice: false,
      voiceName: "",
      lang: ""
    });

    const [s1, s2] = await Promise.all([p1, p2]);
    expect(s1).toEqual({
      supported: true,
      hasSinhalaVoice: false,
      voice: null,
      voiceName: undefined
    });
    expect(s2).toEqual(s1);
    expect(listenersNotified).toEqual([1]);

    // When getStatus() rejects, refreshNativeSinhalaTtsStatus returns the last cached status
    const failingTts: SinhalineTtsPluginLike = {
      getStatus: vi.fn(async () => {
        throw new Error("TTS service unavailable");
      }),
      speak: vi.fn(async () => ({ completed: false })),
      stop: vi.fn(async () => ({ stopped: true }))
    };
    const fallbackStatus = await refreshNativeSinhalaTtsStatus(failingTts);
    expect(fallbackStatus).toEqual(s1);

    unsubscribe();
  });

  it("scopes stop state per native speak invocation across overlapping calls", async () => {
    vi.useFakeTimers();
    try {
      let resolveFirst!: (val: { completed?: boolean }) => void;
      let resolveSecond!: (val: { completed?: boolean }) => void;
      let callIndex = 0;

      const nativeTts: SinhalineTtsPluginLike = {
        getStatus: vi.fn(async () => ({
          supported: true,
          hasSinhalaVoice: true,
          voiceName: "si-LK",
          lang: "si-LK"
        })),
        speak: vi.fn(() => {
          callIndex += 1;
          if (callIndex === 1) {
            return new Promise<{ completed?: boolean }>((resolve) => {
              resolveFirst = resolve;
            });
          }
          return new Promise<{ completed?: boolean }>((resolve) => {
            resolveSecond = resolve;
          });
        }),
        stop: vi.fn(async () => ({ stopped: true }))
      };

      let firstEnded = false;
      let secondEnded = false;

      const r1 = speakSinhala("පළමු", {
        synth: null,
        nativePlugin: nativeTts,
        onEnd: () => {
          firstEnded = true;
        }
      });
      expect(r1.ok).toBe(true);

      // Stop first invocation, then immediately start a second invocation
      stopSpeaking(null, nativeTts);
      const r2 = speakSinhala("දෙවන", {
        synth: null,
        nativePlugin: nativeTts,
        onEnd: () => {
          secondEnded = true;
        }
      });
      expect(r2.ok).toBe(true);
      expect(isTtsSpeaking()).toBe(true);

      // Late resolution of first call must not clear active speaking state of second call
      resolveFirst({ completed: true });
      await Promise.resolve();
      expect(firstEnded).toBe(true);
      expect(isTtsSpeaking()).toBe(true);

      // Resolution of second call completes playback and starts echo tail
      resolveSecond({ completed: true });
      await vi.waitFor(() => {
        expect(secondEnded).toBe(true);
      });
      vi.advanceTimersByTime(300);
      expect(isTtsSpeaking()).toBe(false);
    } finally {
      vi.useRealTimers();
    }
  });

  it("delegates cancelDownload() on OfflineSttModelManager and handles optional plugin method", async () => {
    const cancelFn = vi.fn(async () => ({ cancelled: true }));
    const pluginWithCancel = {
      cancelDownload: cancelFn
    } as unknown as SinhalineOfflineSttPlugin;
    const sttManager = new OfflineSttModelManager(pluginWithCancel);
    await sttManager.cancelDownload();
    expect(cancelFn).toHaveBeenCalledTimes(1);

    const pluginWithoutCancel = {} as unknown as SinhalineOfflineSttPlugin;
    const sttManagerFallback = new OfflineSttModelManager(pluginWithoutCancel);
    await expect(sttManagerFallback.cancelDownload()).resolves.toBeUndefined();
  });

  it("delegates cancelDownload() on OfflineTranslateModelManager and handles optional plugin method", async () => {
    const cancelFn = vi.fn(async () => ({ cancelled: true }));
    const pluginWithCancel = {
      cancelDownload: cancelFn
    } as unknown as SinhalineOfflineTranslatePlugin;
    const translateManager = new OfflineTranslateModelManager(pluginWithCancel);
    await translateManager.cancelDownload();
    expect(cancelFn).toHaveBeenCalledTimes(1);

    const pluginWithoutCancel = {} as unknown as SinhalineOfflineTranslatePlugin;
    const translateManagerFallback = new OfflineTranslateModelManager(pluginWithoutCancel);
    await expect(translateManagerFallback.cancelDownload()).resolves.toBeUndefined();
  });
});
