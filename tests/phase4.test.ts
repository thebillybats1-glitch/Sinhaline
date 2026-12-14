import { readFile } from "node:fs/promises";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import { SuggestedReplySchema } from "../shared/schemas.js";
import { triggerHaptic } from "../src/lib/haptics.js";
import { CONVERSATION_PRESETS, getPresetById } from "../src/lib/presets.js";
import {
  findSinhalaVoice,
  NO_SINHALA_VOICE_MESSAGE,
  speakSinhala,
  stopSpeaking,
  type SpeechSynthesisLike,
  type SpeechUtteranceLike,
  type TtsVoiceLike
} from "../src/lib/tts.js";

function readPngDimensions(buf: Buffer): { width: number; height: number } {
  const magic = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  expect(buf.subarray(0, 8)).toEqual(magic);
  expect(buf.subarray(12, 16).toString("ascii")).toBe("IHDR");
  return {
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20)
  };
}

describe("Phase 4 conversation presets", () => {
  it("provides all 5 real-world presets with valid Sinhala starter chips", () => {
    expect(CONVERSATION_PRESETS.map((p) => p.id)).toEqual([
      "tuktuk",
      "cafe",
      "landlord",
      "shop",
      "directions"
    ]);

    for (const preset of CONVERSATION_PRESETS) {
      expect(preset.title.trim().length).toBeGreaterThan(2);
      expect(preset.note.trim().length).toBeGreaterThan(10);
      expect(preset.starterReplies).toHaveLength(3);
      for (const chip of preset.starterReplies) {
        expect(SuggestedReplySchema.safeParse(chip).success).toBe(true);
        // Contains Sinhala Unicode block characters (\u0D80-\u0DFF)
        expect(/[\u0D80-\u0DFF]/.test(chip.sinhala)).toBe(true);
      }
      expect(getPresetById(preset.id)?.id).toBe(preset.id);
    }
  });
});

describe("Phase 4 Sinhala TTS helper", () => {
  it("prefers si-LK voice, supports si_LK / si, and ignores non-Sinhala voices", () => {
    const voices: TtsVoiceLike[] = [
      { name: "Google US English", lang: "en-US" },
      { name: "Sinhala Generic", lang: "si" },
      { name: "Google සිංහල", lang: "si_LK" }
    ];
    expect(findSinhalaVoice(voices)?.name).toBe("Google සිංහල");
    expect(findSinhalaVoice([{ name: "English", lang: "en-GB" }])).toBeNull();
  });

  it("returns a clear no-sinhala-voice error when only non-Sinhala voices exist", () => {
    const synth: SpeechSynthesisLike = {
      getVoices: () => [{ name: "English", lang: "en-US" }],
      speak: vi.fn(),
      cancel: vi.fn()
    };

    const res = speakSinhala("ආයුබෝවන්", { synth });
    expect(res).toEqual({
      ok: false,
      reason: "no-sinhala-voice",
      message: NO_SINHALA_VOICE_MESSAGE
    });
    expect(synth.speak).not.toHaveBeenCalled();
  });

  it("speaks with the si-LK voice and cancels cleanly", () => {
    const speak = vi.fn();
    const cancel = vi.fn();
    const synth: SpeechSynthesisLike = {
      getVoices: () => [{ name: "Sri Lanka Sinhala", lang: "si-LK" }],
      speak,
      cancel
    };

    const res = speakSinhala("කරුණාකරලා මෙතනින් නවත්තන්න.", {
      synth,
      createUtterance: () =>
        ({
          lang: "",
          rate: 1,
          pitch: 1,
          voice: null,
          onend: null,
          onerror: null
        }) satisfies SpeechUtteranceLike
    });

    expect(res).toEqual({ ok: true, voiceName: "Sri Lanka Sinhala" });
    expect(cancel).toHaveBeenCalledTimes(1);
    expect(speak).toHaveBeenCalledTimes(1);
    const spoken = speak.mock.calls[0]?.[0] as SpeechUtteranceLike;
    expect(spoken.lang).toBe("si-LK");
    expect(spoken.voice?.name).toBe("Sri Lanka Sinhala");

    stopSpeaking(synth);
    expect(cancel).toHaveBeenCalledTimes(2);
  });
});

describe("Phase 4 haptics & PWA configuration", () => {
  it("triggers navigator.vibrate safely when available and no-ops otherwise", () => {
    const vibrate = vi.fn(() => true);
    expect(triggerHaptic("start", { vibrate })).toBe(true);
    expect(triggerHaptic("stop", { vibrate })).toBe(true);
    expect(triggerHaptic("error", { vibrate })).toBe(true);
    expect(vibrate).toHaveBeenCalledTimes(3);
    expect(triggerHaptic("start", {})).toBe(false);
  });

  it("ships valid PNG app icons at required PWA dimensions", async () => {
    const expected: Array<[string, number, number]> = [
      ["public/pwa-192x192.png", 192, 192],
      ["public/pwa-512x512.png", 512, 512],
      ["public/pwa-maskable-512x512.png", 512, 512],
      ["public/apple-touch-icon.png", 180, 180]
    ];

    for (const [relPath, w, h] of expected) {
      const buf = await readFile(path.resolve(relPath));
      expect(readPngDimensions(buf)).toEqual({ width: w, height: h });
    }
  });

  it("keeps /api/* NetworkOnly in vite.config.ts and excluded from SPA rewrite in vercel.json", async () => {
    const viteRaw = await readFile(path.resolve("vite.config.ts"), "utf8");
    expect(viteRaw).toContain('handler: "NetworkOnly"');
    expect(viteRaw).toContain("navigateFallbackDenylist: [/^\\/api\\//]");
    expect(viteRaw).toContain("pwa-maskable-512x512.png");

    const vercelRaw = await readFile(path.resolve("vercel.json"), "utf8");
    const vercelJson = JSON.parse(vercelRaw) as {
      rewrites: Array<{ source: string; destination: string }>;
    };
    const rewriteSource = vercelJson.rewrites[0]?.source ?? "";
    expect(rewriteSource).toContain("sw\\.js");
    expect(rewriteSource).toContain("manifest\\.webmanifest");
    expect(rewriteSource).toContain("api/");
  });

  it("hardens ConversationScreen and SettingsScreen lifecycle & state updates", async () => {
    const conversationSrc = await readFile(
      path.resolve("src/components/ConversationScreen.tsx"),
      "utf8"
    );
    expect(conversationSrc).toContain("startingRecordingRef");
    expect(conversationSrc).toContain("mountedRef");
    expect(conversationSrc).toContain("rec.cancel()");
    expect(conversationSrc).toContain("finishHoldRef.current()");
    expect(conversationSrc).toContain("result.blob.size >= 200");
    expect(conversationSrc).toContain("await onSubmitTypedSinhala(cleaned)");

    const settingsSrc = await readFile(
      path.resolve("src/components/SettingsScreen.tsx"),
      "utf8"
    );
    expect(settingsSrc).toContain("mountedRef");
    expect(settingsSrc).toContain("onPromptInstall().catch(() => {})");
    expect(settingsSrc).toContain("sttModelBusy");
    expect(settingsSrc).toContain("translateModelBusy");
    expect(settingsSrc).toContain("translateOverview.backendNote");
    expect(settingsSrc).toContain("offlineTranslateManager.deleteTranslateModel");
    expect(settingsSrc).toContain("handleLoadOrUnloadTranslateModel");
    expect(settingsSrc).toContain("offlineTranslateManager.loadActiveModel()");
    expect(settingsSrc).toContain("Loaded in memory");
    expect(settingsSrc).toContain("onUpdateSettings((prev) => ({ ...prev, ...patch }))");

    const replySrc = await readFile(
      path.resolve("src/components/ReplyComposer.tsx"),
      "utf8"
    );
    expect(replySrc).toContain("mountedRef");
    expect(replySrc).toContain("requestIdRef");
    expect(replySrc).toContain("requestIdRef.current !== requestId");
    expect(replySrc).toContain("abortControllerRef");
    expect(replySrc).toContain("abortInFlight()");
    expect(replySrc).toContain("onGenerateSinhala(trimmed, targetReg, controller?.signal)");
    expect(replySrc).toContain("allowWhileBusy: true");

    const turnDetailSrc = await readFile(
      path.resolve("src/components/TurnDetailSheet.tsx"),
      "utf8"
    );
    expect(turnDetailSrc).toContain("errorMessage?: string | null");
    expect(turnDetailSrc).toContain('role="alert"');

    const appSrc = await readFile(path.resolve("src/App.tsx"), "utf8");
    expect(appSrc).toContain("errorMessage={errorState?.message ?? null}");
    expect(appSrc).toContain("activeRequestControllerRef");
    expect(appSrc).toContain("busyTokenRef");
    expect(appSrc).toContain("cancelConversationRequests()");
    expect(appSrc).toContain("signal: controller?.signal");
    expect(appSrc).toContain("controller?.abort()");
  });
});
