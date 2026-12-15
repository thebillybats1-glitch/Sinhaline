import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { runCafeteriaBenchmark } from "../bench/cafeteria.js";
import {
  buildFineTunePackZip,
  buildGemmaJsonl,
  buildWhisperJsonl,
  crc32
} from "../src/lib/finetune-exporter.js";
import type { UtteranceClip } from "../src/lib/native-live-audio.js";

function makeClip(overrides: Partial<UtteranceClip> = {}): UtteranceClip {
  return {
    id: "clip_1",
    sessionId: "sess_1",
    speakerLabel: "Male 1",
    scenario: "cafeteria",
    createdAt: 1_700_000_000_000,
    durationMs: 1450,
    rawWavPath: "/data/user/0/lk.sinhaline.app/files/vault/audio/clip_1.wav",
    whisperTranscript: "මචං කඩේට යමු",
    gemmaTranslation: "Bro, let's go to the canteen.",
    correctedTranscript: "",
    correctedTranslation: "",
    verificationStatus: "verified",
    latencyJson: JSON.stringify({
      audio_end_ms: 1000,
      stt_done_ms: 1400,
      translate_done_ms: 1900,
      total_e2e_ms: 900
    }),
    ...overrides
  };
}

describe("Milestone 4: Fine-Tune ZIP/JSONL Pack Exporter, Minimal UI Controls & Cafeteria Benchmark", () => {
  it("builds valid Whisper + Gemma JSONL rows and a standard ZIP archive protecting unverified exclusion", () => {
    const verifiedClip = makeClip({ id: "clip_verified", verificationStatus: "verified" });
    const editedClip = makeClip({
      id: "clip_edited",
      speakerLabel: "Female 1",
      correctedTranscript: "අවුලක් නෑ මචං",
      correctedTranslation: "No worries bro.",
      verificationStatus: "edited"
    });
    const unverifiedClip = makeClip({
      id: "clip_unverified",
      verificationStatus: "unverified"
    });

    const audioMap = new Map<string, Uint8Array>([
      ["clip_verified", new TextEncoder().encode("RIFF-WAV-1")],
      ["clip_edited", new TextEncoder().encode("RIFF-WAV-2")]
    ]);

    const pack = buildFineTunePackZip({
      clips: [verifiedClip, editedClip, unverifiedClip],
      audioByClipId: audioMap,
      onlyVerifiedOrEdited: true,
      exportedAtMs: 1_700_000_123_000
    });

    expect(pack.manifest.clipCount).toBe(2);
    expect(pack.manifest.whisperRows).toBe(2);
    expect(pack.manifest.gemmaRows).toBe(2);
    expect(pack.manifest.audioFilesIncluded).toBe(2);
    expect(pack.manifest.scenarioBreakdown).toEqual({ cafeteria: 2 });

    // Standard ZIP local file header signature (PK\x03\x04) & EOCD (PK\x05\x06)
    expect(pack.zipBytes[0]).toBe(0x50);
    expect(pack.zipBytes[1]).toBe(0x4b);
    expect(pack.zipBytes[2]).toBe(0x03);
    expect(pack.zipBytes[3]).toBe(0x04);
    const eocdOffset = pack.zipBytes.length - 22;
    expect(pack.zipBytes[eocdOffset]).toBe(0x50);
    expect(pack.zipBytes[eocdOffset + 1]).toBe(0x4b);
    expect(pack.zipBytes[eocdOffset + 2]).toBe(0x05);
    expect(pack.zipBytes[eocdOffset + 3]).toBe(0x06);

    // Edited clip should use corrected transcript & translation
    const whisperRows = buildWhisperJsonl([editedClip], new Set(["clip_edited"])).rows;
    expect(whisperRows[0]?.text).toBe("අවුලක් නෑ මචං");
    expect(whisperRows[0]?.audio_path).toBe("audio/clip_edited.wav");

    const gemmaRows = buildGemmaJsonl([editedClip]).rows;
    expect(gemmaRows[0]?.source_sinhala).toBe("අවුලක් නෑ මචං");
    expect(gemmaRows[0]?.target_english).toBe("No worries bro.");
    expect(gemmaRows[0]?.messages).toHaveLength(3);

    // Known IEEE 802.3 CRC-32 check value for "123456789" is 0xcbf43926
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
  });

  it("wires Android native FineTunePackExporter + FileProvider share in LiveAudioDiarizerPlugin", () => {
    const exporterSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/live/FineTunePackExporter.kt"),
      "utf8"
    );
    expect(exporterSrc).toContain("ZipOutputStream");
    expect(exporterSrc).toContain('"whisper_finetune.jsonl"');
    expect(exporterSrc).toContain('"gemma_finetune.jsonl"');
    expect(exporterSrc).toContain('"manifest.json"');

    const pluginSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/live/LiveAudioDiarizerPlugin.kt"),
      "utf8"
    );
    expect(pluginSrc).toContain("fun exportFineTunePack(call: PluginCall)");
    expect(pluginSrc).toContain("fun shareFineTunePack(call: PluginCall)");
    expect(pluginSrc).toContain("FileProvider.getUriForFile");
  });

  it("exposes minimal Milestone 4 controls in TurnDetailSheet, PhrasebookDrawer, and ConversationScreen", () => {
    const turnSheetSrc = fs.readFileSync(
      path.resolve("src/components/TurnDetailSheet.tsx"),
      "utf8"
    );
    expect(turnSheetSrc).toContain("onVerifyClip?:");
    expect(turnSheetSrc).toContain("onPlayRawClip?:");
    expect(turnSheetSrc).toContain("onSaveAsUserSlang?:");
    expect(turnSheetSrc).toContain("Verify Clip");
    expect(turnSheetSrc).toContain("Save Slang");

    const drawerSrc = fs.readFileSync(
      path.resolve("src/components/PhrasebookDrawer.tsx"),
      "utf8"
    );
    expect(drawerSrc).toContain("userSlangEntries?:");
    expect(drawerSrc).toContain("onAddUserSlang?:");
    expect(drawerSrc).toContain("Add Slang");
    expect(drawerSrc).toContain("My Slang Memory");

    const convSrc = fs.readFileSync(
      path.resolve("src/components/ConversationScreen.tsx"),
      "utf8"
    );
    expect(convSrc).toContain("onChangeLiveScenario?:");
    expect(convSrc).toContain("onCatchLast15s?:");
    expect(convSrc).toContain("onExportFineTunePack?:");
    expect(convSrc).toContain("Catch 15s");
    expect(convSrc).toContain("Export Pack");

    const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf8");
    expect(appSrc).toContain("serializeSttAndTranslate:");
    expect(appSrc).toContain("persistClipLatencyTelemetry(clipId, telemetry)");
    expect(appSrc).toContain("startNativeLiveSessionWithPreset");
    expect(appSrc).toContain("onChangeLiveScenario={handleChangeLiveScenario}");
    expect(appSrc).toContain("onCatchLast15s={handleCatchLast15s}");
    expect(appSrc).toContain("onExportFineTunePack={handleExportFineTunePack}");
    expect(appSrc).toContain("onPlayRawClip={handlePlayRawClip}");
    expect(appSrc).toContain("onVerifyClip={handleVerifyClip}");
    expect(appSrc).toContain("onSaveAsUserSlang={handleAddUserSlang}");
    expect(appSrc).toContain("onAddUserSlang={handleAddUserSlang}");
    expect(appSrc).toContain("onDeleteUserSlang={handleDeleteUserSlang}");
  });

  it("passes the cafeteria offline-first benchmark with zero heavy-model overlap and valid ZIP export", async () => {
    const report = await runCafeteriaBenchmark();
    expect(report.presetValid).toBe(true);
    expect(report.serializedOverlapCount).toBe(0);
    expect(report.slangHitRate).toBe(1);
    expect(report.fineTunePackValid).toBe(true);
    expect(report.passed).toBe(true);
  });
});
