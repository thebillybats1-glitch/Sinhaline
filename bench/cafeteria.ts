import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  clearUserSlangEntries,
  formatCombinedSlangHintsForPrompt,
  formatSpeakerContextPrompt,
  OfflineTranslationPipeline,
  upsertUserSlangEntry
} from "../lib/llm/offline/index.js";
import type { HistoryTurn, UtteranceLatencyTelemetry } from "../shared/types.js";
import { buildFineTunePackZip } from "../src/lib/finetune-exporter.js";
import type { LiveAudioSegment } from "../src/lib/live-audio.js";
import { LiveTurnQueue, type LiveListenTransport } from "../src/lib/live-queue.js";
import type { UtteranceClip } from "../src/lib/native-live-audio.js";
import { getLiveScenarioPreset } from "../src/lib/presets.js";

export interface CafeteriaUtteranceCase {
  id: string;
  speakerLabel: string;
  sinhala: string;
  expectedEnglishKeyword: string;
  simulatedSttMs: number;
  simulatedTranslateMs: number;
}

export const CAFETERIA_BENCH_CASES: readonly CafeteriaUtteranceCase[] = [
  {
    id: "caf_01",
    speakerLabel: "Male 1",
    sinhala: "මචං",
    expectedEnglishKeyword: "bro",
    simulatedSttMs: 18,
    simulatedTranslateMs: 22
  },
  {
    id: "caf_02",
    speakerLabel: "Female 1",
    sinhala: "අවුලක් නෑ",
    expectedEnglishKeyword: "no problem",
    simulatedSttMs: 20,
    simulatedTranslateMs: 24
  },
  {
    id: "caf_03",
    speakerLabel: "Male 2",
    sinhala: "සිරාවට",
    expectedEnglishKeyword: "seriously",
    simulatedSttMs: 16,
    simulatedTranslateMs: 20
  },
  {
    id: "caf_04",
    speakerLabel: "Female 1",
    sinhala: "එළ",
    expectedEnglishKeyword: "awesome",
    simulatedSttMs: 14,
    simulatedTranslateMs: 18
  },
  {
    id: "caf_05",
    speakerLabel: "Male 1",
    sinhala: "සීන් එක",
    expectedEnglishKeyword: "situation",
    simulatedSttMs: 19,
    simulatedTranslateMs: 23
  },
  {
    id: "caf_06",
    speakerLabel: "Male 2",
    sinhala: "කඩේ",
    expectedEnglishKeyword: "canteen",
    simulatedSttMs: 15,
    simulatedTranslateMs: 19
  }
];

export interface CafeteriaBenchReport {
  timestamp: string;
  scenario: string;
  presetValid: boolean;
  totalCases: number;
  serializedOverlapCount: number;
  slangHitCount: number;
  slangHitRate: number;
  p50E2eMs: number;
  p95E2eMs: number;
  fineTunePackValid: boolean;
  fineTuneZipBytes: number;
  passed: boolean;
  telemetry: UtteranceLatencyTelemetry[];
}

function percentile(values: readonly number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(
    sorted.length - 1,
    Math.max(0, Math.ceil((p / 100) * sorted.length) - 1)
  );
  return sorted[idx]!;
}

export async function runCafeteriaBenchmark(): Promise<CafeteriaBenchReport> {
  const preset = getLiveScenarioPreset("cafeteria");
  const presetValid =
    preset.id === "cafeteria" &&
    preset.denoiserMode === "on" &&
    preset.minSilenceMs >= 250 &&
    preset.minSilenceMs <= 350 &&
    preset.maxSpeakers === 6;

  clearUserSlangEntries();
  upsertUserSlangEntry({
    id: "bench_kade",
    sinhala: "කඩේ",
    singlish: "kade",
    variants: "kadee kadeta",
    english: "office canteen / tea shop",
    register: "casual",
    context: "Cafeteria benchmark custom slang"
  });

  const pipeline = new OfflineTranslationPipeline();
  const history: HistoryTurn[] = [];
  const telemetryList: UtteranceLatencyTelemetry[] = [];
  const exportedClips: UtteranceClip[] = [];
  const audioByClipId = new Map<string, Uint8Array>();

  let inFlightHeavyModels = 0;
  let maxConcurrentHeavyModels = 0;
  let slangHitCount = 0;

  const caseByClipId = new Map<string, CafeteriaUtteranceCase>(
    CAFETERIA_BENCH_CASES.map((c) => [c.id, c])
  );

  const transport: LiveListenTransport = {
    transcribe: async (segment) => {
      const benchCase = caseByClipId.get(segment.clipId ?? "");
      inFlightHeavyModels++;
      maxConcurrentHeavyModels = Math.max(maxConcurrentHeavyModels, inFlightHeavyModels);
      try {
        await new Promise((r) => setTimeout(r, benchCase?.simulatedSttMs ?? 15));
        return {
          text: benchCase?.sinhala ?? "",
          engine: "whisper-native",
          latencyMs: benchCase?.simulatedSttMs ?? 15,
          sttDoneMs: Date.now()
        };
      } finally {
        inFlightHeavyModels--;
      }
    },
    translateAndSuggest: async ({ sinhalaText, history: hist }) => {
      inFlightHeavyModels++;
      maxConcurrentHeavyModels = Math.max(maxConcurrentHeavyModels, inFlightHeavyModels);
      try {
        // Exercise 2-turn speaker context + prioritized slang hints formatting
        void formatSpeakerContextPrompt(hist, 2);
        void (await formatCombinedSlangHintsForPrompt(sinhalaText, 4));
        const res = await pipeline.translateAndSuggest({
          sinhalaText,
          history: hist.slice(-2),
          conversationNote: "Colombo cafeteria"
        });
        await new Promise((r) => setTimeout(r, 15));
        return {
          ...res,
          translateDoneMs: Date.now()
        };
      } finally {
        inFlightHeavyModels--;
      }
    }
  };

  let completed = 0;
  const donePromise = new Promise<void>((resolve) => {
    const queue = new LiveTurnQueue(
      transport,
      {
        getHistory: () => history.slice(-2),
        getConversationNote: () => "Colombo cafeteria",
        createPlaceholderTurn: () => {},
        updateTurnTranscribed: () => {},
        updateTurnTranslated: (turnId, translated) => {
          const benchCase = CAFETERIA_BENCH_CASES.find((c) => c.id === turnId);
          if (benchCase) {
            if (
              translated.englishText
                .toLowerCase()
                .includes(benchCase.expectedEnglishKeyword.toLowerCase())
            ) {
              slangHitCount++;
            }
            history.push({
              speaker: "them",
              speakerLabel: benchCase.speakerLabel,
              sinhalaText: benchCase.sinhala,
              englishText: translated.englishText
            });
            exportedClips.push({
              id: benchCase.id,
              sessionId: "bench_cafeteria_session",
              speakerLabel: benchCase.speakerLabel,
              scenario: "cafeteria",
              createdAt: Date.now(),
              durationMs: 1200,
              rawWavPath: `/vault/audio/${benchCase.id}.wav`,
              whisperTranscript: benchCase.sinhala,
              gemmaTranslation: translated.englishText,
              correctedTranscript: "",
              correctedTranslation: "",
              verificationStatus: "verified",
              latencyJson: ""
            });
            audioByClipId.set(benchCase.id, new TextEncoder().encode("RIFF0000WAVE"));
          }
          completed++;
          if (completed >= CAFETERIA_BENCH_CASES.length) {
            resolve();
          }
        },
        removeTurn: () => {},
        markTurnError: () => {
          completed++;
          if (completed >= CAFETERIA_BENCH_CASES.length) {
            resolve();
          }
        },
        onLatencyTelemetry: (_turnId, telemetry) => {
          if (telemetry.translate_done_ms !== undefined) {
            telemetryList.push(telemetry);
          }
        }
      },
      {
        serializeSttAndTranslate: true,
        maxPending: CAFETERIA_BENCH_CASES.length + 2,
        makeTurnId: (() => {
          let i = 0;
          return () => CAFETERIA_BENCH_CASES[i++]?.id ?? `extra_${i}`;
        })()
      }
    );

    for (const benchCase of CAFETERIA_BENCH_CASES) {
      const seg: LiveAudioSegment = {
        blob: new Blob([new Uint8Array(32)], { type: "audio/wav" }),
        mimeType: "audio/wav",
        durationMs: 1200,
        speechMs: 900,
        reason: "silence",
        audioEndMs: Date.now(),
        clipId: benchCase.id,
        speakerLabel: benchCase.speakerLabel
      };
      queue.enqueue(seg);
    }
  });

  await donePromise;
  clearUserSlangEntries();

  const pack = buildFineTunePackZip({
    clips: exportedClips,
    audioByClipId,
    onlyVerifiedOrEdited: true
  });
  const fineTunePackValid =
    pack.zipBytes.length > 64 &&
    pack.zipBytes[0] === 0x50 &&
    pack.zipBytes[1] === 0x4b &&
    pack.manifest.clipCount === CAFETERIA_BENCH_CASES.length &&
    pack.manifest.whisperRows === CAFETERIA_BENCH_CASES.length &&
    pack.manifest.gemmaRows === CAFETERIA_BENCH_CASES.length &&
    pack.manifest.audioFilesIncluded === CAFETERIA_BENCH_CASES.length;

  const e2eValues = telemetryList
    .map((t) => t.total_e2e_ms ?? 0)
    .filter((n) => Number.isFinite(n));

  const serializedOverlapCount = Math.max(0, maxConcurrentHeavyModels - 1);
  const slangHitRate =
    CAFETERIA_BENCH_CASES.length > 0
      ? slangHitCount / CAFETERIA_BENCH_CASES.length
      : 0;

  const passed =
    presetValid &&
    serializedOverlapCount === 0 &&
    slangHitRate >= 1 &&
    fineTunePackValid;

  return {
    timestamp: new Date().toISOString(),
    scenario: "cafeteria",
    presetValid,
    totalCases: CAFETERIA_BENCH_CASES.length,
    serializedOverlapCount,
    slangHitCount,
    slangHitRate,
    p50E2eMs: percentile(e2eValues, 50),
    p95E2eMs: percentile(e2eValues, 95),
    fineTunePackValid,
    fineTuneZipBytes: pack.zipBytes.length,
    passed,
    telemetry: telemetryList
  };
}

async function main() {
  const args = process.argv.slice(2);
  const asJson = args.includes("--json");
  const noWrite = args.includes("--no-write");
  const report = await runCafeteriaBenchmark();

  if (!noWrite) {
    const outDir = path.resolve("bench/results");
    await mkdir(outDir, { recursive: true });
    const outPath = path.join(outDir, "cafeteria-latest.json");
    await writeFile(outPath, JSON.stringify(report, null, 2), "utf8");
  }

  if (asJson) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log("Sinhaline Cafeteria Offline-First Benchmark");
    console.log("-------------------------------------------");
    console.log(`Scenario Preset Valid : ${report.presetValid ? "PASS" : "FAIL"}`);
    console.log(`Heavy Model Overlaps  : ${report.serializedOverlapCount} (target: 0)`);
    console.log(
      `Slang + User Hit Rate : ${report.slangHitCount}/${report.totalCases} (${Math.round(report.slangHitRate * 100)}%)`
    );
    console.log(`Latency E2E p50 / p95 : ${report.p50E2eMs}ms / ${report.p95E2eMs}ms`);
    console.log(
      `Fine-Tune ZIP Pack    : ${report.fineTunePackValid ? "PASS" : "FAIL"} (${report.fineTuneZipBytes} bytes)`
    );
    console.log(`Overall Status        : ${report.passed ? "PASS" : "FAIL"}`);
  }

  if (!report.passed) {
    process.exitCode = 1;
  }
}

const isEntrypoint =
  process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url;

if (isEntrypoint) {
  void main();
}
