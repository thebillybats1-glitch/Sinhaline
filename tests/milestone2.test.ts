import { describe, expect, it, beforeEach } from "vitest";
import {
  DEFAULT_LIVE_SCENARIO,
  LIVE_SCENARIO_PRESETS,
  getLiveScenarioPreset,
  isLiveScenarioId,
  toNativeScenarioOptions
} from "../src/lib/presets";
import { DEFAULT_SETTINGS, loadSettings, saveSettings } from "../src/lib/storage";
import {
  base64WavToBlob,
  isNativeLiveAudioAvailable,
  syncLiveScenarioPreset
} from "../src/lib/native-live-audio";

describe("Milestone 2: Live Scenario Presets & Native Bridge", () => {
  beforeEach(() => {
    const store = new Map<string, string>();
    Object.defineProperty(globalThis, "localStorage", {
      value: {
        getItem: (key: string) => store.get(key) ?? null,
        setItem: (key: string, val: string) => {
          store.set(key, val);
        },
        removeItem: (key: string) => {
          store.delete(key);
        },
        clear: () => {
          store.clear();
        }
      },
      configurable: true
    });
  });

  it("defines cafeteria (default), quiet_1on1, and lecture scenario presets", () => {
    expect(DEFAULT_LIVE_SCENARIO).toBe("cafeteria");
    expect(LIVE_SCENARIO_PRESETS.map((p) => p.id)).toEqual([
      "cafeteria",
      "quiet_1on1",
      "lecture"
    ]);

    const cafeteria = getLiveScenarioPreset("cafeteria");
    expect(cafeteria.denoiserMode).toBe("on");
    expect(cafeteria.minSilenceMs).toBeGreaterThanOrEqual(250);
    expect(cafeteria.minSilenceMs).toBeLessThanOrEqual(350);
    expect(cafeteria.maxSpeakers).toBe(6);
    expect(cafeteria.clusterThreshold).toBeGreaterThanOrEqual(0.55);
    expect(cafeteria.clusterThreshold).toBeLessThanOrEqual(0.65);

    const quiet = getLiveScenarioPreset("quiet_1on1");
    expect(quiet.denoiserMode).toBe("off");
    expect(quiet.minSilenceMs).toBeGreaterThanOrEqual(600);
    expect(quiet.minSilenceMs).toBeLessThanOrEqual(800);
    expect(quiet.maxSpeakers).toBe(2);

    const lecture = getLiveScenarioPreset("lecture");
    expect(lecture.denoiserMode).toBe("light");
    expect(lecture.minSilenceMs).toBe(900);
    expect(lecture.maxSpeakers).toBe(1);
  });

  it("falls back to cafeteria for unknown scenario IDs and converts to native sync options", () => {
    expect(isLiveScenarioId("cafeteria")).toBe(true);
    expect(isLiveScenarioId("quiet_1on1")).toBe(true);
    expect(isLiveScenarioId("lecture")).toBe(true);
    expect(isLiveScenarioId("unknown")).toBe(false);

    expect(getLiveScenarioPreset("unknown").id).toBe("cafeteria");
    expect(getLiveScenarioPreset(undefined).id).toBe("cafeteria");

    expect(toNativeScenarioOptions("lecture")).toEqual({
      scenario: "lecture",
      denoiserMode: "light",
      minSilenceMs: 900,
      maxSpeakers: 1,
      clusterThreshold: 0.5
    });
  });

  it("persists and validates liveScenario in AppSettings with cafeteria default", () => {
    expect(DEFAULT_SETTINGS.liveScenario).toBe("cafeteria");
    expect(loadSettings().liveScenario).toBe("cafeteria");

    saveSettings({ ...DEFAULT_SETTINGS, liveScenario: "quiet_1on1" });
    expect(loadSettings().liveScenario).toBe("quiet_1on1");

    localStorage.setItem("st_settings_v1", JSON.stringify({ liveScenario: "invalid_mode" }));
    expect(loadSettings().liveScenario).toBe("cafeteria");
  });

  it("safely no-ops native scenario sync in non-Android environments and decodes WAV base64", async () => {
    expect(isNativeLiveAudioAvailable()).toBe(false);
    const res = await syncLiveScenarioPreset("cafeteria");
    expect(res).toEqual({ synced: false, scenario: "cafeteria" });

    const blob = base64WavToBlob(Buffer.from("RIFF").toString("base64"));
    expect(blob.type).toBe("audio/wav");
    expect(blob.size).toBe(4);
  });
});
