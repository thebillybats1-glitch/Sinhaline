import { Capacitor, registerPlugin, type PluginListenerHandle } from "@capacitor/core";
import type {
  DenoiserMode,
  LiveScenarioId,
  UtteranceLatencyTelemetry
} from "../../shared/types";
import { toNativeScenarioOptions } from "./presets";

export type { DenoiserMode, LiveScenarioId, UtteranceLatencyTelemetry };

export type ClipVerificationStatus = "unverified" | "verified" | "edited";

export interface SpeakerClusterInfo {
  clusterId: string;
  label: string;
  turnCount: number;
  medianF0Hz?: number;
  isCustomLabel: boolean;
}

export interface FineTunePackExportResult {
  path: string;
  filename: string;
  clipCount: number;
  whisperRows: number;
  gemmaRows: number;
  audioFilesIncluded: number;
  sizeBytes: number;
  contentUri?: string;
}

export interface UtteranceClip {
  id: string;
  sessionId: string;
  speakerLabel: string;
  scenario: string;
  createdAt: number;
  durationMs: number;
  rawWavPath: string;
  whisperTranscript: string;
  gemmaTranslation: string;
  correctedTranscript: string;
  correctedTranslation: string;
  verificationStatus: ClipVerificationStatus;
  latencyJson: string;
}

export interface NativeLiveSegmentEvent extends UtteranceClip {
  audioBase64: string;
  reason: "silence" | "max_length" | "manual_flush" | "catch_15s";
  audioEndMs: number;
  clusterId?: string;
}

export interface NativeLiveTelemetryEvent {
  level: number;
  isSpeaking: boolean;
  activeSpeechMs: number;
  bufferedMs: number;
  paused: boolean;
  scenario: string;
  audioSource: string;
  bluetoothRouted: boolean;
  denoiserActive?: boolean;
  denoiserBackend?: string;
  vadBackend?: string;
  diarizerBackend?: string;
}

export interface NativeLiveStateEvent {
  running: boolean;
  paused: boolean;
  sessionId: string;
  scenario: string;
}

export interface NativeLiveStatus {
  supported: boolean;
  running: boolean;
  paused: boolean;
  sessionId: string;
  scenario: string;
  audioSource: string;
  bluetoothRouted: boolean;
  bufferedMs: number;
  hasMicPermission: boolean;
  vaultBytes: number;
  unverifiedClips: number;
  denoiserActive?: boolean;
  denoiserBackend?: string;
  vadBackend?: string;
  diarizerBackend?: string;
  clusters?: SpeakerClusterInfo[];
}

export interface LiveAudioDiarizerPluginInterface {
  getStatus(): Promise<NativeLiveStatus>;
  startSession(options?: {
    scenario?: LiveScenarioId;
    preferBluetoothMic?: boolean;
    sessionId?: string;
    denoiserMode?: DenoiserMode;
    minSilenceMs?: number;
    maxSpeakers?: number;
    clusterThreshold?: number;
  }): Promise<{ started: boolean; sessionId: string; scenario: string }>;
  pauseSession(): Promise<{ paused: boolean }>;
  resumeSession(): Promise<{ paused: boolean }>;
  stopSession(): Promise<{ stopped: boolean }>;
  setScenario(options: {
    scenario: LiveScenarioId;
    denoiserMode?: DenoiserMode;
    minSilenceMs?: number;
    maxSpeakers?: number;
    clusterThreshold?: number;
  }): Promise<{ scenario: string }>;
  renameSpeakerCluster(options: {
    clusterId: string;
    label: string;
    sessionId?: string;
  }): Promise<{
    clusterId: string;
    oldLabel: string;
    label: string;
    updatedClips: number;
  }>;
  listSpeakerClusters(): Promise<{ clusters: SpeakerClusterInfo[] }>;
  catchLast15s(options?: { seconds?: number }): Promise<NativeLiveSegmentEvent>;
  listClips(options?: {
    sessionId?: string;
    verificationStatus?: ClipVerificationStatus;
    limit?: number;
  }): Promise<{ clips: UtteranceClip[] }>;
  getClip(options: { id: string }): Promise<UtteranceClip>;
  updateClip(options: {
    id: string;
    speakerLabel?: string;
    whisperTranscript?: string;
    gemmaTranslation?: string;
    correctedTranscript?: string;
    correctedTranslation?: string;
    verificationStatus?: ClipVerificationStatus;
    latencyJson?: string;
  }): Promise<{ updated: boolean; clip?: UtteranceClip }>;
  recordLatencyTelemetry(options: {
    id: string;
    audioEndMs: number;
    sttDoneMs?: number;
    translateDoneMs?: number;
    sttLatencyMs?: number;
    translateLatencyMs?: number;
    totalE2eMs?: number;
    sttEngine?: string;
    translationEngine?: string;
  }): Promise<{ updated: boolean; latencyJson: string; clip?: UtteranceClip }>;
  deleteClip(options: { id: string }): Promise<{ deleted: boolean; freedBytes: number }>;
  playClip(options: { id?: string; rawWavPath?: string }): Promise<{ playing: boolean; durationMs: number }>;
  stopClipPlayback(): Promise<{ stopped: boolean }>;
  cleanupVault(options?: {
    maxMb?: number;
    maxUnverifiedClips?: number;
  }): Promise<{ deletedClips: number; freedBytes: number; remainingBytes: number }>;
  exportFineTunePack(options?: {
    clipIds?: string[];
    onlyVerifiedOrEdited?: boolean;
  }): Promise<FineTunePackExportResult>;
  shareFineTunePack(options: {
    path: string;
  }): Promise<{ shared: boolean; contentUri: string }>;
  addListener(
    eventName: "liveSegment",
    listenerFunc: (event: NativeLiveSegmentEvent) => void
  ): Promise<PluginListenerHandle>;
  addListener(
    eventName: "liveTelemetry",
    listenerFunc: (event: NativeLiveTelemetryEvent) => void
  ): Promise<PluginListenerHandle>;
  addListener(
    eventName: "liveStateChanged",
    listenerFunc: (event: NativeLiveStateEvent) => void
  ): Promise<PluginListenerHandle>;
  addListener(
    eventName: "liveError",
    listenerFunc: (event: { message: string }) => void
  ): Promise<PluginListenerHandle>;
  addListener(
    eventName: "clipPlaybackEnded",
    listenerFunc: (event: { id: string; completed: boolean }) => void
  ): Promise<PluginListenerHandle>;
}

export const LiveAudioDiarizer = registerPlugin<LiveAudioDiarizerPluginInterface>(
  "LiveAudioDiarizer"
);

export function isNativeLiveAudioAvailable(): boolean {
  return Capacitor.isNativePlatform() && Capacitor.getPlatform() === "android";
}

/**
 * Syncs a scenario preset (`cafeteria`, `quiet_1on1`, `lecture`) and its
 * denoiser/VAD/diarization thresholds down to `LiveAudioDiarizerPlugin`.
 * Safe no-op on non-Android platforms.
 */
export async function syncLiveScenarioPreset(
  scenarioId: LiveScenarioId
): Promise<{ synced: boolean; scenario: LiveScenarioId }> {
  const options = toNativeScenarioOptions(scenarioId);
  if (!isNativeLiveAudioAvailable()) {
    return { synced: false, scenario: options.scenario };
  }
  await LiveAudioDiarizer.setScenario(options);
  return { synced: true, scenario: options.scenario };
}

/**
 * Starts a native Live Listen session with full scenario preset parameters synced.
 */
export async function startNativeLiveSessionWithPreset(options?: {
  scenario?: LiveScenarioId;
  preferBluetoothMic?: boolean;
  sessionId?: string;
}): Promise<{ started: boolean; sessionId: string; scenario: string }> {
  const presetOpts = toNativeScenarioOptions(options?.scenario);
  return LiveAudioDiarizer.startSession({
    ...presetOpts,
    preferBluetoothMic: options?.preferBluetoothMic ?? false,
    sessionId: options?.sessionId
  });
}

/**
 * Decodes a base64 WAV payload from native Android into a `Blob` (`audio/wav`)
 * for downstream STT or playback.
 */
export function base64WavToBlob(base64: string): Blob {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Blob([bytes], { type: "audio/wav" });
}

export function buildUtteranceLatencyTelemetry(params: {
  audioEndMs: number;
  sttDoneMs?: number;
  translateDoneMs?: number;
  sttLatencyMs?: number;
  translateLatencyMs?: number;
  sttEngine?: string;
  translationEngine?: string;
}): UtteranceLatencyTelemetry {
  const sttLatencyMs =
    params.sttLatencyMs ??
    (params.sttDoneMs !== undefined
      ? Math.max(0, params.sttDoneMs - params.audioEndMs)
      : undefined);
  const translateLatencyMs =
    params.translateLatencyMs ??
    (params.sttDoneMs !== undefined && params.translateDoneMs !== undefined
      ? Math.max(0, params.translateDoneMs - params.sttDoneMs)
      : undefined);
  const totalE2eMs =
    params.translateDoneMs !== undefined
      ? Math.max(0, params.translateDoneMs - params.audioEndMs)
      : undefined;

  return {
    audio_end_ms: params.audioEndMs,
    ...(params.sttDoneMs !== undefined ? { stt_done_ms: params.sttDoneMs } : {}),
    ...(params.translateDoneMs !== undefined
      ? { translate_done_ms: params.translateDoneMs }
      : {}),
    ...(sttLatencyMs !== undefined ? { stt_latency_ms: sttLatencyMs } : {}),
    ...(translateLatencyMs !== undefined
      ? { translate_latency_ms: translateLatencyMs }
      : {}),
    ...(totalE2eMs !== undefined ? { total_e2e_ms: totalE2eMs } : {}),
    ...(params.sttEngine ? { stt_engine: params.sttEngine } : {}),
    ...(params.translationEngine
      ? { translation_engine: params.translationEngine }
      : {})
  };
}

export function serializeLatencyTelemetry(
  telemetry: UtteranceLatencyTelemetry
): string {
  return JSON.stringify(telemetry);
}

export function parseLatencyTelemetry(
  raw: string | null | undefined
): UtteranceLatencyTelemetry | null {
  if (!raw || !raw.trim()) return null;
  try {
    const parsed = JSON.parse(raw) as Partial<UtteranceLatencyTelemetry>;
    if (typeof parsed.audio_end_ms !== "number" || !Number.isFinite(parsed.audio_end_ms)) {
      return null;
    }
    return {
      audio_end_ms: parsed.audio_end_ms,
      ...(typeof parsed.stt_done_ms === "number" ? { stt_done_ms: parsed.stt_done_ms } : {}),
      ...(typeof parsed.translate_done_ms === "number"
        ? { translate_done_ms: parsed.translate_done_ms }
        : {}),
      ...(typeof parsed.stt_latency_ms === "number"
        ? { stt_latency_ms: parsed.stt_latency_ms }
        : {}),
      ...(typeof parsed.translate_latency_ms === "number"
        ? { translate_latency_ms: parsed.translate_latency_ms }
        : {}),
      ...(typeof parsed.total_e2e_ms === "number"
        ? { total_e2e_ms: parsed.total_e2e_ms }
        : {}),
      ...(typeof parsed.stt_engine === "string" ? { stt_engine: parsed.stt_engine } : {}),
      ...(typeof parsed.translation_engine === "string"
        ? { translation_engine: parsed.translation_engine }
        : {})
    };
  } catch {
    return null;
  }
}

/**
 * Persists `audio_end_ms`, `stt_done_ms`, and `translate_done_ms` latency telemetry
 * to `UtteranceVaultStore` (`latency_json`) on Android. Safe no-op on non-Android platforms.
 */
export async function persistClipLatencyTelemetry(
  clipId: string,
  telemetry: UtteranceLatencyTelemetry
): Promise<{ persisted: boolean; latencyJson: string }> {
  const latencyJson = serializeLatencyTelemetry(telemetry);
  if (!isNativeLiveAudioAvailable() || !clipId.trim()) {
    return { persisted: false, latencyJson };
  }
  const res = await LiveAudioDiarizer.recordLatencyTelemetry({
    id: clipId.trim(),
    audioEndMs: telemetry.audio_end_ms,
    sttDoneMs: telemetry.stt_done_ms,
    translateDoneMs: telemetry.translate_done_ms,
    sttLatencyMs: telemetry.stt_latency_ms,
    translateLatencyMs: telemetry.translate_latency_ms,
    totalE2eMs: telemetry.total_e2e_ms,
    sttEngine: telemetry.stt_engine,
    translationEngine: telemetry.translation_engine
  });
  return { persisted: res.updated, latencyJson: res.latencyJson || latencyJson };
}
