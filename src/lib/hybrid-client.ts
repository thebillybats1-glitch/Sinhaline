import type {
  ConnectivityMode,
  HistoryTurn,
  InputMode,
  ReplyRegister,
  ToSinhalaResponse,
  TranscribeResponse,
  TranslateAndSuggestResponse
} from "../../shared/types";
import {
  isNetworkUnreachableError,
  throwIfAborted,
  toSinhalaApi,
  transcribeAudio,
  translateAndSuggestApi
} from "./api-client";
import { encodeWav16kMono } from "./vad";

export class OfflineUnavailableError extends Error {
  readonly code = "OFFLINE_UNAVAILABLE" as const;

  constructor(message: string) {
    super(message);
    this.name = "OfflineUnavailableError";
  }
}

export interface OfflineSttProvider {
  readonly id: string;
  isReady: () => Promise<boolean> | boolean;
  transcribe: (
    audio: Uint8Array,
    mimeType: string,
    opts?: { languageHint?: "si" | "si-en" | "si-en-live" }
  ) => Promise<TranscribeResponse>;
}

export interface HybridTranslateResult extends TranslateAndSuggestResponse {
  translationEngine?: string;
}

export interface OfflineTranslateProvider {
  readonly id: string;
  isReady: () => Promise<boolean> | boolean;
  translateAndSuggest: (params: {
    sinhalaText: string;
    history: HistoryTurn[];
    conversationNote?: string;
  }) => Promise<HybridTranslateResult>;
  toSinhala: (params: {
    englishText: string;
    register: ReplyRegister;
    history: HistoryTurn[];
    conversationNote?: string;
  }) => Promise<ToSinhalaResponse>;
}

let registeredOfflineStt: OfflineSttProvider | null = null;
let registeredOfflineTranslate: OfflineTranslateProvider | null = null;

export function registerOfflineSttProvider(
  provider: OfflineSttProvider | null
): void {
  registeredOfflineStt = provider;
}

export function getOfflineSttProvider(): OfflineSttProvider | null {
  return registeredOfflineStt;
}

export function registerOfflineTranslateProvider(
  provider: OfflineTranslateProvider | null
): void {
  registeredOfflineTranslate = provider;
}

export function getOfflineTranslateProvider(): OfflineTranslateProvider | null {
  return registeredOfflineTranslate;
}

export async function isOfflineSttReady(
  provider: OfflineSttProvider | null = registeredOfflineStt
): Promise<boolean> {
  if (!provider) return false;
  try {
    return await provider.isReady();
  } catch {
    return false;
  }
}

export async function isOfflineTranslateReady(
  provider: OfflineTranslateProvider | null = registeredOfflineTranslate
): Promise<boolean> {
  if (!provider) return false;
  try {
    return await provider.isReady();
  } catch {
    return false;
  }
}

export type EffectiveRoute = "online" | "offline";

export function resolveEffectiveRoute(params: {
  isOnline: boolean;
  connectivityMode: ConnectivityMode;
}): EffectiveRoute {
  if (params.connectivityMode === "offline") return "offline";
  if (params.connectivityMode === "online") return "online";
  return params.isOnline ? "online" : "offline";
}

function mixToMono(audioBuffer: AudioBuffer): Float32Array {
  if (audioBuffer.numberOfChannels <= 1) {
    return audioBuffer.getChannelData(0);
  }
  const len = audioBuffer.length;
  const out = new Float32Array(len);
  const channels = audioBuffer.numberOfChannels;
  for (let ch = 0; ch < channels; ch++) {
    const data = audioBuffer.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      out[i] = out[i]! + data[i]! / channels;
    }
  }
  return out;
}

/**
 * Ensures an audio blob is encoded as 16 kHz mono 16-bit PCM WAV (`audio/wav`)
 * for on-device `whisper.cpp` inference. Live Listen blobs are already WAV and pass
 * straight through; Hold-to-Record WebM/MP4 blobs are decoded via Web Audio API.
 */
export async function ensureWav16kBytes(
  blob: Blob,
  mimeType: string
): Promise<{ bytes: Uint8Array; mimeType: "audio/wav" }> {
  const cleanMime = mimeType.toLowerCase().split(";")[0]?.trim() ?? "";
  const rawBuffer = await blob.arrayBuffer();
  if (cleanMime === "audio/wav" || cleanMime === "audio/wave" || cleanMime === "audio/x-wav") {
    return { bytes: new Uint8Array(rawBuffer), mimeType: "audio/wav" };
  }

  const AudioCtx =
    typeof window !== "undefined"
      ? window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext
      : undefined;

  if (!AudioCtx) {
    throw new OfflineUnavailableError(
      "Cannot decode recorded audio for offline Whisper in this environment."
    );
  }

  const ctx = new AudioCtx();
  try {
    let decoded: AudioBuffer;
    try {
      decoded = await ctx.decodeAudioData(rawBuffer.slice(0));
    } catch (err) {
      const detail = err instanceof Error ? err.message : String(err);
      throw new OfflineUnavailableError(
        `Could not decode recorded audio (${cleanMime || "unknown format"}) for offline Whisper: ${detail}`
      );
    }
    const mono = mixToMono(decoded);
    const wavBuf = encodeWav16kMono(mono, decoded.sampleRate);
    return { bytes: new Uint8Array(wavBuf), mimeType: "audio/wav" };
  } finally {
    await ctx.close().catch(() => {});
  }
}

export interface HybridTranscribeParams {
  blob: Blob;
  mimeType: string;
  mode: InputMode;
  isOnline: boolean;
  connectivityMode: ConnectivityMode;
  preferredPttEngine?: string;
  accessCode?: string;
  apiBaseUrl?: string;
  signal?: AbortSignal;
  /** Optional dependency injection for unit tests */
  onlineTranscribeFn?: typeof transcribeAudio;
  offlineSttProvider?: OfflineSttProvider | null;
  toWav16kFn?: typeof ensureWav16kBytes;
}

/**
 * Unified STT router:
 * - Online + Hold-to-Record (`ptt`): routes to `sinhaspeech-http` (Modal default) or user selection.
 * - Online + Live Listen (`live`): routes to `gemini-flash-audio` (`si-en-live`) to preserve Modal credits
 *   and separate overlapping EN + SI speech.
 * - Offline (or network unreachable in `auto` mode): routes both modes to on-device `whisper-native`.
 */
export async function transcribeHybrid(
  params: HybridTranscribeParams
): Promise<TranscribeResponse> {
  throwIfAborted(params.signal);

  const route = resolveEffectiveRoute({
    isOnline: params.isOnline,
    connectivityMode: params.connectivityMode
  });
  const onlineFn = params.onlineTranscribeFn ?? transcribeAudio;
  const offlineProvider =
    params.offlineSttProvider !== undefined
      ? params.offlineSttProvider
      : registeredOfflineStt;
  const convertWav = params.toWav16kFn ?? ensureWav16kBytes;

  const languageHint = params.mode === "live" ? "si-en-live" : "si-en";
  const onlineEngine =
    params.mode === "live"
      ? "gemini-flash-audio"
      : params.preferredPttEngine || undefined;

  const runOffline = async (
    fallbackFrom?: string,
    opts?: { skipReadyCheck?: boolean }
  ): Promise<TranscribeResponse> => {
    if (
      !offlineProvider ||
      (!opts?.skipReadyCheck && !(await isOfflineSttReady(offlineProvider)))
    ) {
      throw new OfflineUnavailableError(
        "Offline speech recognition model is not loaded yet. Reconnect to use online speech or load the Whisper model in Settings."
      );
    }
    const { bytes, mimeType } = await convertWav(params.blob, params.mimeType);
    const res = await offlineProvider.transcribe(bytes, mimeType, {
      languageHint
    });
    if (fallbackFrom) {
      return {
        ...res,
        fallbackFrom,
        fallbackReason: res.fallbackReason ?? "OFFLINE_FALLBACK"
      };
    }
    return res;
  };

  if (route === "offline") {
    return runOffline();
  }

  try {
    return await onlineFn({
      blob: params.blob,
      mimeType: params.mimeType,
      engine: onlineEngine,
      languageHint,
      accessCode: params.accessCode,
      apiBaseUrl: params.apiBaseUrl,
      signal: params.signal
    });
  } catch (err) {
    if (params.signal?.aborted) {
      throw err;
    }
    if (
      params.connectivityMode === "auto" &&
      isNetworkUnreachableError(err) &&
      (await isOfflineSttReady(offlineProvider))
    ) {
      return runOffline(onlineEngine ?? "sinhaspeech-http", {
        skipReadyCheck: true
      });
    }
    throw err;
  }
}

export interface HybridTranslateParams {
  sinhalaText: string;
  history: HistoryTurn[];
  conversationNote?: string;
  isOnline: boolean;
  connectivityMode: ConnectivityMode;
  accessCode?: string;
  apiBaseUrl?: string;
  signal?: AbortSignal;
  onlineTranslateFn?: typeof translateAndSuggestApi;
  offlineTranslateProvider?: OfflineTranslateProvider | null;
}

export async function translateAndSuggestHybrid(
  params: HybridTranslateParams
): Promise<HybridTranslateResult> {
  throwIfAborted(params.signal);

  const route = resolveEffectiveRoute({
    isOnline: params.isOnline,
    connectivityMode: params.connectivityMode
  });
  const onlineFn = params.onlineTranslateFn ?? translateAndSuggestApi;
  const offlineProvider =
    params.offlineTranslateProvider !== undefined
      ? params.offlineTranslateProvider
      : registeredOfflineTranslate;

  const runOffline = async (opts?: {
    skipReadyCheck?: boolean;
  }): Promise<HybridTranslateResult> => {
    if (
      !offlineProvider ||
      (!opts?.skipReadyCheck && !(await isOfflineTranslateReady(offlineProvider)))
    ) {
      throw new OfflineUnavailableError(
        "Offline translator is not available yet. Reconnect to translate Sinhala to English."
      );
    }
    return offlineProvider.translateAndSuggest({
      sinhalaText: params.sinhalaText,
      history: params.history,
      conversationNote: params.conversationNote
    });
  };

  if (route === "offline") {
    return runOffline();
  }

  try {
    return await onlineFn({
      sinhalaText: params.sinhalaText,
      history: params.history,
      conversationNote: params.conversationNote,
      accessCode: params.accessCode,
      apiBaseUrl: params.apiBaseUrl,
      signal: params.signal
    });
  } catch (err) {
    if (params.signal?.aborted) {
      throw err;
    }
    if (
      params.connectivityMode === "auto" &&
      isNetworkUnreachableError(err) &&
      (await isOfflineTranslateReady(offlineProvider))
    ) {
      return runOffline({ skipReadyCheck: true });
    }
    throw err;
  }
}

export interface HybridToSinhalaParams {
  englishText: string;
  register: ReplyRegister;
  history: HistoryTurn[];
  conversationNote?: string;
  isOnline: boolean;
  connectivityMode: ConnectivityMode;
  accessCode?: string;
  apiBaseUrl?: string;
  signal?: AbortSignal;
  onlineToSinhalaFn?: typeof toSinhalaApi;
  offlineTranslateProvider?: OfflineTranslateProvider | null;
}

export async function toSinhalaHybrid(
  params: HybridToSinhalaParams
): Promise<ToSinhalaResponse> {
  throwIfAborted(params.signal);

  const route = resolveEffectiveRoute({
    isOnline: params.isOnline,
    connectivityMode: params.connectivityMode
  });
  const onlineFn = params.onlineToSinhalaFn ?? toSinhalaApi;
  const offlineProvider =
    params.offlineTranslateProvider !== undefined
      ? params.offlineTranslateProvider
      : registeredOfflineTranslate;

  const runOffline = async (opts?: {
    skipReadyCheck?: boolean;
  }): Promise<ToSinhalaResponse> => {
    if (
      !offlineProvider ||
      (!opts?.skipReadyCheck && !(await isOfflineTranslateReady(offlineProvider)))
    ) {
      throw new OfflineUnavailableError(
        "Offline reply translation is not available yet. Use a starter card or reconnect."
      );
    }
    return offlineProvider.toSinhala({
      englishText: params.englishText,
      register: params.register,
      history: params.history,
      conversationNote: params.conversationNote
    });
  };

  if (route === "offline") {
    return runOffline();
  }

  try {
    return await onlineFn({
      englishText: params.englishText,
      register: params.register,
      history: params.history,
      conversationNote: params.conversationNote,
      accessCode: params.accessCode,
      apiBaseUrl: params.apiBaseUrl,
      signal: params.signal
    });
  } catch (err) {
    if (params.signal?.aborted) {
      throw err;
    }
    if (
      params.connectivityMode === "auto" &&
      isNetworkUnreachableError(err) &&
      (await isOfflineTranslateReady(offlineProvider))
    ) {
      try {
        return await runOffline({ skipReadyCheck: true });
      } catch (offlineErr) {
        if (offlineErr instanceof OfflineUnavailableError) {
          throw offlineErr;
        }
        const offlineMsg =
          offlineErr instanceof Error ? offlineErr.message : String(offlineErr);
        throw new OfflineUnavailableError(
          `Online translation failed (network unreachable) and offline fallback could not translate this phrase: ${offlineMsg}`
        );
      }
    }
    throw err;
  }
}
