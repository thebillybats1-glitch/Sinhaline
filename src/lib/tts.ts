import { registerPlugin } from "@capacitor/core";
import { isCapacitorNative } from "./platform";

export interface TtsVoiceLike {
  name: string;
  lang: string;
  localService?: boolean;
  default?: boolean;
}

export interface SpeechUtteranceLike {
  lang: string;
  rate: number;
  pitch: number;
  voice: TtsVoiceLike | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
}

export interface SpeechSynthesisLike {
  getVoices(): readonly TtsVoiceLike[];
  speak(utterance: SpeechUtteranceLike): void;
  cancel(): void;
  addEventListener?: (type: string, listener: () => void) => void;
  removeEventListener?: (type: string, listener: () => void) => void;
}

export interface SinhalaTtsStatus {
  supported: boolean;
  hasSinhalaVoice: boolean;
  voice: TtsVoiceLike | null;
  voiceName?: string;
}

export interface NativeSinhalaTtsStatusResult {
  supported: boolean;
  hasSinhalaVoice: boolean;
  voiceName?: string;
  lang?: string;
  error?: string;
}

export interface NativeSinhalaTtsSpeakOptions {
  text: string;
  rate?: number;
  pitch?: number;
}

export interface NativeSinhalaTtsSpeakResult {
  completed?: boolean;
  stopped?: boolean;
  utteranceId?: string;
}

export interface SinhalineTtsPluginLike {
  getStatus(): Promise<NativeSinhalaTtsStatusResult>;
  speak(options: NativeSinhalaTtsSpeakOptions): Promise<NativeSinhalaTtsSpeakResult>;
  stop(): Promise<{ stopped?: boolean }>;
}

export type SpeakSinhalaResult =
  | { ok: true; voiceName: string }
  | {
      ok: false;
      reason: "unsupported" | "no-sinhala-voice" | "empty";
      message: string;
    };

export const NO_SINHALA_VOICE_MESSAGE =
  "No Sinhala voice on this device — show the Sinhala card or read the Singlish guide above.";

const TTS_ECHO_TAIL_MS = 250;
let activeTtsCount = 0;
let ttsTailUntilMs = 0;
let activeNativeInvocationId = 0;
const stoppedNativeInvocationIds = new Set<number>();
let cachedNativeStatus: SinhalaTtsStatus | null = null;
let inflightNativeStatusPromise: Promise<SinhalaTtsStatus | null> | null = null;
const nativeStatusListeners = new Set<() => void>();

const registeredNativeTts = registerPlugin<SinhalineTtsPluginLike>("SinhalineTts");

function markTtsStarted(): void {
  activeTtsCount++;
}

function markTtsStopped(): void {
  activeTtsCount = Math.max(0, activeTtsCount - 1);
  ttsTailUntilMs = Date.now() + TTS_ECHO_TAIL_MS;
}

function getGlobalPluginsBridge(): Record<string, SinhalineTtsPluginLike | undefined> | undefined {
  if (typeof window === "undefined") return undefined;
  const win = window as unknown as {
    Capacitor?: {
      Plugins?: Record<string, SinhalineTtsPluginLike | undefined>;
    };
  };
  return win.Capacitor?.Plugins;
}

function resolveNativeTtsPlugin(
  override?: SinhalineTtsPluginLike | null
): SinhalineTtsPluginLike | null {
  if (override !== undefined) {
    return override;
  }
  const globalPlugin = getGlobalPluginsBridge()?.SinhalineTts;
  if (globalPlugin && typeof globalPlugin.getStatus === "function" && typeof globalPlugin.speak === "function") {
    return globalPlugin;
  }
  if (isCapacitorNative() && typeof registeredNativeTts.getStatus === "function") {
    return registeredNativeTts;
  }
  return null;
}

function normalizeNativeStatus(raw: NativeSinhalaTtsStatusResult): SinhalaTtsStatus {
  const supported = Boolean(raw?.supported);
  const hasSinhalaVoice = supported && Boolean(raw?.hasSinhalaVoice);
  const voiceName = raw?.voiceName?.trim() || (hasSinhalaVoice ? "Android Sinhala TTS" : undefined);
  const lang = raw?.lang?.trim() || (hasSinhalaVoice ? "si-LK" : "");
  const voice: TtsVoiceLike | null = hasSinhalaVoice
    ? {
        name: voiceName!,
        lang,
        localService: true
      }
    : null;

  return {
    supported,
    hasSinhalaVoice,
    voice,
    voiceName: voice?.name
  };
}

function notifyNativeStatusListeners(): void {
  for (const listener of [...nativeStatusListeners]) {
    try {
      listener();
    } catch {
      // ignore listener errors
    }
  }
}

export async function refreshNativeSinhalaTtsStatus(
  nativePlugin: SinhalineTtsPluginLike | null = resolveNativeTtsPlugin()
): Promise<SinhalaTtsStatus | null> {
  if (!nativePlugin) {
    cachedNativeStatus = null;
    return null;
  }

  if (nativePlugin === resolveNativeTtsPlugin() && inflightNativeStatusPromise) {
    return inflightNativeStatusPromise;
  }

  let task: Promise<SinhalaTtsStatus | null> | null = null;
  task = (async () => {
    try {
      const raw = await nativePlugin.getStatus();
      const normalized = normalizeNativeStatus(raw);
      cachedNativeStatus = normalized;
      notifyNativeStatusListeners();
      return normalized;
    } catch {
      return cachedNativeStatus;
    } finally {
      if (inflightNativeStatusPromise === task) {
        inflightNativeStatusPromise = null;
      }
    }
  })();

  if (nativePlugin === resolveNativeTtsPlugin()) {
    inflightNativeStatusPromise = task;
  }
  return task;
}

/**
 * Returns true while Sinhala TTS is actively speaking or within the short
 * acoustic echo cooldown tail immediately after playback finishes.
 */
export function isTtsSpeaking(): boolean {
  if (activeTtsCount > 0 || Date.now() < ttsTailUntilMs) {
    return true;
  }
  try {
    return typeof window !== "undefined" && Boolean(window.speechSynthesis?.speaking);
  } catch {
    return false;
  }
}

function getDefaultSynth(): SpeechSynthesisLike | null {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) {
    return null;
  }
  return window.speechSynthesis as unknown as SpeechSynthesisLike;
}

function normalizeLang(lang: string): string {
  return lang.trim().toLowerCase().replace(/_/g, "-");
}

/**
 * Selects the best installed Sinhala voice (`si-LK` preferred, then `si` / `si-*`,
 * or a voice explicitly named Sinhala). Never falls back to an English voice.
 */
export function findSinhalaVoice(
  voices: readonly TtsVoiceLike[]
): TtsVoiceLike | null {
  const exactSriLanka = voices.find((v) => normalizeLang(v.lang) === "si-lk");
  if (exactSriLanka) return exactSriLanka;

  const genericSinhala = voices.find((v) => {
    const lang = normalizeLang(v.lang);
    return lang === "si" || lang.startsWith("si-");
  });
  if (genericSinhala) return genericSinhala;

  const namedSinhala = voices.find((v) =>
    v.name.toLowerCase().includes("sinhala")
  );
  return namedSinhala ?? null;
}

export function getSinhalaTtsStatus(
  synth: SpeechSynthesisLike | null = getDefaultSynth(),
  nativePlugin: SinhalineTtsPluginLike | null = resolveNativeTtsPlugin()
): SinhalaTtsStatus {
  const hasSynth = Boolean(synth && typeof synth.getVoices === "function");
  const webVoice = hasSynth ? findSinhalaVoice(synth!.getVoices()) : null;

  if (webVoice) {
    return {
      supported: true,
      hasSinhalaVoice: true,
      voice: webVoice,
      voiceName: webVoice.name
    };
  }

  if (nativePlugin) {
    void refreshNativeSinhalaTtsStatus(nativePlugin);
    if (cachedNativeStatus?.hasSinhalaVoice) {
      return cachedNativeStatus;
    }
    if (cachedNativeStatus?.supported) {
      return cachedNativeStatus;
    }
    if (!hasSynth) {
      return {
        supported: true,
        hasSinhalaVoice: false,
        voice: null
      };
    }
  }

  if (!hasSynth) {
    return {
      supported: false,
      hasSinhalaVoice: false,
      voice: null
    };
  }

  return {
    supported: true,
    hasSinhalaVoice: false,
    voice: null
  };
}

export function stopSpeaking(
  synth: SpeechSynthesisLike | null = getDefaultSynth(),
  nativePlugin: SinhalineTtsPluginLike | null = resolveNativeTtsPlugin()
): void {
  if (activeNativeInvocationId > 0) {
    stoppedNativeInvocationIds.add(activeNativeInvocationId);
  }
  activeTtsCount = 0;
  ttsTailUntilMs = Date.now() + TTS_ECHO_TAIL_MS;
  try {
    synth?.cancel();
  } catch {
    // ignore speechSynthesis cancel errors in restricted webviews
  }
  if (nativePlugin && typeof nativePlugin.stop === "function") {
    try {
      void Promise.resolve(nativePlugin.stop()).catch(() => {});
    } catch {
      // ignore native TTS stop errors
    }
  }
}

export function subscribeVoicesChanged(
  listener: () => void,
  synth: SpeechSynthesisLike | null = getDefaultSynth()
): () => void {
  nativeStatusListeners.add(listener);
  const hasSynthListeners = Boolean(synth?.addEventListener && synth?.removeEventListener);
  if (hasSynthListeners) {
    synth!.addEventListener!("voiceschanged", listener);
  }
  return () => {
    nativeStatusListeners.delete(listener);
    if (hasSynthListeners) {
      synth!.removeEventListener!("voiceschanged", listener);
    }
  };
}

export function speakSinhala(
  text: string,
  opts?: {
    synth?: SpeechSynthesisLike | null;
    nativePlugin?: SinhalineTtsPluginLike | null;
    createUtterance?: (text: string) => SpeechUtteranceLike;
    onEnd?: () => void;
    onError?: () => void;
  }
): SpeakSinhalaResult {
  const trimmed = text.trim();
  if (!trimmed) {
    return {
      ok: false,
      reason: "empty",
      message: "Nothing to read aloud yet."
    };
  }

  const synth = opts?.synth === undefined ? getDefaultSynth() : opts.synth;
  const nativePlugin =
    opts?.nativePlugin === undefined ? resolveNativeTtsPlugin() : opts.nativePlugin;
  const hasSynth = Boolean(synth && typeof synth.getVoices === "function");
  const webVoice = hasSynth ? findSinhalaVoice(synth!.getVoices()) : null;

  if (!webVoice && nativePlugin) {
    const invocationId = ++activeNativeInvocationId;
    const voiceLabel = cachedNativeStatus?.voiceName || "Android Sinhala TTS";
    activeTtsCount = 0;
    markTtsStarted();

    let settled = false;
    const isStoppedForThisCall = () => stoppedNativeInvocationIds.has(invocationId);
    const cleanupInvocation = () => {
      stoppedNativeInvocationIds.delete(invocationId);
    };
    const finishNative = (cb?: () => void) => {
      if (settled) return;
      settled = true;
      cleanupInvocation();
      markTtsStopped();
      cb?.();
    };

    try {
      void Promise.resolve(
        nativePlugin.speak({
          text: trimmed,
          rate: 0.92,
          pitch: 1.0
        })
      )
        .then(() => {
          if (isStoppedForThisCall()) {
            if (!settled) {
              settled = true;
              cleanupInvocation();
              activeTtsCount = 0;
              ttsTailUntilMs = Date.now() + TTS_ECHO_TAIL_MS;
              opts?.onEnd?.();
            }
            return;
          }
          finishNative(opts?.onEnd);
        })
        .catch(() => {
          if (isStoppedForThisCall()) {
            if (!settled) {
              settled = true;
              cleanupInvocation();
              activeTtsCount = 0;
              ttsTailUntilMs = Date.now() + TTS_ECHO_TAIL_MS;
              opts?.onEnd?.();
            }
            return;
          }
          finishNative(opts?.onError);
        });
    } catch {
      finishNative(opts?.onError);
    }

    return {
      ok: true,
      voiceName: voiceLabel
    };
  }

  const status = getSinhalaTtsStatus(synth, null);
  if (!status.supported || !synth) {
    return {
      ok: false,
      reason: "unsupported",
      message: "Read-aloud is not supported in this browser."
    };
  }

  if (!status.voice) {
    return {
      ok: false,
      reason: "no-sinhala-voice",
      message: NO_SINHALA_VOICE_MESSAGE
    };
  }

  const createUtterance =
    opts?.createUtterance ??
    ((value: string) => {
      if (typeof SpeechSynthesisUtterance === "undefined") {
        throw new Error("SpeechSynthesisUtterance is unavailable.");
      }
      return new SpeechSynthesisUtterance(
        value
      ) as unknown as SpeechUtteranceLike;
    });

  let utterance: SpeechUtteranceLike;
  try {
    utterance = createUtterance(trimmed);
  } catch {
    return {
      ok: false,
      reason: "unsupported",
      message: "Read-aloud is not supported in this browser."
    };
  }

  utterance.lang = status.voice.lang || "si-LK";
  utterance.rate = 0.92;
  utterance.pitch = 1.0;
  utterance.voice = status.voice;
  let settled = false;
  const finish = (cb?: () => void) => {
    if (settled) return;
    settled = true;
    markTtsStopped();
    cb?.();
  };
  utterance.onend = () => finish(opts?.onEnd);
  utterance.onerror = () => finish(opts?.onError);

  synth.cancel();
  activeTtsCount = 0;
  markTtsStarted();
  synth.speak(utterance);

  return {
    ok: true,
    voiceName: status.voice.name
  };
}
