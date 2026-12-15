import type { VadBackend, VadSensitivity } from "../../shared/types";
import { isTtsSpeaking } from "./tts";
import {
  computeRms,
  createVadConfig,
  encodeWav16kMono,
  type SegmentEmitReason,
  TARGET_VAD_SAMPLE_RATE,
  VadSegmenter
} from "./vad";

export const DEFAULT_VAD_ASSET_BASE_PATH = "/vad/";
const SILERO_MAX_SPEECH_MS = 12_000;

export interface LiveAudioSegment {
  blob: Blob;
  mimeType: "audio/wav";
  durationMs: number;
  speechMs: number;
  reason: SegmentEmitReason;
  audioEndMs?: number;
  clipId?: string;
  speakerLabel?: string;
}

export interface LiveAudioTelemetry {
  level: number;
  isSpeaking: boolean;
  noiseFloor: number;
  activeSpeechMs: number;
  mutedByTts: boolean;
  backend: VadBackend;
}

export interface LiveVadSession {
  readonly backend: VadBackend;
  setSensitivity: (sensitivity: VadSensitivity) => void;
  setPaused: (paused: boolean) => void;
  flushCurrent: () => void;
  stop: (options?: { flush?: boolean }) => Promise<void>;
}

export interface SileroSensitivityParams {
  positiveSpeechThreshold: number;
  negativeSpeechThreshold: number;
  redemptionMs: number;
  minSpeechMs: number;
  preSpeechPadMs: number;
}

export const SILERO_SENSITIVITY_PRESETS: Record<VadSensitivity, SileroSensitivityParams> = {
  quiet: {
    positiveSpeechThreshold: 0.45,
    negativeSpeechThreshold: 0.3,
    redemptionMs: 900,
    minSpeechMs: 380,
    preSpeechPadMs: 400
  },
  balanced: {
    positiveSpeechThreshold: 0.6,
    negativeSpeechThreshold: 0.42,
    redemptionMs: 950,
    minSpeechMs: 450,
    preSpeechPadMs: 400
  },
  noisy: {
    positiveSpeechThreshold: 0.78,
    negativeSpeechThreshold: 0.58,
    redemptionMs: 850,
    minSpeechMs: 500,
    preSpeechPadMs: 350
  }
};

export interface MicVadLike {
  start: () => Promise<void>;
  pause: () => Promise<void>;
  destroy: () => Promise<void>;
  setOptions: (update: Partial<SileroSensitivityParams & { submitUserSpeechOnPause: boolean }>) => void;
}

export interface MicVadCreateOptions extends SileroSensitivityParams {
  model: "v5" | "v6" | "legacy";
  baseAssetPath: string;
  onnxWASMBasePath: string;
  startOnLoad: boolean;
  submitUserSpeechOnPause: boolean;
  audioContext?: AudioContext;
  getStream: () => Promise<MediaStream>;
  pauseStream: (stream: MediaStream) => Promise<void>;
  resumeStream: (stream: MediaStream) => Promise<MediaStream>;
  ortConfig?: (ort: {
    env: {
      logLevel?: string;
      wasm?: {
        numThreads?: number;
        proxy?: boolean;
        wasmPaths?: string | Record<string, string>;
      };
    };
  }) => void;
  onFrameProcessed: (
    probabilities: { isSpeech: number; notSpeech: number },
    frame: Float32Array
  ) => void;
  onSpeechStart: () => void;
  onSpeechRealStart: () => void;
  onSpeechEnd: (audio: Float32Array) => void;
  onVADMisfire: () => void;
}

export type MicVadFactory = (options: MicVadCreateOptions) => Promise<MicVadLike>;

export interface StartLiveVadOptions {
  sensitivity: VadSensitivity;
  onSegment: (segment: LiveAudioSegment) => void;
  onTelemetry?: (telemetry: LiveAudioTelemetry) => void;
  onError?: (message: string) => void;
  /** Optional hook to suppress VAD capture (e.g., while TTS read-aloud is active) */
  shouldSuppressCapture?: () => boolean;
  /** Local base path for bundled Silero ONNX + ORT WASM assets (default `/vad/`) */
  assetBasePath?: string;
  /** Force energy-only fallback (mostly for diagnostics/tests) */
  preferEnergyFallback?: boolean;
  /** Optional dependency injection for unit tests */
  micVadFactory?: MicVadFactory;
}

interface WakeLockSentinelLike {
  release: () => Promise<void>;
}

const PCM_WORKLET_NAME = "sinhaline-vad-capture";

const PCM_WORKLET_SOURCE = `
class SinhalineVadCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._bufferSize = 2048;
    this._buf = new Float32Array(this._bufferSize);
    this._offset = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const channel = input[0];
    let readOffset = 0;
    while (readOffset < channel.length) {
      const remaining = this._bufferSize - this._offset;
      const toCopy = Math.min(remaining, channel.length - readOffset);
      this._buf.set(channel.subarray(readOffset, readOffset + toCopy), this._offset);
      this._offset += toCopy;
      readOffset += toCopy;
      if (this._offset >= this._bufferSize) {
        const out = this._buf;
        this.port.postMessage(out, [out.buffer]);
        this._buf = new Float32Array(this._bufferSize);
        this._offset = 0;
      }
    }
    return true;
  }
}
registerProcessor("${PCM_WORKLET_NAME}", SinhalineVadCaptureProcessor);
`;

async function acquireScreenWakeLock(): Promise<WakeLockSentinelLike | null> {
  try {
    const nav = navigator as Navigator & {
      wakeLock?: { request: (type: "screen") => Promise<WakeLockSentinelLike> };
    };
    if (!nav.wakeLock?.request) return null;
    return await nav.wakeLock.request("screen");
  } catch {
    return null;
  }
}

async function requestLiveMicStream(): Promise<MediaStream> {
  if (
    typeof navigator === "undefined" ||
    !navigator.mediaDevices ||
    typeof navigator.mediaDevices.getUserMedia !== "function"
  ) {
    throw new Error(
      "Live Listen requires microphone access. Try Android Chrome, Capacitor, or HTTPS."
    );
  }

  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true
      }
    });
  } catch (err) {
    const name = err instanceof DOMException ? err.name : "";
    if (name === "NotAllowedError" || name === "PermissionDeniedError") {
      throw new Error(
        "Microphone permission was denied. Allow mic access in your device settings and try again."
      );
    }
    if (name === "NotFoundError") {
      throw new Error("No microphone was found on this device.");
    }
    throw new Error(
      err instanceof Error ? err.message : "Could not access microphone for Live Listen."
    );
  }
}

function getAudioContextConstructor(): typeof AudioContext | undefined {
  if (typeof window === "undefined") return undefined;
  return (
    window.AudioContext ||
    (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  );
}

async function defaultMicVadFactory(options: MicVadCreateOptions): Promise<MicVadLike> {
  const mod = await import("@ricky0123/vad-web");
  return mod.MicVAD.new(options as unknown as Parameters<typeof mod.MicVAD.new>[0]);
}

function normalizeAssetBasePath(raw?: string): string {
  const base = (raw ?? DEFAULT_VAD_ASSET_BASE_PATH).trim() || DEFAULT_VAD_ASSET_BASE_PATH;
  return base.endsWith("/") ? base : `${base}/`;
}

function stopMediaStream(stream: MediaStream): void {
  for (const track of stream.getTracks()) {
    track.onended = null;
    track.stop();
  }
}

async function startSileroVadSession(
  initialStream: MediaStream,
  audioCtx: AudioContext,
  wakeLock: WakeLockSentinelLike | null,
  options: StartLiveVadOptions
): Promise<LiveVadSession> {
  const shouldSuppress = options.shouldSuppressCapture ?? isTtsSpeaking;
  const assetBasePath = normalizeAssetBasePath(options.assetBasePath);
  const preset =
    SILERO_SENSITIVITY_PRESETS[options.sensitivity] ?? SILERO_SENSITIVITY_PRESETS.balanced;
  const createMicVad = options.micVadFactory ?? defaultMicVadFactory;

  let currentStream = initialStream;
  let paused = false;
  let stopped = false;
  let isSpeaking = false;
  let speechStartedAt = 0;
  let suppressedDuringUtterance = false;
  let lastTelemetryAt = 0;
  let micVad: MicVadLike | null = null;
  let flushReason: SegmentEmitReason = "silence";
  let suppressNextEnd = false;
  let splittingLongSpeech = false;

  const attachTrackEndedHandler = (stream: MediaStream) => {
    for (const track of stream.getTracks()) {
      track.onended = () => {
        if (!stopped && !paused) {
          options.onError?.("Microphone stream stopped unexpectedly.");
        }
      };
    }
  };

  attachTrackEndedHandler(currentStream);

  const emitWavSegment = (audio16k: Float32Array, reason: SegmentEmitReason) => {
    if (audio16k.length === 0) return;
    const durationMs = Math.round((audio16k.length / TARGET_VAD_SAMPLE_RATE) * 1000);
    const wavBuffer = encodeWav16kMono(audio16k, TARGET_VAD_SAMPLE_RATE);
    const blob = new Blob([wavBuffer], { type: "audio/wav" });
    options.onSegment({
      blob,
      mimeType: "audio/wav",
      durationMs,
      speechMs: Math.max(durationMs - 300, Math.min(durationMs, 450)),
      reason
    });
  };

  micVad = await createMicVad({
    model: "v5",
    baseAssetPath: assetBasePath,
    onnxWASMBasePath: assetBasePath,
    startOnLoad: false,
    submitUserSpeechOnPause: true,
    audioContext: audioCtx,
    ...preset,
    ortConfig: (ort) => {
      ort.env.logLevel = "error";
      if (ort.env.wasm) {
        // Single-threaded SIMD WASM runs fast for Silero without requiring COOP/COEP headers
        ort.env.wasm.numThreads = 1;
        ort.env.wasm.proxy = false;
      }
    },
    getStream: async () => currentStream,
    pauseStream: async () => {
      // Keep stream tracks alive while briefly pausing/flushing so resuming is instant and glitch-free
    },
    resumeStream: async (stream) => {
      const hasLiveTrack = stream.getTracks().some((t) => t.readyState === "live");
      if (hasLiveTrack) {
        currentStream = stream;
        return stream;
      }
      const next = await requestLiveMicStream();
      currentStream = next;
      attachTrackEndedHandler(next);
      return next;
    },
    onSpeechStart: () => {
      if (stopped || paused || shouldSuppress()) {
        suppressedDuringUtterance = true;
        return;
      }
      isSpeaking = true;
      suppressedDuringUtterance = false;
      speechStartedAt = Date.now();
    },
    onSpeechRealStart: () => {
      if (stopped || paused || shouldSuppress()) {
        suppressedDuringUtterance = true;
        return;
      }
      isSpeaking = true;
      if (speechStartedAt === 0) {
        speechStartedAt = Date.now();
      }
    },
    onVADMisfire: () => {
      isSpeaking = false;
      speechStartedAt = 0;
      suppressedDuringUtterance = false;
    },
    onSpeechEnd: (audio) => {
      const reason = flushReason;
      flushReason = "silence";
      isSpeaking = false;
      speechStartedAt = 0;

      if (suppressNextEnd || suppressedDuringUtterance || shouldSuppress()) {
        suppressNextEnd = false;
        suppressedDuringUtterance = false;
        return;
      }
      if (stopped && reason !== "manual_flush") {
        return;
      }
      emitWavSegment(audio, reason);
    },
    onFrameProcessed: (probs, frame) => {
      if (stopped) return;
      const suppressedByTts = shouldSuppress();

      if (paused || suppressedByTts) {
        if (suppressedByTts) {
          suppressedDuringUtterance = true;
          isSpeaking = false;
          speechStartedAt = 0;
        }
        const now = Date.now();
        if (options.onTelemetry && now - lastTelemetryAt >= 80) {
          lastTelemetryAt = now;
          options.onTelemetry({
            level: 0,
            isSpeaking: false,
            noiseFloor: 0,
            activeSpeechMs: 0,
            mutedByTts: suppressedByTts,
            backend: "silero"
          });
        }
        return;
      }

      const now = Date.now();
      const activeSpeechMs = isSpeaking && speechStartedAt > 0 ? now - speechStartedAt : 0;
      const rms = computeRms(frame);
      const energyLevel = Math.min(1, rms / 0.14);
      const level = Math.max(0, Math.min(1, energyLevel * 0.7 + probs.isSpeech * 0.3));

      if (options.onTelemetry && now - lastTelemetryAt >= 65) {
        lastTelemetryAt = now;
        options.onTelemetry({
          level,
          isSpeaking,
          noiseFloor: 0,
          activeSpeechMs,
          mutedByTts: false,
          backend: "silero"
        });
      }

      // Guard against unbounded single segments during continuous speech (>12s)
      if (
        isSpeaking &&
        activeSpeechMs >= SILERO_MAX_SPEECH_MS &&
        !splittingLongSpeech &&
        micVad
      ) {
        splittingLongSpeech = true;
        flushReason = "max_length";
        void micVad
          .pause()
          .then(async () => {
            if (!stopped && !paused && micVad) {
              await micVad.start();
            }
          })
          .catch(() => {
            // ignore transient split error
          })
          .finally(() => {
            splittingLongSpeech = false;
          });
      }
    }
  });

  try {
    await micVad.start();
  } catch (err) {
    try {
      await micVad.destroy();
    } catch {
      // ignore destroy cleanup errors before fallback
    }
    micVad = null;
    throw err;
  }

  const flushCurrent = () => {
    if (stopped || paused || !micVad) return;
    flushReason = "manual_flush";
    void micVad
      .pause()
      .then(async () => {
        if (!stopped && !paused && micVad) {
          await micVad.start();
        }
      })
      .catch(() => {
        // ignore
      });
  };

  return {
    backend: "silero",
    setSensitivity: (sensitivity: VadSensitivity) => {
      const next =
        SILERO_SENSITIVITY_PRESETS[sensitivity] ?? SILERO_SENSITIVITY_PRESETS.balanced;
      micVad?.setOptions(next);
    },
    setPaused: (nextPaused: boolean) => {
      if (stopped || !micVad || nextPaused === paused) return;
      paused = nextPaused;
      if (nextPaused) {
        flushReason = "manual_flush";
        void micVad.pause().catch(() => {});
      } else {
        suppressedDuringUtterance = false;
        void micVad.start().catch((err: unknown) => {
          options.onError?.(
            err instanceof Error ? err.message : "Could not resume Live Listen."
          );
        });
      }
    },
    flushCurrent,
    stop: async (stopOpts) => {
      if (stopped) return;
      const shouldFlush = Boolean(stopOpts?.flush && !paused);
      suppressNextEnd = !shouldFlush;
      if (shouldFlush) {
        flushReason = "manual_flush";
      }
      stopped = true;
      isSpeaking = false;

      if (micVad) {
        try {
          await micVad.destroy();
        } catch {
          // ignore destroy cleanup errors
        }
        micVad = null;
      }

      stopMediaStream(currentStream);
      await wakeLock?.release().catch(() => {});
      await audioCtx.close().catch(() => {});
    }
  };
}

async function startEnergyVadSession(
  stream: MediaStream,
  audioCtx: AudioContext,
  wakeLock: WakeLockSentinelLike | null,
  options: StartLiveVadOptions
): Promise<LiveVadSession> {
  const source = audioCtx.createMediaStreamSource(stream);

  // High-pass filter at 105 Hz strips DC offset, wind, and tuk-tuk engine rumble
  // while keeping spoken Sinhala/English fundamentals clear.
  const highpass = audioCtx.createBiquadFilter();
  highpass.type = "highpass";
  highpass.frequency.value = 105;
  highpass.Q.value = 0.7;

  // Silent gain node keeps the graph pulled in Chromium without playing mic audio to speakers
  const silentGain = audioCtx.createGain();
  silentGain.gain.value = 0;

  const segmenter = new VadSegmenter(
    createVadConfig(audioCtx.sampleRate, options.sensitivity)
  );
  const shouldSuppress = options.shouldSuppressCapture ?? isTtsSpeaking;

  let paused = false;
  let stopped = false;
  let lastTelemetryAt = 0;
  let workletNode: AudioWorkletNode | null = null;
  let scriptNode: ScriptProcessorNode | null = null;
  let workletBlobUrl: string | null = null;

  const emitEncodedSegment = (
    samples: Float32Array,
    sampleRate: number,
    durationMs: number,
    speechMs: number,
    reason: SegmentEmitReason
  ) => {
    const wavBuffer = encodeWav16kMono(samples, sampleRate);
    const blob = new Blob([wavBuffer], { type: "audio/wav" });
    options.onSegment({
      blob,
      mimeType: "audio/wav",
      durationMs,
      speechMs,
      reason
    });
  };

  const handlePcmFrame = (frame: Float32Array) => {
    if (stopped) return;

    const suppressedByTts = shouldSuppress();
    if (paused || suppressedByTts) {
      if (suppressedByTts) {
        segmenter.reset();
      }
      const now = Date.now();
      if (options.onTelemetry && now - lastTelemetryAt >= 80) {
        lastTelemetryAt = now;
        options.onTelemetry({
          level: 0,
          isSpeaking: false,
          noiseFloor: segmenter.getNoiseFloor(),
          activeSpeechMs: 0,
          mutedByTts: suppressedByTts,
          backend: "energy"
        });
      }
      return;
    }

    const res = segmenter.pushFrame(frame);

    const now = Date.now();
    if (options.onTelemetry && (now - lastTelemetryAt >= 65 || Boolean(res.segment))) {
      lastTelemetryAt = now;
      options.onTelemetry({
        level: res.level,
        isSpeaking: res.isSpeaking,
        noiseFloor: res.noiseFloor,
        activeSpeechMs: res.activeSpeechMs,
        mutedByTts: false,
        backend: "energy"
      });
    }

    if (res.segment) {
      emitEncodedSegment(
        res.segment.samples,
        res.segment.sampleRate,
        res.segment.durationMs,
        res.segment.speechMs,
        res.segment.reason
      );
    }
  };

  source.connect(highpass);

  let workletReady = false;
  if (
    typeof AudioWorkletNode !== "undefined" &&
    audioCtx.audioWorklet &&
    typeof Blob !== "undefined" &&
    typeof URL !== "undefined" &&
    typeof URL.createObjectURL === "function"
  ) {
    try {
      const workletBlob = new Blob([PCM_WORKLET_SOURCE], {
        type: "application/javascript"
      });
      workletBlobUrl = URL.createObjectURL(workletBlob);
      await audioCtx.audioWorklet.addModule(workletBlobUrl);
      workletNode = new AudioWorkletNode(audioCtx, PCM_WORKLET_NAME, {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 1
      });
      workletNode.port.onmessage = (ev: MessageEvent<Float32Array>) => {
        if (ev.data instanceof Float32Array) {
          handlePcmFrame(ev.data);
        }
      };
      highpass.connect(workletNode);
      workletNode.connect(silentGain);
      silentGain.connect(audioCtx.destination);
      workletReady = true;
    } catch {
      if (workletBlobUrl) {
        URL.revokeObjectURL(workletBlobUrl);
        workletBlobUrl = null;
      }
      workletNode = null;
    }
  }

  if (!workletReady) {
    if (typeof audioCtx.createScriptProcessor !== "function") {
      stopMediaStream(stream);
      await wakeLock?.release().catch(() => {});
      await audioCtx.close().catch(() => {});
      throw new Error("This browser does not support live audio processing.");
    }
    scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
    scriptNode.onaudioprocess = (ev) => {
      const channel = ev.inputBuffer.getChannelData(0);
      handlePcmFrame(channel);
    };
    highpass.connect(scriptNode);
    scriptNode.connect(silentGain);
    silentGain.connect(audioCtx.destination);
  }

  for (const track of stream.getTracks()) {
    track.onended = () => {
      if (!stopped) {
        options.onError?.("Microphone stream stopped unexpectedly.");
      }
    };
  }

  const flushCurrent = () => {
    const flushed = segmenter.flush();
    if (flushed) {
      emitEncodedSegment(
        flushed.samples,
        flushed.sampleRate,
        flushed.durationMs,
        flushed.speechMs,
        flushed.reason
      );
    }
  };

  return {
    backend: "energy",
    setSensitivity: (sensitivity: VadSensitivity) => {
      segmenter.updateSensitivity(sensitivity);
    },
    setPaused: (nextPaused: boolean) => {
      if (nextPaused && !paused) {
        flushCurrent();
      }
      paused = nextPaused;
      if (!nextPaused) {
        segmenter.reset();
      }
    },
    flushCurrent,
    stop: async (stopOpts) => {
      if (stopped) return;
      if (stopOpts?.flush && !paused) {
        flushCurrent();
      }
      stopped = true;
      segmenter.reset();

      try {
        workletNode?.port.close();
        workletNode?.disconnect();
      } catch {
        // ignore
      }
      try {
        if (scriptNode) {
          scriptNode.onaudioprocess = null;
          scriptNode.disconnect();
        }
      } catch {
        // ignore
      }
      try {
        highpass.disconnect();
        source.disconnect();
        silentGain.disconnect();
      } catch {
        // ignore
      }
      if (workletBlobUrl) {
        URL.revokeObjectURL(workletBlobUrl);
        workletBlobUrl = null;
      }
      stopMediaStream(stream);
      await wakeLock?.release().catch(() => {});
      await audioCtx.close().catch(() => {});
    }
  };
}

/**
 * Starts a continuous hands-free microphone session:
 * - Primary: Silero ONNX neural VAD (`@ricky0123/vad-web`) using locally bundled
 *   `/vad/` ONNX + ORT WASM assets (works 100% offline, zero CDN requests).
 * - Automatic fallback: Pure Web Audio energy/hysteresis `VadSegmenter` if Silero
 *   ONNX/WASM fails to initialize on an older device or restricted WebView.
 *
 * Emits self-contained 16 kHz mono 16-bit WAV blobs (`audio/wav`) with echo
 * cancellation and automatic mic suppression during Sinhala TTS playback.
 */
export async function startLiveVadSession(
  options: StartLiveVadOptions
): Promise<LiveVadSession> {
  const AudioCtx = getAudioContextConstructor();
  if (!AudioCtx) {
    throw new Error("Web Audio API is not supported in this browser.");
  }

  const stream = await requestLiveMicStream();
  const audioCtx = new AudioCtx();
  if (audioCtx.state === "suspended") {
    try {
      await audioCtx.resume();
    } catch {
      // Ignore if resume fails; audio graph will activate when ready
    }
  }
  const wakeLock = await acquireScreenWakeLock();

  if (!options.preferEnergyFallback) {
    try {
      return await startSileroVadSession(stream, audioCtx, wakeLock, options);
    } catch (err) {
      console.warn(
        "[live-audio] Silero ONNX VAD unavailable, falling back to energy VadSegmenter:",
        err
      );
    }
  }

  try {
    return await startEnergyVadSession(stream, audioCtx, wakeLock, options);
  } catch (err) {
    stopMediaStream(stream);
    await wakeLock?.release().catch(() => {});
    await audioCtx.close().catch(() => {});
    throw err;
  }
}
