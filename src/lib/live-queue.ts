import type {
  HistoryTurn,
  TranscribeResponse,
  TranslateAndSuggestResponse,
  UtteranceLatencyTelemetry
} from "../../shared/types";
import type { LiveAudioSegment } from "./live-audio";
import { buildUtteranceLatencyTelemetry } from "./native-live-audio";

/**
 * Transport abstraction for Live Listen.
 *
 * Current implementation uses chunked browser-VAD segments over `/api/transcribe`
 * + `/api/translate-and-suggest`. Keeping this narrow contract lets a future
 * WebSocket / Gemini Live transport plug into the same UI turn lifecycle if needed.
 */
export interface LiveListenTransport {
  transcribe: (
    segment: LiveAudioSegment,
    signal?: AbortSignal
  ) => Promise<TranscribeResponse>;
  translateAndSuggest: (params: {
    sinhalaText: string;
    history: HistoryTurn[];
    conversationNote?: string;
    signal?: AbortSignal;
  }) => Promise<TranslateAndSuggestResponse>;
}

export interface LiveQueueCallbacks {
  getHistory: (excludeTurnId?: string) => HistoryTurn[];
  getConversationNote: () => string | undefined;
  createPlaceholderTurn: (params: {
    id: string;
    audioMs: number;
    clipId?: string;
    speakerLabel?: string;
  }) => void;
  updateTurnTranscribed: (turnId: string, stt: TranscribeResponse) => void;
  updateTurnTranslated: (
    turnId: string,
    translated: TranslateAndSuggestResponse
  ) => void;
  removeTurn: (turnId: string) => void;
  markTurnError: (turnId: string, message: string) => void;
  onPendingCountChange?: (count: number) => void;
  onLatencyTelemetry?: (
    turnId: string,
    telemetry: UtteranceLatencyTelemetry,
    clipId?: string
  ) => void;
  onAuthError?: (message: string) => void;
  onNonFatalError?: (message: string) => void;
}

export interface LiveQueueOptions {
  maxPending?: number;
  maxConcurrentStt?: number;
  /**
   * When true (offline-first Galaxy S24 mode), strictly serializes STT (`whisper.cpp`)
   * and Translation (`LiteRtLmTranslateBackend`) so both heavy models never contend
   * for peak RAM simultaneously.
   */
  serializeSttAndTranslate?: boolean;
  makeTurnId?: () => string;
  isAuthError?: (err: unknown) => boolean;
}

type SttOutcome =
  | { ok: true; stt: TranscribeResponse; sttDoneMs: number }
  | { ok: false; err: unknown };

interface QueuedTurn {
  id: string;
  audioEndMs: number;
  clipId?: string;
  sttResultPromise: Promise<SttOutcome>;
  cancelStt: () => void;
}

interface QueuedSttStart {
  start: () => void;
  cancel: () => void;
}

/**
 * Filters out empty, pure-punctuation, or symbol-only Whisper noise hallucinations
 * so Live Listen stays clean during street/café background noise.
 */
export function isNoiseOnlyTranscript(text: string): boolean {
  const cleaned = text.trim();
  if (!cleaned) return true;
  // Strip Live Listen speaker/language prefixes ([SI], [EN]) before checking for speech
  const withoutTags = cleaned.replace(/\[(SI|EN)\]/gi, "");
  const meaningful = withoutTags.replace(/[\s.,!?;:'"()[\]{}\-–—…~`/\\|_*]+/g, "");
  return meaningful.length === 0;
}

function defaultIsAuthError(err: unknown): boolean {
  return (
    typeof err === "object" &&
    err !== null &&
    "status" in err &&
    (err as { status?: unknown }).status === 401
  );
}

function defaultMakeId(): string {
  return typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `live_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
}

/**
 * Pipelined Live Listen processing queue:
 * 1. Never blocks browser VAD capture while network calls are in flight.
 * 2. Runs up to `maxConcurrentStt` (default 2) `/api/transcribe` calls concurrently
 *    so rapid back-to-back or overlapping utterances don't stall behind upload latency.
 * 3. Serializes `/api/translate-and-suggest` strictly in arrival order so turn N+1
 *    always receives turn N's freshly translated English context.
 * 4. Drops noise-only clips silently and enforces a bounded backlog (`maxPending`).
 */
export class LiveTurnQueue {
  private readonly transport: LiveListenTransport;
  private readonly callbacks: LiveQueueCallbacks;
  private readonly maxPending: number;
  private readonly maxConcurrentStt: number;
  private readonly serializeSttAndTranslate: boolean;
  private readonly makeTurnId: () => string;
  private readonly isAuthError: (err: unknown) => boolean;

  private sttStartQueue: QueuedSttStart[] = [];
  private activeSttCount = 0;
  private translateQueue: QueuedTurn[] = [];
  private activeTurnId: string | null = null;
  private activeTurnCancel: (() => void) | null = null;
  private inFlightControllers = new Set<AbortController>();
  private translating = false;
  private disposed = false;

  constructor(
    transport: LiveListenTransport,
    callbacks: LiveQueueCallbacks,
    options: LiveQueueOptions = {}
  ) {
    this.transport = transport;
    this.callbacks = callbacks;
    this.maxPending = options.maxPending ?? 4;
    this.serializeSttAndTranslate = options.serializeSttAndTranslate ?? false;
    this.maxConcurrentStt = this.serializeSttAndTranslate
      ? 1
      : (options.maxConcurrentStt ?? 2);
    this.makeTurnId = options.makeTurnId ?? defaultMakeId;
    this.isAuthError = options.isAuthError ?? defaultIsAuthError;
  }

  getPendingCount(): number {
    return this.translateQueue.length + (this.activeTurnId !== null ? 1 : 0);
  }

  /**
   * Enqueues a newly detected speech segment. Returns false if the queue is
   * saturated (prevents runaway API requests in very noisy environments).
   */
  enqueue(segment: LiveAudioSegment): boolean {
    if (this.disposed) return false;
    if (this.getPendingCount() >= this.maxPending) {
      this.safeCallback(
        () =>
          this.callbacks.onNonFatalError?.(
            "Still catching up on earlier speech — brief segment skipped."
          ),
        "onNonFatalError"
      );
      return false;
    }

    const id = this.makeTurnId();
    const audioEndMs = segment.audioEndMs ?? Date.now();
    this.callbacks.createPlaceholderTurn({
      id,
      audioMs: segment.durationMs,
      clipId: segment.clipId,
      speakerLabel: segment.speakerLabel
    });

    let settled = false;
    let resolveStt!: (res: SttOutcome) => void;
    const sttResultPromise = new Promise<SttOutcome>((resolve) => {
      resolveStt = (res) => {
        if (settled) return;
        settled = true;
        resolve(res);
      };
    });
    const cancelStt = () => {
      resolveStt({ ok: false, err: new Error("Live Listen cancelled") });
    };

    this.translateQueue.push({
      id,
      audioEndMs,
      clipId: segment.clipId,
      sttResultPromise,
      cancelStt
    });
    this.emitPendingCount();

    const startStt = () => {
      if (this.disposed) {
        cancelStt();
        return;
      }
      const controller =
        typeof AbortController !== "undefined" ? new AbortController() : null;
      if (controller) {
        this.inFlightControllers.add(controller);
      }
      this.activeSttCount++;
      void this.transport
        .transcribe(segment, controller?.signal)
        .then((stt) => {
          resolveStt({ ok: true, stt, sttDoneMs: stt.sttDoneMs ?? Date.now() });
        })
        .catch((err: unknown) => {
          resolveStt({ ok: false, err });
        })
        .finally(() => {
          if (controller) {
            this.inFlightControllers.delete(controller);
          }
          this.activeSttCount--;
          if (!this.serializeSttAndTranslate) {
            this.pumpSttQueue();
          }
        });
    };

    if (
      !this.serializeSttAndTranslate &&
      this.activeSttCount < this.maxConcurrentStt
    ) {
      startStt();
    } else if (
      this.serializeSttAndTranslate &&
      this.activeTurnId === null &&
      this.activeSttCount === 0 &&
      this.sttStartQueue.length === 0
    ) {
      startStt();
    } else {
      this.sttStartQueue.push({ start: startStt, cancel: cancelStt });
    }

    void this.pumpTranslateQueue();
    return true;
  }

  /**
   * Cancels pending work and removes unfinished placeholder turns (used when
   * switching conversations, clearing data, unmounting, or hitting 401 auth errors).
   */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    const pendingStarts = this.sttStartQueue;
    const pendingTurns = this.translateQueue;
    const activeId = this.activeTurnId;
    const activeCancel = this.activeTurnCancel;
    const controllers = Array.from(this.inFlightControllers);

    this.sttStartQueue = [];
    this.translateQueue = [];
    this.activeTurnId = null;
    this.activeTurnCancel = null;
    this.inFlightControllers.clear();
    this.translating = false;

    const abortReason =
      typeof DOMException !== "undefined"
        ? new DOMException("Live Listen cancelled", "AbortError")
        : Object.assign(new Error("Live Listen cancelled"), { name: "AbortError" });
    for (const controller of controllers) {
      controller.abort(abortReason);
    }

    activeCancel?.();
    for (const queued of pendingStarts) {
      queued.cancel();
    }
    for (const item of pendingTurns) {
      item.cancelStt();
    }

    if (activeId) {
      this.safeCallback(() => this.callbacks.removeTurn(activeId), "removeTurn");
    }
    for (const item of pendingTurns) {
      this.safeCallback(() => this.callbacks.removeTurn(item.id), "removeTurn");
    }
    this.emitPendingCount();
  }

  private pumpSttQueue(): void {
    if (this.disposed) return;
    while (this.activeSttCount < this.maxConcurrentStt && this.sttStartQueue.length > 0) {
      const nextStart = this.sttStartQueue.shift();
      nextStart?.start();
    }
  }

  private async pumpTranslateQueue(): Promise<void> {
    if (this.translating || this.disposed) return;
    this.translating = true;

    try {
      while (!this.disposed && this.translateQueue.length > 0) {
        const current = this.translateQueue.shift()!;
        this.activeTurnId = current.id;
        this.activeTurnCancel = current.cancelStt;
        if (
          this.serializeSttAndTranslate &&
          this.activeSttCount === 0 &&
          this.sttStartQueue.length > 0
        ) {
          this.sttStartQueue.shift()?.start();
        }
        const sttOutcome = await current.sttResultPromise;

        if (this.disposed) {
          return;
        }

        if (!sttOutcome.ok) {
          const err = sttOutcome.err;
          const message =
            err instanceof Error ? err.message : "Live transcription failed.";
          if (this.isAuthError(err)) {
            this.safeCallback(() => this.callbacks.onAuthError?.(message), "onAuthError");
            this.dispose();
            return;
          }
          this.safeCallback(
            () => this.callbacks.markTurnError(current.id, message),
            "markTurnError"
          );
          this.safeCallback(
            () => this.callbacks.onNonFatalError?.(message),
            "onNonFatalError"
          );
          this.activeTurnId = null;
          this.activeTurnCancel = null;
          this.emitPendingCount();
          continue;
        }

        const stt = sttOutcome.stt;
        const sttDoneMs = sttOutcome.sttDoneMs;
        if (isNoiseOnlyTranscript(stt.text)) {
          this.safeCallback(() => this.callbacks.removeTurn(current.id), "removeTurn");
          this.activeTurnId = null;
          this.activeTurnCancel = null;
          this.emitPendingCount();
          continue;
        }

        const cleanedStt: TranscribeResponse = {
          ...stt,
          text: stt.text.trim(),
          sttDoneMs
        };
        this.safeCallback(
          () => this.callbacks.updateTurnTranscribed(current.id, cleanedStt),
          "updateTurnTranscribed"
        );
        this.safeCallback(
          () =>
            this.callbacks.onLatencyTelemetry?.(
              current.id,
              buildUtteranceLatencyTelemetry({
                audioEndMs: current.audioEndMs,
                sttDoneMs,
                sttLatencyMs: cleanedStt.latencyMs,
                sttEngine: cleanedStt.engine
              }),
              current.clipId
            ),
          "onLatencyTelemetry"
        );

        const translateController =
          typeof AbortController !== "undefined" ? new AbortController() : null;
        if (translateController) {
          this.inFlightControllers.add(translateController);
        }

        try {
          const history = this.callbacks.getHistory(current.id);
          const conversationNote = this.callbacks.getConversationNote();
          const translated = await this.transport.translateAndSuggest({
            sinhalaText: cleanedStt.text,
            history,
            conversationNote,
            signal: translateController?.signal
          });
          const translateDoneMs = translated.translateDoneMs ?? Date.now();

          if (this.disposed) return;
          this.safeCallback(
            () =>
              this.callbacks.updateTurnTranslated(current.id, {
                ...translated,
                translateDoneMs
              }),
            "updateTurnTranslated"
          );
          const translationEngine =
            "translationEngine" in translated &&
            typeof (translated as { translationEngine?: unknown }).translationEngine === "string"
              ? (translated as { translationEngine: string }).translationEngine
              : undefined;
          this.safeCallback(
            () =>
              this.callbacks.onLatencyTelemetry?.(
                current.id,
                buildUtteranceLatencyTelemetry({
                  audioEndMs: current.audioEndMs,
                  sttDoneMs,
                  translateDoneMs,
                  sttLatencyMs: cleanedStt.latencyMs,
                  sttEngine: cleanedStt.engine,
                  translationEngine
                }),
                current.clipId
              ),
            "onLatencyTelemetry"
          );
        } catch (err) {
          if (this.disposed) return;
          const message =
            err instanceof Error ? err.message : "Live translation failed.";
          if (this.isAuthError(err)) {
            this.safeCallback(() => this.callbacks.onAuthError?.(message), "onAuthError");
            this.dispose();
            return;
          }
          this.safeCallback(
            () => this.callbacks.markTurnError(current.id, message),
            "markTurnError"
          );
          this.safeCallback(
            () => this.callbacks.onNonFatalError?.(message),
            "onNonFatalError"
          );
        } finally {
          if (translateController) {
            this.inFlightControllers.delete(translateController);
          }
        }

        this.activeTurnId = null;
        this.activeTurnCancel = null;
        this.emitPendingCount();
      }
    } finally {
      const hadActive = this.activeTurnId !== null;
      this.activeTurnId = null;
      this.activeTurnCancel = null;
      this.translating = false;
      if (hadActive && !this.disposed) {
        this.emitPendingCount();
      }
    }
  }

  private safeCallback(fn: () => void, label: string): void {
    try {
      fn();
    } catch (err) {
      console.warn(`[LiveTurnQueue] Callback "${label}" threw:`, err);
    }
  }

  private emitPendingCount(): void {
    this.safeCallback(
      () => this.callbacks.onPendingCountChange?.(this.getPendingCount()),
      "onPendingCountChange"
    );
  }
}
