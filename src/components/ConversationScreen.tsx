import React, { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  AudioLines,
  BookOpen,
  History,
  Keyboard,
  Languages,
  MessageSquarePlus,
  Mic,
  Pause,
  Play,
  RotateCcw,
  Settings,
  ShieldCheck,
  Sparkles,
  Square,
  WifiOff,
  X
} from "lucide-react";
import type {
  AppSettings,
  Conversation,
  InputMode,
  PresetId,
  SuggestedReply,
  Turn,
  VadSensitivity
} from "../../shared/types";
import type { AppErrorState, LiveListenState } from "../App";
import { startAudioRecording, type ActiveRecording } from "../lib/audio";
import { triggerHaptic } from "../lib/haptics";
import type { EffectiveRoute } from "../lib/hybrid-client";
import { CONVERSATION_PRESETS } from "../lib/presets";
import { VAD_SENSITIVITY_PRESETS } from "../lib/vad";
import { SinhalineLogo } from "./SinhalineLogo";

interface ConversationScreenProps {
  conversation: Conversation;
  settings: AppSettings;
  isOnline: boolean;
  effectiveRoute: EffectiveRoute;
  offlineSttAvailable: boolean;
  offlineTranslateAvailable: boolean;
  consentDismissed: boolean;
  onDismissConsent: () => void;
  suggestedReplies: SuggestedReply[];
  busyLabel: string | null;
  errorState: AppErrorState | null;
  onClearError: () => void;
  onOpenHistory: () => void;
  onOpenSettings: () => void;
  onApplyPreset: (presetId: PresetId) => void;
  onSelectTurn: (turn: Turn) => void;
  onRetryTurn?: (turn: Turn) => void;
  onDismissTurn: (turnId: string) => void;
  onSelectSuggestedReply: (reply: SuggestedReply) => void;
  onOpenCustomReply: () => void;
  onOpenPhrasebook: () => void;
  onRecordedAudio: (blob: Blob, mimeType: string, durationMs: number) => Promise<void>;
  onRecordStart?: () => void;
  onSubmitTypedSinhala: (sinhalaText: string) => Promise<void>;
  rerecordTurnId: string | null;
  onCancelRerecord: () => void;
  inputMode: InputMode;
  onChangeInputMode: (mode: InputMode) => void;
  liveState: LiveListenState;
  liveGeminiAvailable: boolean;
  onStartLiveListen: () => void;
  onStopLiveListen: () => void;
  onToggleLivePause: () => void;
  onChangeVadSensitivity: (sensitivity: VadSensitivity) => void;
}

const SENSITIVITY_OPTIONS: readonly VadSensitivity[] = ["quiet", "balanced", "noisy"];

function formatTimer(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function ConversationScreen({
  conversation,
  settings,
  isOnline,
  effectiveRoute,
  offlineSttAvailable,
  offlineTranslateAvailable,
  consentDismissed,
  onDismissConsent,
  suggestedReplies,
  busyLabel,
  errorState,
  onClearError,
  onOpenHistory,
  onOpenSettings,
  onApplyPreset,
  onSelectTurn,
  onRetryTurn,
  onDismissTurn,
  onSelectSuggestedReply,
  onOpenCustomReply,
  onOpenPhrasebook,
  onRecordedAudio,
  onRecordStart,
  onSubmitTypedSinhala,
  rerecordTurnId,
  onCancelRerecord,
  inputMode,
  onChangeInputMode,
  liveState,
  liveGeminiAvailable,
  onStartLiveListen,
  onStopLiveListen,
  onToggleLivePause,
  onChangeVadSensitivity
}: ConversationScreenProps) {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [showTypeBox, setShowTypeBox] = useState(false);
  const [typedSinhala, setTypedSinhala] = useState("");
  const [micError, setMicError] = useState<string | null>(null);

  const recordingRef = useRef<ActiveRecording | null>(null);
  const startingRecordingRef = useRef(false);
  const mountedRef = useRef(true);
  const finishHoldRef = useRef<(e?: React.PointerEvent<HTMLButtonElement>) => Promise<void>>(
    async () => {}
  );
  const pointerHeldRef = useRef(false);
  const activePointerIdRef = useRef<number | null>(null);
  const threadEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [conversation.turns.length, busyLabel, liveState.pendingCount]);

  useEffect(() => {
    if (!isRecording) {
      setElapsedSec(0);
      return;
    }
    const timer = window.setInterval(() => {
      setElapsedSec((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isRecording]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      pointerHeldRef.current = false;
      activePointerIdRef.current = null;
      recordingRef.current?.cancel();
      recordingRef.current = null;
    };
  }, []);

  const canCaptureSpeech = effectiveRoute === "online" || offlineSttAvailable;
  const canTranslateTyped = effectiveRoute === "online" || offlineTranslateAvailable;
  const canStartLive =
    effectiveRoute === "offline"
      ? offlineSttAvailable
      : liveGeminiAvailable || offlineSttAvailable;

  const beginHold = async (e: React.PointerEvent<HTMLButtonElement>) => {
    if (busyLabel || isRecording || startingRecordingRef.current || !canCaptureSpeech) return;
    startingRecordingRef.current = true;
    onRecordStart?.();
    e.preventDefault();
    setMicError(null);
    onClearError();
    pointerHeldRef.current = true;
    activePointerIdRef.current = e.pointerId;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore if synthetic event
    }

    try {
      const rec = await startAudioRecording(() => {
        // Auto-stop reached at 60s
        void finishHoldRef.current();
      });
      if (!mountedRef.current) {
        rec.cancel();
        return;
      }
      if (!pointerHeldRef.current) {
        // User released while getUserMedia prompt was open
        const result = await rec.stop();
        if (!mountedRef.current) return;
        if (result.durationMs >= 350 && result.blob.size >= 200) {
          triggerHaptic("stop");
          await onRecordedAudio(result.blob, result.mimeType, result.durationMs);
        }
        return;
      }
      recordingRef.current = rec;
      setIsRecording(true);
      triggerHaptic("start");
    } catch (err) {
      pointerHeldRef.current = false;
      activePointerIdRef.current = null;
      if (!mountedRef.current) return;
      triggerHaptic("error");
      setMicError(err instanceof Error ? err.message : "Could not start recording.");
    } finally {
      startingRecordingRef.current = false;
    }
  };

  const finishHold = async (e?: React.PointerEvent<HTMLButtonElement>) => {
    if (e) {
      e.preventDefault();
      if (activePointerIdRef.current !== null && e.pointerId !== activePointerIdRef.current) {
        return;
      }
    }
    pointerHeldRef.current = false;
    activePointerIdRef.current = null;

    const rec = recordingRef.current;
    if (!rec) {
      if (mountedRef.current) {
        setIsRecording(false);
      }
      return;
    }

    recordingRef.current = null;
    if (mountedRef.current) {
      setIsRecording(false);
    }
    triggerHaptic("stop");

    try {
      const { blob, mimeType, durationMs } = await rec.stop();
      if (!mountedRef.current) return;
      if (durationMs < 350 || blob.size < 200) {
        triggerHaptic("error");
        setMicError("Recording was too short. Hold the button while speaking.");
        return;
      }
      await onRecordedAudio(blob, mimeType, durationMs);
    } catch (err) {
      if (!mountedRef.current) return;
      triggerHaptic("error");
      setMicError(err instanceof Error ? err.message : "Recording failed.");
    }
  };

  finishHoldRef.current = finishHold;

  const handleTypedSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = typedSinhala.trim();
    if (!cleaned || busyLabel) return;
    setTypedSinhala("");
    setShowTypeBox(false);
    try {
      await onSubmitTypedSinhala(cleaned);
    } catch (err) {
      if (mountedRef.current) {
        setMicError(
          err instanceof Error ? err.message : "Could not submit typed Sinhala."
        );
      }
    }
  };

  const activeErrorMessage = micError || errorState?.message || null;
  const showAuthShortcut = !micError && Boolean(errorState?.isAuthError);

  return (
    <div className={`flex h-full flex-col bg-stone-50 text-scale-${settings.textSize}`}>
      {/* Header */}
      <header className="sticky top-0 z-20 flex items-center justify-between border-b border-stone-200 bg-white/95 px-3 pb-2.5 pt-[max(0.625rem,env(safe-area-inset-top))] backdrop-blur">
        <button
          type="button"
          onClick={onOpenHistory}
          aria-label="Open conversation history"
          className="flex h-11 min-w-11 items-center justify-center rounded-xl text-stone-700 hover:bg-stone-100 active:bg-stone-200"
        >
          <History className="h-5 w-5" />
        </button>

        <div className="flex min-w-0 flex-1 items-center justify-center gap-2 px-2">
          <SinhalineLogo className="h-7 w-7 shrink-0" />
          <div className="min-w-0 text-left">
            <h1 className="truncate text-sm font-semibold text-stone-900">
              {conversation.title}
            </h1>
            {conversation.note ? (
              <p className="truncate text-[11px] text-teal-700">{conversation.note}</p>
            ) : (
              <p className="truncate text-[11px] text-stone-500">
                Sinhaline · Sinhala ↔ English
              </p>
            )}
          </div>
        </div>

        <button
          type="button"
          onClick={onOpenSettings}
          aria-label="Open settings"
          className="flex h-11 min-w-11 items-center justify-center rounded-xl text-stone-700 hover:bg-stone-100 active:bg-stone-200"
        >
          <Settings className="h-5 w-5" />
        </button>
      </header>

      {/* Main Scrollable Thread */}
      <main className="flex-1 space-y-3 overflow-y-auto px-3 py-3">
        {(effectiveRoute === "offline" || !isOnline) && (
          <div className="flex items-start gap-2.5 rounded-2xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-950">
            <WifiOff className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div>
              <p className="font-semibold">
                {settings.connectivityMode === "offline"
                  ? "Offline mode active"
                  : "You are offline"}
              </p>
              <p className="mt-0.5 text-amber-900">
                {offlineSttAvailable
                  ? "On-device Whisper STT and offline translation are active for Hold-to-Talk, Live Listen, and typed Sinhala."
                  : "Offline Sinhala → Singlish, Sri Lanka phrasebook replies, and typed Sinhala work right now. Reconnect or load an offline Whisper model in Settings for offline voice."}
              </p>
            </div>
          </div>
        )}

        {!consentDismissed && (
          <div className="rounded-2xl border border-teal-200 bg-teal-50/80 p-3 text-xs text-teal-950 shadow-xs">
            <div className="flex items-start gap-2.5">
              <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
              <div className="flex-1 space-y-1">
                <p className="font-semibold">Live conversation reminder</p>
                <p className="leading-relaxed text-teal-900">
                  Audio is recorded only while you hold the button or while Live Listen is active, and is discarded after transcription. Ask the other person if they are okay with using a translator, and avoid sensitive passwords or bank details on free tiers.
                </p>
              </div>
              <button
                type="button"
                onClick={onDismissConsent}
                aria-label="Dismiss reminder"
                className="rounded-lg p-1 text-teal-700 hover:bg-teal-100"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>
        )}

        {conversation.turns.length === 0 && !busyLabel && (
          <div className="mx-auto my-4 max-w-sm space-y-3 rounded-2xl border border-dashed border-stone-300 bg-white p-4 text-center">
            <div className="flex justify-center">
              <SinhalineLogo className="h-10 w-10" />
            </div>
            <div>
              <p className="text-sm font-semibold text-stone-900">
                Ready to translate
              </p>
              <p className="mt-1 text-xs leading-relaxed text-stone-500">
                Hold to talk for one turn at a time, or switch to Live Listen for hands-free translation.
              </p>
            </div>
            <div className="space-y-1.5 pt-1">
              <p className="text-[11px] font-medium uppercase tracking-wide text-stone-500">
                Quick scenario preset
              </p>
              <div className="flex flex-wrap justify-center gap-1.5">
                {CONVERSATION_PRESETS.map((preset) => {
                  const selected = conversation.presetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => onApplyPreset(preset.id)}
                      className={`min-h-9 rounded-full border px-3 text-xs font-medium transition ${
                        selected
                          ? "border-teal-700 bg-teal-700 text-white"
                          : "border-stone-200 bg-stone-50 text-stone-700 hover:bg-stone-100"
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        {conversation.turns.map((turn) => {
          const isThem = turn.speaker === "them";
          const isTranscribing = turn.status === "transcribing";
          const isTranslating = turn.status === "translating";
          const isError = turn.status === "error";

          if (isThem && isTranscribing) {
            return (
              <div key={turn.id} className="flex justify-start" role="status" aria-live="polite">
                <div className="max-w-[88%] rounded-2xl rounded-tl-sm border border-teal-200 bg-white px-3.5 py-2.5 shadow-xs">
                  <div className="mb-1 flex items-center gap-1.5 text-[11px] text-teal-700">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-teal-600" />
                    <span className="font-medium">Live · Transcribing speech...</span>
                  </div>
                  <div className="h-4 w-40 animate-pulse rounded bg-stone-100" />
                </div>
              </div>
            );
          }

          if (isThem && isError && !turn.sinhalaText) {
            return (
              <div key={turn.id} className="flex justify-start">
                <div className="flex max-w-[88%] items-start gap-2 rounded-2xl rounded-tl-sm border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-800 shadow-xs">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                  <div className="flex-1">
                    <p className="font-medium">Live clip could not be transcribed</p>
                    {turn.errorMessage && (
                      <p className="mt-0.5 text-[11px] text-rose-700">{turn.errorMessage}</p>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => onDismissTurn(turn.id)}
                    aria-label="Dismiss failed clip"
                    className="rounded p-0.5 text-rose-600 hover:bg-rose-100"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            );
          }

          return (
            <div
              key={turn.id}
              className={`flex ${isThem ? "justify-start" : "justify-end"}`}
            >
              <div
                role="button"
                tabIndex={isTranslating ? -1 : 0}
                aria-disabled={isTranslating || undefined}
                onClick={() => {
                  if (!isTranslating) onSelectTurn(turn);
                }}
                onKeyDown={(e) => {
                  if (isTranslating) return;
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onSelectTurn(turn);
                  }
                }}
                className={`max-w-[88%] rounded-2xl px-3.5 py-2.5 text-left shadow-xs transition ${
                  isTranslating ? "cursor-default" : "cursor-pointer active:scale-[0.99]"
                } ${
                  isThem
                    ? "rounded-tl-sm border border-stone-200 bg-white text-stone-900"
                    : "rounded-tr-sm bg-teal-700 text-white"
                }`}
              >
                <div className="mb-1 flex flex-wrap items-center justify-between gap-1.5 text-[11px] opacity-85">
                  <span className="font-medium">
                    {isThem
                      ? turn.captureMode === "live"
                        ? "Them · Live"
                        : "Them (Sinhala)"
                      : `You (${turn.register ?? "polite"})`}
                  </span>
                  <div className="flex flex-wrap items-center gap-1">
                    {isThem && turn.sttEngine === "whisper-native" && (
                      <span
                        title="Transcribed on-device with Whisper"
                        className="inline-flex items-center rounded-full bg-emerald-100 px-1.5 py-0.5 text-[10px] font-medium text-emerald-800"
                      >
                        On-device
                      </span>
                    )}
                    {isThem && turn.translationEngine === "offline-model" && (
                      <span
                        title="Translated with local on-device model"
                        className="inline-flex items-center rounded-full bg-emerald-100 px-1.5 py-0.5 text-[10px] font-medium text-emerald-800"
                      >
                        Offline model
                      </span>
                    )}
                    {isThem && turn.translationEngine === "offline-rules" && (
                      <span
                        title="Translated using offline phrasebook & Singlish rules"
                        className="inline-flex items-center rounded-full bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800"
                      >
                        Offline rules
                      </span>
                    )}
                    {isThem && turn.fallbackFrom && turn.sttEngine !== "whisper-native" && (
                      <span
                        title={`Fallback from ${turn.fallbackFrom}`}
                        className="inline-flex items-center rounded-full bg-sky-100 px-1.5 py-0.5 text-[10px] font-medium text-sky-800"
                      >
                        Gemini fallback
                      </span>
                    )}
                    {turn.isUncertain && (
                      <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800">
                        <AlertTriangle className="h-3 w-3" />
                        Uncertain
                      </span>
                    )}
                  </div>
                </div>

                {isThem ? (
                  <>
                    <p
                      className="font-sinhala whitespace-pre-line leading-relaxed text-stone-900"
                      style={{ fontSize: "var(--si-base)" }}
                    >
                      {turn.sinhalaText}
                    </p>
                    {isTranslating ? (
                      <div className="mt-1.5 flex items-center gap-2 border-t border-stone-100 pt-1.5 text-xs text-teal-700">
                        <span className="h-2 w-2 animate-pulse rounded-full bg-teal-600" />
                        <span>Translating to English...</span>
                      </div>
                    ) : isError ? (
                      <div className="mt-1.5 flex items-center justify-between gap-2 border-t border-rose-100 pt-1.5 text-xs text-rose-700">
                        <p className="flex-1">
                          {turn.errorMessage || "Translation failed — tap to retry."}
                        </p>
                        {isThem && isError && turn.sinhalaText && (
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onRetryTurn?.(turn);
                            }}
                            disabled={Boolean(busyLabel)}
                            className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-xs font-semibold text-rose-800 hover:bg-rose-100 active:bg-rose-200 disabled:opacity-50"
                          >
                            <RotateCcw className="h-3 w-3" />
                            <span>Retry</span>
                          </button>
                        )}
                      </div>
                    ) : (
                      <p
                        className="mt-1.5 whitespace-pre-line border-t border-stone-100 pt-1.5 font-medium leading-snug text-stone-800"
                        style={{ fontSize: "var(--en-base)" }}
                      >
                        {turn.englishText}
                      </p>
                    )}
                    {turn.uncertaintyNote && (
                      <p className="mt-1 text-xs text-amber-700">
                        {turn.uncertaintyNote}
                      </p>
                    )}
                    {!isTranslating && !isError && (
                      <p className="mt-1 text-[10px] text-stone-400">
                        Tap to edit Sinhala or re-record
                      </p>
                    )}
                  </>
                ) : (
                  <>
                    <p
                      className="font-medium leading-snug"
                      style={{ fontSize: "var(--en-base)" }}
                    >
                      {turn.englishText}
                    </p>
                    <p
                      className="font-sinhala mt-1.5 border-t border-teal-600/60 pt-1.5 leading-relaxed text-teal-50"
                      style={{ fontSize: "var(--si-base)" }}
                    >
                      {turn.sinhalaText}
                    </p>
                    {settings.showSinglish && turn.singlishText && (
                      <p className="mt-1 text-xs italic text-teal-100">
                        {turn.singlishText}
                      </p>
                    )}
                  </>
                )}
              </div>
            </div>
          );
        })}

        {busyLabel && (
          <div className="flex justify-start" role="status" aria-live="polite">
            <div className="inline-flex items-center gap-2 rounded-2xl border border-teal-200 bg-white px-3.5 py-2.5 text-sm text-teal-800 shadow-xs">
              <span className="h-2.5 w-2.5 animate-pulse rounded-full bg-teal-600" />
              <span>{busyLabel}</span>
            </div>
          </div>
        )}

        <div ref={threadEndRef} />
      </main>

      {/* Bottom Dock: Suggested Chips, Alerts, Hold-to-Record */}
      <footer className="space-y-2 border-t border-stone-200 bg-white px-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] pt-2.5">
        {activeErrorMessage && (
          <div
            role="alert"
            className="flex items-start justify-between gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
          >
            <div className="flex-1 space-y-1">
              <p>{activeErrorMessage}</p>
              {showAuthShortcut && (
                <button
                  type="button"
                  onClick={onOpenSettings}
                  className="font-semibold text-rose-900 underline"
                >
                  Open Settings to enter access code
                </button>
              )}
            </div>
            <button
              type="button"
              onClick={() => {
                setMicError(null);
                onClearError();
              }}
              aria-label="Dismiss error"
              className="shrink-0 rounded p-0.5 hover:bg-rose-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {rerecordTurnId && (
          <div className="flex items-center justify-between rounded-xl border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs text-amber-900">
            <span>Re-recording selected turn — hold button below</span>
            <button
              type="button"
              onClick={onCancelRerecord}
              className="font-semibold underline"
            >
              Cancel
            </button>
          </div>
        )}

        {/* Suggested Reply Chips + Write / Type */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
          {suggestedReplies.map((chip, idx) => (
            <button
              key={`${chip.english}-${idx}`}
              type="button"
              onClick={() => onSelectSuggestedReply(chip)}
              className="inline-flex min-h-10 shrink-0 items-center gap-1.5 rounded-full border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs font-medium text-teal-900 hover:bg-teal-100 active:bg-teal-200"
            >
              <Sparkles className="h-3.5 w-3.5 text-teal-700" />
              <span>{chip.english}</span>
            </button>
          ))}
          <button
            type="button"
            onClick={onOpenCustomReply}
            className="inline-flex min-h-10 shrink-0 items-center gap-1.5 rounded-full border border-stone-300 bg-white px-3 py-1.5 text-xs font-medium text-stone-800 hover:bg-stone-100"
          >
            <MessageSquarePlus className="h-3.5 w-3.5 text-stone-600" />
            <span>Write reply</span>
          </button>
          <button
            type="button"
            onClick={onOpenPhrasebook}
            title="Browse offline Sinhala phrasebook"
            className="inline-flex min-h-10 shrink-0 items-center gap-1.5 rounded-full border border-stone-300 bg-white px-3 py-1.5 text-xs font-medium text-stone-800 hover:bg-stone-100"
          >
            <BookOpen className="h-3.5 w-3.5 text-teal-700" />
            <span>Phrasebook</span>
          </button>
          <button
            type="button"
            onClick={() => setShowTypeBox((prev) => !prev)}
            title="Type Sinhala text directly without mic"
            className="inline-flex min-h-10 shrink-0 items-center gap-1 rounded-full border border-stone-200 bg-stone-50 px-2.5 py-1.5 text-xs text-stone-600 hover:bg-stone-100"
          >
            <Keyboard className="h-3.5 w-3.5" />
            <span>Type</span>
          </button>
        </div>

        {showTypeBox && (
          <form onSubmit={handleTypedSubmit} className="flex gap-2">
            <input
              type="text"
              value={typedSinhala}
              onChange={(e) => setTypedSinhala(e.target.value)}
              placeholder="Paste or type Sinhala / Singlish..."
              className="font-sinhala min-h-11 flex-1 rounded-xl border border-stone-300 px-3 text-base focus:border-teal-600 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!typedSinhala.trim() || Boolean(busyLabel) || !canTranslateTyped}
              className="min-h-11 rounded-xl bg-teal-700 px-4 text-sm font-semibold text-white disabled:opacity-50"
            >
              Go
            </button>
          </form>
        )}

        {/* Input Mode Switcher: Hold to Talk vs Hands-Free Live Listen */}
        {!rerecordTurnId && (
          <div
            role="tablist"
            aria-label="Recording mode"
            className="grid grid-cols-2 gap-1 rounded-xl bg-stone-100 p-1"
          >
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "ptt"}
              disabled={isRecording}
              onClick={() => onChangeInputMode("ptt")}
              className={`flex min-h-9 items-center justify-center gap-1.5 rounded-lg text-xs font-semibold transition ${
                inputMode === "ptt"
                  ? "bg-white text-stone-900 shadow-xs"
                  : "text-stone-600 hover:text-stone-900"
              }`}
            >
              <Mic className="h-3.5 w-3.5" />
              <span>Hold to Talk</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "live"}
              disabled={isRecording}
              onClick={() => onChangeInputMode("live")}
              className={`flex min-h-9 items-center justify-center gap-1.5 rounded-lg text-xs font-semibold transition ${
                inputMode === "live"
                  ? "bg-white text-teal-800 shadow-xs"
                  : "text-stone-600 hover:text-stone-900"
              }`}
            >
              <AudioLines
                className={`h-3.5 w-3.5 ${liveState.active && !liveState.paused ? "animate-pulse text-teal-700" : ""}`}
              />
              <span>Live Listen</span>
              {liveState.active && (
                <span className="h-2 w-2 rounded-full bg-rose-500" aria-hidden="true" />
              )}
            </button>
          </div>
        )}

        {inputMode === "live" && !rerecordTurnId ? (
          <div className="space-y-2">
            {/* Compact Live VAD Controls: Mic Sensitivity + Bilingual EN/SI Toggle */}
            <div className="flex flex-wrap items-center justify-between gap-1.5">
              <div
                className="inline-flex items-center gap-1 rounded-full border border-stone-200 bg-stone-50 p-0.5"
                role="group"
                aria-label="Microphone sensitivity"
              >
                {SENSITIVITY_OPTIONS.map((sens) => {
                  const active = settings.vadSensitivity === sens;
                  return (
                    <button
                      key={sens}
                      type="button"
                      onClick={() => onChangeVadSensitivity(sens)}
                      className={`min-h-7 rounded-full px-2.5 text-[11px] font-medium transition ${
                        active
                          ? "bg-teal-700 text-white"
                          : "text-stone-600 hover:text-stone-900"
                      }`}
                    >
                      {VAD_SENSITIVITY_PRESETS[sens].shortLabel}
                    </button>
                  );
                })}
              </div>

              <span
                title={
                  effectiveRoute === "offline"
                    ? "Live Listen routes Silero VAD chunks to on-device Whisper while offline"
                    : "Live Listen routes Silero VAD chunks to Gemini Flash Audio to separate overlapping English & Sinhala speech while preserving Modal credits"
                }
                className={`inline-flex min-h-8 items-center gap-1 rounded-full border px-2.5 text-[11px] font-medium ${
                  effectiveRoute === "offline"
                    ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                    : "border-sky-200 bg-sky-50 text-sky-900"
                }`}
              >
                <Languages className="h-3.5 w-3.5" />
                <span>
                  {effectiveRoute === "offline" ? "On-Device Whisper" : "Gemini EN+SI"}
                  {liveState.active && liveState.vadBackend
                    ? ` · ${liveState.vadBackend === "silero" ? "Silero" : "Energy"}`
                    : ""}
                </span>
              </span>
            </div>

            {/* Live Listen Primary Action Bar (80px tall) */}
            {!liveState.active ? (
              <button
                type="button"
                disabled={
                  !canStartLive ||
                  liveState.starting ||
                  Boolean(busyLabel)
                }
                onClick={onStartLiveListen}
                className="flex h-20 w-full flex-col items-center justify-center gap-0.5 rounded-2xl bg-teal-700 px-4 text-white shadow-sm transition hover:bg-teal-800 active:scale-[0.99] active:bg-teal-900 disabled:opacity-55"
              >
                <div className="flex items-center gap-2 text-base font-semibold">
                  <AudioLines className="h-6 w-6 shrink-0" />
                  <span>
                    {effectiveRoute === "offline" && !offlineSttAvailable
                      ? "Offline — Load Whisper Model"
                      : effectiveRoute === "online" && !liveGeminiAvailable && !offlineSttAvailable
                        ? "Gemini Audio Not Configured"
                        : liveState.starting
                          ? "Starting Silero VAD..."
                          : "Start Live Listen"}
                  </span>
                </div>
                <span className="text-[11px] text-teal-100">
                  {effectiveRoute === "offline"
                    ? "Hands-free Silero VAD · On-device Whisper STT"
                    : "Hands-free Silero VAD via Gemini · separates overlapping EN & SI"}
                </span>
              </button>
            ) : (
              <div className="flex items-stretch gap-2">
                <button
                  type="button"
                  onClick={onStopLiveListen}
                  className={`relative flex h-20 flex-1 flex-col items-center justify-center gap-1 overflow-hidden rounded-2xl px-3 text-white shadow-sm transition active:scale-[0.99] ${
                    liveState.paused
                      ? "bg-stone-700 hover:bg-stone-800"
                      : liveState.isSpeaking
                        ? "bg-rose-600 ring-4 ring-rose-200"
                        : "bg-teal-700 hover:bg-teal-800"
                  }`}
                >
                  <div className="flex items-center gap-2 text-sm font-semibold">
                    <Square className="h-4 w-4 shrink-0 fill-current" />
                    <span className="truncate">
                      {liveState.paused
                        ? "Live Paused — Tap to Stop"
                        : liveState.mutedByTts
                          ? "Muted for Read-Aloud — Stop"
                          : liveState.isSpeaking
                            ? `Hearing Speech (${Math.max(1, Math.round(liveState.activeSpeechMs / 1000))}s) — Stop`
                            : "Listening Live — Tap to Stop"}
                    </span>
                  </div>

                  {/* Real-time VAD audio level meter */}
                  <div className="flex w-full max-w-[210px] items-center gap-2">
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/25">
                      <div
                        className="h-full rounded-full bg-white transition-[width] duration-75"
                        style={{
                          width: `${Math.round(
                            Math.max(
                              liveState.paused || liveState.mutedByTts ? 0 : 4,
                              liveState.level * 100
                            )
                          )}%`
                        }}
                      />
                    </div>
                    {liveState.pendingCount > 0 && (
                      <span className="shrink-0 rounded-full bg-black/20 px-1.5 py-0.5 text-[10px] font-medium">
                        {liveState.pendingCount} in queue
                      </span>
                    )}
                  </div>
                </button>

                <button
                  type="button"
                  onClick={onToggleLivePause}
                  aria-label={liveState.paused ? "Resume Live Listen" : "Pause Live Listen"}
                  className={`flex h-20 w-20 shrink-0 flex-col items-center justify-center gap-1 rounded-2xl border text-xs font-semibold shadow-xs transition active:scale-[0.98] ${
                    liveState.paused
                      ? "border-teal-300 bg-teal-50 text-teal-900 hover:bg-teal-100"
                      : "border-stone-200 bg-stone-100 text-stone-800 hover:bg-stone-200"
                  }`}
                >
                  {liveState.paused ? (
                    <>
                      <Play className="h-5 w-5" />
                      <span>Resume</span>
                    </>
                  ) : (
                    <>
                      <Pause className="h-5 w-5" />
                      <span>Pause</span>
                    </>
                  )}
                </button>
              </div>
            )}
          </div>
        ) : (
          /* Large Hold-to-Record Button */
          <button
            type="button"
            disabled={Boolean(busyLabel) || !canCaptureSpeech}
            onPointerDown={beginHold}
            onPointerUp={finishHold}
            onPointerCancel={finishHold}
            onContextMenu={(e) => e.preventDefault()}
            className={`no-touch-callout flex h-20 w-full items-center justify-center gap-3 rounded-2xl px-4 text-base font-semibold shadow-sm transition ${
              isRecording
                ? "scale-[0.99] bg-rose-600 text-white ring-4 ring-rose-200"
                : "bg-teal-700 text-white hover:bg-teal-800 active:scale-[0.99] active:bg-teal-900 disabled:opacity-55"
            }`}
          >
            <Mic className={`h-6 w-6 shrink-0 ${isRecording ? "animate-pulse" : ""}`} />
            <span className="truncate">
              {isRecording
                ? `Recording ${formatTimer(elapsedSec)} / 1:00 — Release`
                : !canCaptureSpeech
                  ? "Offline — Load Whisper Model"
                  : busyLabel
                    ? busyLabel
                    : rerecordTurnId
                      ? "Hold to Re-record"
                      : effectiveRoute === "offline"
                        ? "Hold to Record (On-Device)"
                        : "Hold to Record Sinhala"}
            </span>
          </button>
        )}

        <p className="text-center text-[11px] text-stone-400">
          Translations may contain errors. Verify prices, times, and important details.
        </p>
      </footer>
    </div>
  );
}
