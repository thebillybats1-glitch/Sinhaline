import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowLeftRight,
  AudioLines,
  BookOpen,
  ChevronDown,
  ChevronRight,
  Download,
  Keyboard,
  Languages,
  MessageSquarePlus,
  Mic,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  WifiOff,
  X
} from "lucide-react";
import type {
  AppSettings,
  Conversation,
  InputMode,
  LiveScenarioId,
  PresetId,
  SuggestedReply,
  Turn,
  VadSensitivity
} from "../../shared/types";
import type { AppErrorState, LiveListenState } from "../App";
import { startAudioRecording, type ActiveRecording } from "../lib/audio";
import { triggerHaptic } from "../lib/haptics";
import type { EffectiveRoute } from "../lib/hybrid-client";
import { CONVERSATION_PRESETS, LIVE_SCENARIO_PRESETS } from "../lib/presets";
import { VAD_SENSITIVITY_PRESETS } from "../lib/vad";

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
  onChangeLiveScenario?: (scenario: LiveScenarioId) => void;
  onCatchLast15s?: () => Promise<void> | void;
  onExportFineTunePack?: () => Promise<void> | void;
}

const SENSITIVITY_OPTIONS: readonly VadSensitivity[] = ["quiet", "balanced", "noisy"];

function formatTimer(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

interface ParsedTurnDisplay {
  primaryText: string;
  primaryKind: "english" | "approx" | "singlish";
  singlish: string | null;
  keywords: string[];
  fallbackNotice: string | null;
  hasDetails: boolean;
  detailSummary: string;
}

function splitKeywords(raw: string): string[] {
  const items: string[] = [];
  let current = "";
  let depth = 0;
  for (const ch of raw) {
    if (ch === "(") depth++;
    else if (ch === ")" && depth > 0) depth--;
    if (ch === "," && depth === 0) {
      const trimmed = current.trim();
      if (trimmed) items.push(trimmed);
      current = "";
    } else {
      current += ch;
    }
  }
  const tail = current.trim();
  if (tail) items.push(tail);
  return items;
}

function parseTurnDisplay(turn: Turn): ParsedTurnDisplay {
  const rawEnglish = (turn.englishText || "").trim();
  const lines = rawEnglish
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  let singlish: string | null = turn.singlishText?.trim() || null;
  let closestPhrase: string | null = null;
  let keywords: string[] = [];
  const mainLines: string[] = [];

  for (const line of lines) {
    if (/^Singlish:\s*/i.test(line)) {
      const val = line.replace(/^Singlish:\s*/i, "").trim();
      if (val && !singlish) singlish = val;
    } else if (/^Closest phrase:\s*/i.test(line)) {
      const val = line.replace(/^Closest phrase:\s*/i, "").trim();
      if (val) closestPhrase = val;
    } else if (/^Keywords:\s*/i.test(line)) {
      const val = line.replace(/^Keywords:\s*/i, "").trim();
      if (val) keywords = splitKeywords(val);
    } else {
      mainLines.push(line);
    }
  }

  let fallbackNotice = turn.uncertaintyNote?.trim() || null;
  if (fallbackNotice) {
    const embeddedSinglish = fallbackNotice.match(/(?:·\s*)?Singlish:\s*(.+)$/i);
    if (embeddedSinglish?.[1]) {
      if (!singlish) singlish = embeddedSinglish[1].trim();
      fallbackNotice = fallbackNotice.replace(/(?:·\s*)?Singlish:\s*.+$/i, "").trim() || null;
    }
  }

  let primaryText = rawEnglish;
  let primaryKind: "english" | "approx" | "singlish" = "english";

  if (mainLines.length > 0) {
    primaryText = mainLines.join("\n");
    primaryKind = "english";
  } else if (closestPhrase) {
    primaryText = closestPhrase;
    primaryKind = "approx";
  } else if (singlish) {
    primaryText = singlish;
    primaryKind = "singlish";
  }

  const showSinglishInDetails = Boolean(singlish && primaryKind !== "singlish");
  const hasDetails = Boolean(showSinglishInDetails || keywords.length > 0 || fallbackNotice);

  const summaryParts: string[] = [];
  if (showSinglishInDetails) summaryParts.push("Singlish");
  if (keywords.length > 0) {
    summaryParts.push(`${keywords.length} ${keywords.length === 1 ? "keyword" : "keywords"}`);
  }
  if (fallbackNotice) {
    summaryParts.push(
      turn.translationEngine === "offline-rules" ? "Offline fallback" : "Note"
    );
  }

  return {
    primaryText,
    primaryKind,
    singlish: showSinglishInDetails ? singlish : null,
    keywords,
    fallbackNotice,
    hasDetails,
    detailSummary: summaryParts.join(" · ")
  };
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
  onChangeVadSensitivity,
  onChangeLiveScenario,
  onCatchLast15s,
  onExportFineTunePack
}: ConversationScreenProps) {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [showTypeBox, setShowTypeBox] = useState(false);
  const [showLiveOptions, setShowLiveOptions] = useState(false);
  const [typedSinhala, setTypedSinhala] = useState("");
  const [micError, setMicError] = useState<string | null>(null);
  const [expandedDetails, setExpandedDetails] = useState<Record<string, boolean>>({});
  const [showJumpToBottom, setShowJumpToBottom] = useState(false);
  const [unseenCount, setUnseenCount] = useState(0);

  const recordingRef = useRef<ActiveRecording | null>(null);
  const startingRecordingRef = useRef(false);
  const mountedRef = useRef(true);
  const finishHoldRef = useRef<(e?: React.PointerEvent<HTMLButtonElement>) => Promise<void>>(
    async () => {}
  );
  const pointerHeldRef = useRef(false);
  const activePointerIdRef = useRef<number | null>(null);
  const feedRef = useRef<HTMLElement | null>(null);
  const feedContentRef = useRef<HTMLDivElement | null>(null);
  const isAtBottomRef = useRef(true);
  const prevTurnCountRef = useRef(conversation.turns.length);
  const rafScrollRef = useRef<number | null>(null);

  const hasStarted =
    liveState.active ||
    isRecording ||
    conversation.turns.length > 0 ||
    Boolean(busyLabel);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = "auto") => {
    const el = feedRef.current;
    if (!el) return;
    isAtBottomRef.current = true;
    setShowJumpToBottom(false);
    setUnseenCount(0);
    if (behavior === "smooth") {
      el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    } else {
      el.scrollTop = el.scrollHeight;
    }
  }, []);

  const handleFeedScroll = useCallback(() => {
    const el = feedRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = distanceFromBottom <= 48;
    isAtBottomRef.current = atBottom;
    if (atBottom) {
      setShowJumpToBottom(false);
      setUnseenCount(0);
    } else if (distanceFromBottom > 120) {
      setShowJumpToBottom(true);
    }
  }, []);

  // Reset scroll state when switching conversations
  useEffect(() => {
    isAtBottomRef.current = true;
    prevTurnCountRef.current = conversation.turns.length;
    setShowJumpToBottom(false);
    setUnseenCount(0);
    const frame = window.requestAnimationFrame(() => {
      if (feedRef.current) {
        feedRef.current.scrollTop = feedRef.current.scrollHeight;
      }
    });
    return () => window.cancelAnimationFrame(frame);
  }, [conversation.id]);

  // Track unseen entries arriving while user is scrolled up
  useEffect(() => {
    const prevCount = prevTurnCountRef.current;
    const nextCount = conversation.turns.length;
    prevTurnCountRef.current = nextCount;
    if (nextCount > prevCount && !isAtBottomRef.current) {
      setUnseenCount((c) => c + (nextCount - prevCount));
      setShowJumpToBottom(true);
    }
  }, [conversation.turns.length]);

  // Auto-pin to bottom when queued entries append or expand in-place
  useEffect(() => {
    const contentEl = feedContentRef.current;
    if (!contentEl || typeof ResizeObserver === "undefined") {
      if (isAtBottomRef.current && feedRef.current) {
        feedRef.current.scrollTop = feedRef.current.scrollHeight;
      }
      return;
    }

    const observer = new ResizeObserver(() => {
      if (!isAtBottomRef.current) return;
      if (rafScrollRef.current !== null) {
        window.cancelAnimationFrame(rafScrollRef.current);
      }
      rafScrollRef.current = window.requestAnimationFrame(() => {
        rafScrollRef.current = null;
        if (feedRef.current && isAtBottomRef.current) {
          feedRef.current.scrollTop = feedRef.current.scrollHeight;
        }
      });
    });

    observer.observe(contentEl);
    return () => {
      observer.disconnect();
      if (rafScrollRef.current !== null) {
        window.cancelAnimationFrame(rafScrollRef.current);
        rafScrollRef.current = null;
      }
    };
  }, [conversation.id]);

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

  const toggleDetails = (turnId: string) => {
    setExpandedDetails((prev) => ({ ...prev, [turnId]: !prev[turnId] }));
  };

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
        void finishHoldRef.current();
      });
      if (!mountedRef.current) {
        rec.cancel();
        return;
      }
      if (!pointerHeldRef.current) {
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
    scrollToBottom("auto");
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
    <div
      className={`flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--bg)] text-[var(--text)] text-scale-${settings.textSize}`}
    >
      {/* Google Translate-style Language Pair Strip */}
      <div className="flex shrink-0 items-center justify-center gap-3 border-b border-[var(--border)] bg-[var(--bg-elev)]/60 px-3 py-1.5 text-xs font-semibold">
        <span className="text-[var(--text)]">Sinhala</span>
        <ArrowLeftRight className="h-3.5 w-3.5 text-[var(--accent-primary)]" aria-hidden="true" />
        <span className="text-[var(--text)]">English</span>
      </div>

      {/* Open Google Translate-style Live Translation Canvas */}
      <div className="relative flex min-h-0 flex-1 flex-col">
        <main
          ref={feedRef}
          onScroll={handleFeedScroll}
          className="feed-scroll min-h-0 flex-1"
        >
          <div ref={feedContentRef} className="mx-auto flex min-h-full w-full max-w-2xl flex-col">
            {(effectiveRoute === "offline" || !isOnline) && (
              <div className="mx-3 mt-2.5 flex items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card)] px-3 py-1.5 text-[11px] text-[var(--accent-score)]">
                <WifiOff className="h-3.5 w-3.5 shrink-0 text-[var(--accent-score)]" />
                <p className="min-w-0 flex-1 leading-snug text-[var(--text-sec)]">
                  <span className="font-semibold text-[var(--accent-score)]">
                    {settings.connectivityMode === "offline" ? "Offline mode · " : "Offline · "}
                  </span>
                  {offlineSttAvailable
                    ? "On-device Whisper & offline translation active."
                    : "Singlish, phrasebook & typed Sinhala work offline."}
                </p>
              </div>
            )}

            {!consentDismissed && !hasStarted && (
              <div className="mx-3 mt-2.5 rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card)] px-3 py-2 text-xs text-[var(--text)]">
                <div className="flex items-start gap-2">
                  <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent-primary)]" />
                  <p className="flex-1 text-[11px] leading-snug text-[var(--text-sec)]">
                    Audio is recorded only while speaking or listening live and discarded after transcription.
                  </p>
                  <button
                    type="button"
                    onClick={onDismissConsent}
                    aria-label="Dismiss reminder"
                    className="rounded-[var(--radius-xs)] p-0.5 text-[var(--text-sec)] hover:bg-[var(--bg-card-2)]"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            )}

            {/* Open Empty Canvas (no chat-thread card) */}
            {conversation.turns.length === 0 && !busyLabel && (
              <div className="flex flex-1 flex-col items-center justify-center px-6 py-8 text-center">
                <p
                  className="font-medium text-[var(--text-sec)]"
                  style={{ fontSize: "var(--en-base)" }}
                >
                  {liveState.active
                    ? liveState.isSpeaking
                      ? "Listening to Sinhala..."
                      : "Speak Sinhala to translate"
                    : "Tap Live Listen or hold the mic to translate"}
                </p>
                <p className="mt-1.5 text-xs text-[var(--text-muted)]">
                  Live English translation appears here automatically
                </p>

                {!liveState.active && (
                  <div className="mt-5 flex max-w-sm flex-wrap justify-center gap-1.5">
                    {CONVERSATION_PRESETS.map((preset) => {
                      const selected = conversation.presetId === preset.id;
                      return (
                        <button
                          key={preset.id}
                          type="button"
                          onClick={() => onApplyPreset(preset.id)}
                          className={`h-7 rounded-[var(--radius-pill)] border px-2.5 text-[11px] font-medium transition ${
                            selected
                              ? "border-[var(--cta-bg)] bg-[var(--cta-bg)] text-[var(--cta-text)]"
                              : "border-[var(--border)] bg-[var(--bg-card)] text-[var(--text-sec)] hover:bg-[var(--bg-card-2)]"
                          }`}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* Full-Width Google Translate Transcript Entries (no chat bubbles) */}
            {conversation.turns.length > 0 && (
              <div className="divide-y divide-[var(--border)]">
                {conversation.turns.map((turn) => {
                  const isThem = turn.speaker === "them";
                  const isTranscribing = turn.status === "transcribing";
                  const isTranslating = turn.status === "translating";
                  const isError = turn.status === "error";

                  if (isThem && isTranscribing) {
                    return (
                      <div
                        key={turn.id}
                        className="px-4 py-3"
                        role="status"
                        aria-live="polite"
                      >
                        <div className="flex items-center gap-2 text-xs text-[var(--accent-primary)]">
                          <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent-primary)]" />
                          <span className="font-medium">Listening & transcribing...</span>
                        </div>
                        <div className="mt-2 h-3.5 w-44 animate-pulse rounded-[var(--radius-xs)] bg-[var(--bg-card-2)]" />
                      </div>
                    );
                  }

                  if (isThem && isError && !turn.sinhalaText) {
                    return (
                      <div
                        key={turn.id}
                        className="flex items-start gap-2 px-4 py-3 text-xs text-[var(--accent-alert)]"
                      >
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <div className="flex-1">
                          <p className="font-medium">Could not transcribe clip</p>
                          {turn.errorMessage && (
                            <p className="mt-0.5 text-[11px] text-[var(--text-sec)]">
                              {turn.errorMessage}
                            </p>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => onDismissTurn(turn.id)}
                          aria-label="Dismiss failed clip"
                          className="rounded-[var(--radius-xs)] p-0.5 hover:bg-[var(--bg-card-2)]"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    );
                  }

                  const parsed = isThem ? parseTurnDisplay(turn) : null;
                  const isDetailsOpen = Boolean(expandedDetails[turn.id]);

                  return (
                    <div
                      key={turn.id}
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
                      className={`px-4 py-3 text-left transition ${
                        isTranslating ? "cursor-default" : "cursor-pointer active:bg-[var(--bg-card)]"
                      } ${
                        isThem
                          ? "bg-transparent"
                          : "border-l-2 border-[var(--accent-primary)] bg-[var(--bg-card)]/60"
                      }`}
                    >
                      {isThem && parsed ? (
                        <>
                          {/* Primary Focal Point: English Translation */}
                          {isTranslating ? (
                            <div className="flex items-center gap-2 text-xs font-medium text-[var(--accent-primary)]">
                              <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent-primary)]" />
                              <span>Translating...</span>
                            </div>
                          ) : isError ? (
                            <div className="flex items-center justify-between gap-2 text-xs text-[var(--accent-alert)]">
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
                                  className="inline-flex shrink-0 items-center gap-1 rounded-[var(--radius-xs)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2 py-1 text-xs font-semibold text-[var(--accent-alert)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                                >
                                  <RotateCcw className="h-3 w-3" />
                                  <span>Retry</span>
                                </button>
                              )}
                            </div>
                          ) : (
                            <div className="flex items-start justify-between gap-2">
                              <div className="min-w-0 flex-1">
                                {parsed.primaryKind !== "english" && (
                                  <span className="mb-0.5 inline-block text-[10px] font-semibold uppercase tracking-wide text-[var(--accent-score)]">
                                    {parsed.primaryKind === "singlish" ? "Singlish" : "Closest match"}
                                  </span>
                                )}
                                <p
                                  className="whitespace-pre-line font-semibold leading-snug text-[var(--text)]"
                                  style={{ fontSize: "var(--en-base)" }}
                                >
                                  {parsed.primaryText}
                                </p>
                              </div>
                              {(turn.translationEngine === "offline-rules" ||
                                turn.translationEngine === "offline-model" ||
                                turn.isUncertain) && (
                                <span
                                  className={`mt-0.5 shrink-0 rounded-full px-1.5 py-0.5 text-[10px] font-medium ${
                                    turn.isUncertain || turn.translationEngine === "offline-rules"
                                      ? "bg-[var(--bg-card-2)] text-[var(--accent-score)]"
                                      : "bg-[var(--bg-card-2)] text-[var(--green)]"
                                  }`}
                                >
                                  {turn.isUncertain
                                    ? "Check"
                                    : turn.translationEngine === "offline-rules"
                                      ? "Offline"
                                      : "On-device"}
                                </span>
                              )}
                            </div>
                          )}

                          {/* Secondary: Sinhala Source Text */}
                          {turn.sinhalaText && (
                            <p
                              className="font-sinhala mt-1 whitespace-pre-line leading-relaxed text-[var(--text-sec)]"
                              style={{ fontSize: "var(--si-base)" }}
                            >
                              {turn.sinhalaText}
                            </p>
                          )}

                          {/* Compact Collapsible Details (Singlish / Keywords / Offline Notice) */}
                          {!isTranslating && !isError && (
                            parsed.hasDetails ? (
                              <div className="mt-1.5">
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    toggleDetails(turn.id);
                                  }}
                                  aria-expanded={isDetailsOpen}
                                  className={`inline-flex items-center gap-1 rounded-[var(--radius-xs)] py-0.5 text-[11px] font-medium transition hover:text-[var(--text)] ${
                                    turn.isUncertain
                                      ? "text-[var(--accent-score)]"
                                      : "text-[var(--text-muted)]"
                                  }`}
                                >
                                  {isDetailsOpen ? (
                                    <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                                  ) : (
                                    <ChevronRight className="h-3.5 w-3.5 shrink-0" />
                                  )}
                                  <span>{parsed.detailSummary}</span>
                                </button>

                                {isDetailsOpen && (
                                  <div
                                    className="mt-1.5 space-y-1.5 rounded-[var(--radius-xs)] bg-[var(--bg-card-2)]/70 p-2 text-xs"
                                    onClick={(e) => e.stopPropagation()}
                                  >
                                    {parsed.singlish && (
                                      <p className="text-[11px] text-[var(--text-sec)]">
                                        <span className="font-semibold text-[var(--text-muted)]">
                                          Singlish:{" "}
                                        </span>
                                        <span className="italic">{parsed.singlish}</span>
                                      </p>
                                    )}
                                    {parsed.keywords.length > 0 && (
                                      <div className="flex flex-wrap gap-1">
                                        {parsed.keywords.map((kw, idx) => (
                                          <span
                                            key={`${kw}-${idx}`}
                                            className="rounded-full border border-[var(--border)] bg-[var(--bg-card)] px-2 py-0.5 text-[10px] text-[var(--text-sec)]"
                                          >
                                            {kw}
                                          </span>
                                        ))}
                                      </div>
                                    )}
                                    {parsed.fallbackNotice && (
                                      <p className="text-[11px] leading-snug text-[var(--accent-score)]">
                                        {parsed.fallbackNotice}
                                      </p>
                                    )}
                                  </div>
                                )}
                              </div>
                            ) : null
                          )}
                        </>
                      ) : (
                        <>
                          <div className="mb-0.5 text-[10px] font-semibold uppercase tracking-wide text-[var(--accent-primary)]">
                            You · {turn.register ?? "polite"}
                          </div>
                          <p
                            className="font-semibold leading-snug text-[var(--text)]"
                            style={{ fontSize: "var(--en-base)" }}
                          >
                            {turn.englishText}
                          </p>
                          <p
                            className="font-sinhala mt-1 leading-relaxed text-[var(--accent-primary)]"
                            style={{ fontSize: "var(--si-base)" }}
                          >
                            {turn.sinhalaText}
                          </p>
                          {settings.showSinglish && turn.singlishText && (
                            <p className="mt-0.5 text-[11px] italic text-[var(--text-sec)]">
                              {turn.singlishText}
                            </p>
                          )}
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            )}

            {busyLabel && (
              <div
                className="flex items-center gap-2 border-t border-[var(--border)] px-4 py-2.5 text-xs font-medium text-[var(--accent-primary)]"
                role="status"
                aria-live="polite"
              >
                <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--accent-primary)]" />
                <span>{busyLabel}</span>
              </div>
            )}
          </div>
        </main>

        {/* Floating Jump-to-Latest Pill when user scrolled up */}
        {showJumpToBottom && (
          <button
            type="button"
            onClick={() => scrollToBottom("smooth")}
            className="absolute bottom-2.5 left-1/2 z-10 inline-flex -translate-x-1/2 items-center gap-1.5 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-elev)]/95 px-3 py-1.5 text-xs font-semibold text-[var(--text)] shadow-md backdrop-blur transition hover:bg-[var(--nav-active-bg)] active:scale-95"
          >
            <ArrowDown className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
            <span>
              {unseenCount > 0
                ? `${unseenCount} new`
                : "Latest"}
            </span>
          </button>
        )}
      </div>

      {/* Adaptive Google Translate-style Bottom Dock (shrinks after starting) */}
      <footer
        className={`shrink-0 border-t border-[var(--border)] bg-[var(--bg-elev)] px-3 ${
          hasStarted ? "space-y-1.5 py-1.5" : "space-y-2 py-2.5"
        }`}
      >
        {activeErrorMessage && (
          <div
            role="alert"
            className="flex items-start justify-between gap-2 rounded-[var(--radius-sm)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] px-2.5 py-1.5 text-xs text-[var(--accent-alert)]"
          >
            <div className="flex-1 space-y-0.5">
              <p className="leading-snug">{activeErrorMessage}</p>
              {showAuthShortcut && (
                <button
                  type="button"
                  onClick={onOpenSettings}
                  className="font-semibold text-[var(--text)] underline"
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
              className="shrink-0 rounded-[var(--radius-xs)] p-0.5 hover:bg-[var(--bg-card-2)]"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {rerecordTurnId && (
          <div className="flex items-center justify-between rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card)] px-2.5 py-1 text-xs text-[var(--accent-score)]">
            <span>Re-recording — hold mic below</span>
            <button
              type="button"
              onClick={onCancelRerecord}
              className="font-semibold underline"
            >
              Cancel
            </button>
          </div>
        )}

        {/* Collapsible Live Listen Options Drawer (only when toggled) */}
        {inputMode === "live" && showLiveOptions && !rerecordTurnId && (
          <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto pb-0.5">
            <div
              className="inline-flex shrink-0 items-center gap-0.5 rounded-[var(--radius-pill)] border border-[var(--border)] bg-[var(--bg-card-2)] p-0.5"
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
                    className={`h-6 rounded-[var(--radius-pill)] px-2 text-[10px] font-medium transition ${
                      active
                        ? "bg-[var(--cta-bg)] text-[var(--cta-text)]"
                        : "text-[var(--text-sec)] hover:text-[var(--text)]"
                    }`}
                  >
                    {VAD_SENSITIVITY_PRESETS[sens].shortLabel}
                  </button>
                );
              })}
            </div>

            {onChangeLiveScenario && (
              <div
                className="inline-flex shrink-0 items-center gap-0.5 rounded-[var(--radius-pill)] border border-[var(--border)] bg-[var(--bg-card-2)] p-0.5"
                role="group"
                aria-label="Live listening scenario"
              >
                {LIVE_SCENARIO_PRESETS.map((preset) => {
                  const active = settings.liveScenario === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => onChangeLiveScenario(preset.id)}
                      className={`h-6 rounded-[var(--radius-pill)] px-2 text-[10px] font-medium transition ${
                        active
                          ? "bg-[var(--cta-bg)] text-[var(--cta-text)]"
                          : "text-[var(--text-sec)] hover:text-[var(--text)]"
                      }`}
                    >
                      {preset.shortLabel}
                    </button>
                  );
                })}
              </div>
            )}

            <span className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[var(--radius-pill)] border border-[var(--border)] bg-[var(--bg-card-2)] px-2 text-[10px] font-medium text-[var(--accent-focus)]">
              <Languages className="h-3 w-3" />
              <span>
                {effectiveRoute === "offline" ? "Whisper" : "Gemini EN+SI"}
                {liveState.active && liveState.vadBackend
                  ? ` · ${liveState.vadBackend === "silero" ? "Silero" : "Energy"}`
                  : ""}
              </span>
            </span>

            {liveState.active && onCatchLast15s && (
              <button
                type="button"
                onClick={() => void onCatchLast15s()}
                className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2 text-[10px] font-semibold text-[var(--accent-primary)] hover:bg-[var(--nav-active-bg)]"
              >
                <RotateCcw className="h-3 w-3" />
                <span>Catch 15s</span>
              </button>
            )}

            {onExportFineTunePack && (
              <button
                type="button"
                onClick={() => void onExportFineTunePack()}
                className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2 text-[10px] font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)]"
              >
                <Download className="h-3 w-3" />
                <span>Export Pack</span>
              </button>
            )}
          </div>
        )}

        {/* Quick Reply Chips + Compact Utility Pills */}
        {(suggestedReplies.length > 0 || !hasStarted || showTypeBox) && (
          <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto">
            {suggestedReplies.map((chip, idx) => (
              <button
                key={`${chip.english}-${idx}`}
                type="button"
                onClick={() => onSelectSuggestedReply(chip)}
                className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2.5 text-[11px] font-medium text-[var(--accent-soft-text)] hover:bg-[var(--nav-active-bg)]"
              >
                <Sparkles className="h-3 w-3 text-[var(--accent-primary)]" />
                <span>{chip.english}</span>
              </button>
            ))}
            <button
              type="button"
              onClick={onOpenCustomReply}
              className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card)] px-2.5 text-[11px] font-medium text-[var(--text)] hover:bg-[var(--bg-card-2)]"
            >
              <MessageSquarePlus className="h-3 w-3 text-[var(--text-sec)]" />
              <span>Reply</span>
            </button>
            <button
              type="button"
              onClick={onOpenPhrasebook}
              title="Browse offline Sinhala phrasebook"
              className="inline-flex h-7 shrink-0 items-center gap-1 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card)] px-2.5 text-[11px] font-medium text-[var(--text)] hover:bg-[var(--bg-card-2)]"
            >
              <BookOpen className="h-3 w-3 text-[var(--accent-primary)]" />
              <span>Phrasebook</span>
            </button>
            <button
              type="button"
              onClick={() => setShowTypeBox((prev) => !prev)}
              title="Type Sinhala text directly without mic"
              className={`inline-flex h-7 shrink-0 items-center gap-1 rounded-[var(--radius-pill)] border px-2.5 text-[11px] transition ${
                showTypeBox
                  ? "border-[var(--accent-primary)] bg-[var(--accent-soft-bg)] font-medium text-[var(--accent-soft-text)]"
                  : "border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:bg-[var(--nav-active-bg)]"
              }`}
            >
              <Keyboard className="h-3 w-3" />
              <span>Type</span>
            </button>
          </div>
        )}

        {showTypeBox && (
          <form onSubmit={handleTypedSubmit} className="flex gap-1.5">
            <input
              type="text"
              value={typedSinhala}
              onChange={(e) => setTypedSinhala(e.target.value)}
              placeholder="Paste or type Sinhala / Singlish..."
              className="font-sinhala h-9 flex-1 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card)] px-3.5 text-sm text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
            />
            <button
              type="submit"
              disabled={!typedSinhala.trim() || Boolean(busyLabel) || !canTranslateTyped}
              className="h-9 rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-4 text-xs font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)] disabled:opacity-50"
            >
              Go
            </button>
          </form>
        )}

        {/* Mode Switcher: Full segmented bar BEFORE starting; compact inline switch AFTER starting */}
        {!hasStarted && !rerecordTurnId && (
          <div
            role="tablist"
            aria-label="Recording mode"
            className="mx-auto grid max-w-xs grid-cols-2 gap-1 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] p-0.5"
          >
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "ptt"}
              disabled={isRecording}
              onClick={() => onChangeInputMode("ptt")}
              className={`flex h-8 items-center justify-center gap-1.5 rounded-[var(--radius-pill)] text-xs font-semibold transition ${
                inputMode === "ptt"
                  ? "bg-[var(--nav-active-bg)] text-[var(--text)] shadow-xs"
                  : "text-[var(--text-sec)] hover:text-[var(--text)]"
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
              className={`flex h-8 items-center justify-center gap-1.5 rounded-[var(--radius-pill)] text-xs font-semibold transition ${
                inputMode === "live"
                  ? "bg-[var(--nav-active-bg)] text-[var(--accent-primary)] shadow-xs"
                  : "text-[var(--text-sec)] hover:text-[var(--text)]"
              }`}
            >
              <AudioLines className="h-3.5 w-3.5" />
              <span>Live Listen</span>
            </button>
          </div>
        )}

        {/* Primary Capture Controls: Prominent before starting (52px), compact mini bar after starting (40px) */}
        {inputMode === "live" && !rerecordTurnId ? (
          !liveState.active ? (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={!canStartLive || liveState.starting || Boolean(busyLabel)}
                onClick={onStartLiveListen}
                className={`flex flex-1 items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-4 font-semibold text-[var(--cta-text)] shadow-sm transition hover:bg-[var(--cta-hover)] active:scale-[0.99] disabled:opacity-55 ${
                  hasStarted ? "h-10 text-xs" : "h-[52px] text-sm"
                }`}
              >
                <AudioLines className={hasStarted ? "h-4 w-4 shrink-0" : "h-5 w-5 shrink-0"} />
                <span className="truncate">
                  {effectiveRoute === "offline" && !offlineSttAvailable
                    ? "Offline — Load Whisper"
                    : effectiveRoute === "online" && !liveGeminiAvailable && !offlineSttAvailable
                      ? "Gemini Audio Not Configured"
                      : liveState.starting
                        ? "Starting..."
                        : "Start Live Listen"}
                </span>
              </button>

              {hasStarted && (
                <>
                  <button
                    type="button"
                    onClick={() => onChangeInputMode("ptt")}
                    title="Switch to Hold to Talk"
                    aria-label="Switch to Hold to Talk"
                    className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[var(--radius-pill)] border border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:text-[var(--text)]"
                  >
                    <Mic className="h-4 w-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => setShowTypeBox((prev) => !prev)}
                    title="Type Sinhala"
                    aria-label="Type Sinhala"
                    className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-[var(--radius-pill)] border transition ${
                      showTypeBox
                        ? "border-[var(--accent-primary)] bg-[var(--accent-soft-bg)] text-[var(--accent-soft-text)]"
                        : "border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:text-[var(--text)]"
                    }`}
                  >
                    <Keyboard className="h-4 w-4" />
                  </button>
                </>
              )}

              <button
                type="button"
                onClick={() => setShowLiveOptions((prev) => !prev)}
                title="Live listening options"
                aria-label="Live listening options"
                aria-expanded={showLiveOptions}
                className={`flex shrink-0 items-center justify-center rounded-[var(--radius-pill)] border transition ${
                  hasStarted ? "h-10 w-10" : "h-[52px] w-[52px]"
                } ${
                  showLiveOptions
                    ? "border-[var(--accent-primary)] bg-[var(--accent-soft-bg)] text-[var(--accent-soft-text)]"
                    : "border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:text-[var(--text)]"
                }`}
              >
                <SlidersHorizontal className="h-4 w-4" />
              </button>
            </div>
          ) : (
            /* Compact 40px Active Live Listen Mini Bar */
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onStopLiveListen}
                className={`relative flex h-10 flex-1 items-center justify-between gap-2 overflow-hidden rounded-[var(--radius-pill)] px-3.5 text-xs font-semibold shadow-sm transition active:scale-[0.99] ${
                  liveState.paused
                    ? "border border-[var(--border-strong)] bg-[var(--bg-card-2)] text-[var(--text)]"
                    : liveState.isSpeaking
                      ? "bg-[var(--accent-alert)] text-white"
                      : "bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)]"
                }`}
              >
                <div className="flex min-w-0 items-center gap-1.5">
                  <Square className="h-3 w-3 shrink-0 fill-current" />
                  <span className="truncate">
                    {liveState.paused
                      ? "Paused · Stop"
                      : liveState.mutedByTts
                        ? "Muted · Stop"
                        : liveState.isSpeaking
                          ? `Hearing (${Math.max(1, Math.round(liveState.activeSpeechMs / 1000))}s)`
                          : "Listening · Stop"}
                  </span>
                </div>

                {/* Inline Mini Level Meter + Queue Count */}
                <div className="flex shrink-0 items-center gap-1.5">
                  <div className="h-1 w-12 overflow-hidden rounded-full bg-current/25">
                    <div
                      className="h-full rounded-full bg-current transition-[width] duration-75"
                      style={{
                        width: `${Math.round(
                          Math.max(
                            liveState.paused || liveState.mutedByTts ? 0 : 8,
                            liveState.level * 100
                          )
                        )}%`
                      }}
                    />
                  </div>
                  {liveState.pendingCount > 0 && (
                    <span className="rounded-full bg-black/25 px-1.5 py-0.5 text-[10px] font-medium leading-none">
                      {liveState.pendingCount}
                    </span>
                  )}
                </div>
              </button>

              <button
                type="button"
                onClick={onToggleLivePause}
                aria-label={liveState.paused ? "Resume Live Listen" : "Pause Live Listen"}
                className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-[var(--radius-pill)] border transition active:scale-95 ${
                  liveState.paused
                    ? "border-[var(--accent-primary)] bg-[var(--accent-soft-bg)] text-[var(--accent-soft-text)]"
                    : "border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text)] hover:bg-[var(--nav-active-bg)]"
                }`}
              >
                {liveState.paused ? <Play className="h-4 w-4" /> : <Pause className="h-4 w-4" />}
              </button>

              <button
                type="button"
                onClick={() => setShowLiveOptions((prev) => !prev)}
                title="Live listening options"
                aria-label="Live listening options"
                aria-expanded={showLiveOptions}
                className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-[var(--radius-pill)] border transition ${
                  showLiveOptions
                    ? "border-[var(--accent-primary)] bg-[var(--accent-soft-bg)] text-[var(--accent-soft-text)]"
                    : "border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:text-[var(--text)]"
                }`}
              >
                <SlidersHorizontal className="h-4 w-4" />
              </button>
            </div>
          )
        ) : (
          /* Hold to Talk: 52px before starting, shrinks to 40px single-row mini bar after starting */
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={Boolean(busyLabel) || !canCaptureSpeech}
              onPointerDown={beginHold}
              onPointerUp={finishHold}
              onPointerCancel={finishHold}
              onContextMenu={(e) => e.preventDefault()}
              className={`no-touch-callout flex flex-1 items-center justify-center gap-2 rounded-[var(--radius-pill)] px-4 font-semibold shadow-sm transition ${
                hasStarted ? "h-10 text-xs" : "h-[52px] text-sm"
              } ${
                isRecording
                  ? "scale-[0.99] bg-[var(--accent-alert)] text-white ring-2 ring-[var(--accent-alert)]/40"
                  : "bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] active:scale-[0.99] disabled:opacity-55"
              }`}
            >
              <Mic
                className={`${hasStarted ? "h-4 w-4" : "h-5 w-5"} shrink-0 ${
                  isRecording ? "animate-pulse" : ""
                }`}
              />
              <span className="truncate">
                {isRecording
                  ? `Recording ${formatTimer(elapsedSec)} — Release`
                  : !canCaptureSpeech
                    ? "Offline — Load Whisper"
                    : busyLabel
                      ? busyLabel
                      : rerecordTurnId
                        ? "Hold to Re-record"
                        : hasStarted
                          ? "Hold to Speak"
                          : effectiveRoute === "offline"
                            ? "Hold to Record (On-Device)"
                            : "Hold to Record Sinhala"}
              </span>
            </button>

            {hasStarted && !rerecordTurnId && (
              <>
                <button
                  type="button"
                  disabled={isRecording}
                  onClick={() => onChangeInputMode("live")}
                  title="Switch to Live Listen"
                  aria-label="Switch to Live Listen"
                  className="flex h-10 w-10 shrink-0 items-center justify-center rounded-[var(--radius-pill)] border border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--accent-primary)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                >
                  <AudioLines className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setShowTypeBox((prev) => !prev)}
                  title="Type Sinhala"
                  aria-label="Type Sinhala"
                  className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-[var(--radius-pill)] border transition ${
                    showTypeBox
                      ? "border-[var(--accent-primary)] bg-[var(--accent-soft-bg)] text-[var(--accent-soft-text)]"
                      : "border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:text-[var(--text)]"
                  }`}
                >
                  <Keyboard className="h-4 w-4" />
                </button>
              </>
            )}
          </div>
        )}

        {!hasStarted && (
          <p className="truncate text-center text-[10px] leading-tight text-[var(--text-muted)]">
            AI translations may contain errors — verify prices, times & key details.
          </p>
        )}
      </footer>
    </div>
  );
}
