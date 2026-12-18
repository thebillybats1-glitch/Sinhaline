import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowDown,
  BookOpen,
  Download,
  Keyboard,
  Languages,
  MessageSquarePlus,
  Mic,
  RotateCcw,
  ShieldCheck,
  Sparkles,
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
import { ChatBubble } from "./ChatBubble";
import { MicButton } from "./MicButton";
import { ScenarioCard } from "./ScenarioCard";
import { SegmentedToggle } from "./SegmentedToggle";
import { ShowToOtherPerson } from "./ShowToOtherPerson";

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
  onOpenScenarioPhrasebook: (presetId: PresetId) => void;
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
  onOpenScenarioPhrasebook,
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
  const [fullScreenTurn, setFullScreenTurn] = useState<Turn | null>(null);

  const recordingRef = useRef<ActiveRecording | null>(null);
  const startingRecordingRef = useRef(false);
  const mountedRef = useRef(true);
  const pointerHeldRef = useRef(false);
  const cancelledWhileStartingRef = useRef(false);
  const finishHoldRef = useRef<() => Promise<void>>(async () => {});
  const feedRef = useRef<HTMLElement | null>(null);
  const feedContentRef = useRef<HTMLDivElement | null>(null);
  const isAtBottomRef = useRef(true);
  const prevTurnCountRef = useRef(conversation.turns.length);
  const rafScrollRef = useRef<number | null>(null);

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
        feedRef.current.scrollTop =
          conversation.turns.length > 0 ? feedRef.current.scrollHeight : 0;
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
    if (conversation.turns.length === 0 && !busyLabel) {
      if (feedRef.current) {
        feedRef.current.scrollTop = 0;
      }
      return;
    }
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
  }, [conversation.id, conversation.turns.length, busyLabel]);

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

  const beginHold = async () => {
    if (busyLabel || isRecording || startingRecordingRef.current || !canCaptureSpeech) {
      return;
    }
    startingRecordingRef.current = true;
    cancelledWhileStartingRef.current = false;
    onRecordStart?.();
    setMicError(null);
    onClearError();
    pointerHeldRef.current = true;
    triggerHaptic("start");

    try {
      const rec = await startAudioRecording(() => {
        void finishHoldRef.current();
      });
      if (!mountedRef.current || cancelledWhileStartingRef.current) {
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
    } catch (err) {
      pointerHeldRef.current = false;
      if (!mountedRef.current) return;
      triggerHaptic("error");
      setMicError(err instanceof Error ? err.message : "Could not start recording.");
    } finally {
      startingRecordingRef.current = false;
    }
  };

  const cancelHold = () => {
    pointerHeldRef.current = false;
    cancelledWhileStartingRef.current = true;
    const rec = recordingRef.current;
    recordingRef.current = null;
    if (rec) {
      rec.cancel();
    }
    if (mountedRef.current) {
      setIsRecording(false);
    }
    triggerHaptic("cancel");
  };

  const finishHold = async () => {
    pointerHeldRef.current = false;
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
        setMicError("Recording was too short. Hold the mic while speaking.");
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
  const isOffline = effectiveRoute === "offline" || !isOnline;

  const micDisabledHint =
    !canCaptureSpeech && inputMode === "ptt"
      ? "Offline — load Whisper in Settings"
      : !canStartLive && inputMode === "live"
        ? effectiveRoute === "offline"
          ? "Offline — load Whisper in Settings"
          : "Live audio engine unavailable"
        : undefined;

  return (
    <div
      className={`flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--bg)] text-[var(--text)] text-scale-${settings.textSize}`}
    >
      {/* Scrollable Chat & Empty State Area */}
      <div className="relative flex min-h-0 flex-1 flex-col">
        <main
          ref={feedRef}
          onScroll={handleFeedScroll}
          className="feed-scroll min-h-0 flex-1"
        >
          <div
            ref={feedContentRef}
            className="mx-auto flex min-h-full w-full max-w-2xl flex-col px-4 py-3"
          >
            {/* Offline-only status banner */}
            {isOffline && (
              <div
                role="status"
                className="mb-3 flex items-center gap-2.5 rounded-[var(--radius-md)] bg-[var(--bg-card)] px-4 py-2.5 text-sm text-[var(--text-sec)]"
              >
                <WifiOff className="h-4 w-4 shrink-0 text-[var(--accent-score)]" aria-hidden="true" />
                <p className="min-w-0 flex-1 leading-snug">
                  <span className="font-semibold text-[var(--text)]">Offline · </span>
                  {offlineSttAvailable
                    ? "On-device Whisper & offline translation active."
                    : "Phrasebook & typed Sinhala available offline."}
                </p>
              </div>
            )}

            {/* First-run dismissible privacy & AI notice (never shown again once dismissed) */}
            {!consentDismissed && (
              <div className="mb-4 rounded-[var(--radius-md)] bg-[var(--bg-card)] px-4 py-3 text-sm text-[var(--text-sec)]">
                <div className="flex items-start gap-3">
                  <ShieldCheck
                    className="mt-0.5 h-5 w-5 shrink-0 text-[var(--accent-primary)]"
                    aria-hidden="true"
                  />
                  <div className="min-w-0 flex-1 space-y-1">
                    <p className="leading-snug text-[var(--text)]">
                      Audio is recorded only while speaking and discarded after transcription.
                    </p>
                    <p className="text-xs leading-snug text-[var(--text-muted)]">
                      AI translations may contain errors — verify prices, times &amp; key details.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={onDismissConsent}
                    aria-label="Dismiss privacy notice"
                    className="-mr-2 -mt-1 flex h-12 w-12 shrink-0 items-center justify-center rounded-full text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-card-2)] hover:text-[var(--text)]"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
              </div>
            )}

            {/* Empty State: Centered Mic Illustration + 1-Line Instruction + 2-Col Scenario Cards */}
            {conversation.turns.length === 0 && !busyLabel ? (
              <div className="flex flex-1 flex-col items-center justify-center py-6">
                <div className="flex h-16 w-16 items-center justify-center rounded-full bg-[var(--bg-card)]">
                  <Mic
                    className="h-7 w-7 text-[var(--accent-primary)]"
                    aria-hidden="true"
                  />
                </div>

                <p className="mt-4 text-center text-base font-medium text-[var(--text)]">
                  {inputMode === "live"
                    ? liveState.active
                      ? "Listening for Sinhala..."
                      : "Tap the mic below to listen live"
                    : "Hold the mic below to translate Sinhala"}
                </p>

                <div className="mt-6 w-full max-w-md">
                  <p className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    Common phrases
                  </p>
                  <div className="grid grid-cols-2 gap-2.5">
                    {CONVERSATION_PRESETS.map((preset) => (
                      <ScenarioCard
                        key={preset.id}
                        id={preset.id}
                        label={preset.label}
                        onSelect={onOpenScenarioPhrasebook}
                      />
                    ))}
                  </div>
                </div>
              </div>
            ) : (
              /* Chat Bubbles Feed */
              <div className="flex flex-1 flex-col gap-3 pb-2">
                {conversation.turns.map((turn) => (
                  <ChatBubble
                    key={turn.id}
                    turn={turn}
                    showSinglish={settings.showSinglish}
                    busy={Boolean(busyLabel)}
                    detailsExpanded={Boolean(expandedDetails[turn.id])}
                    onToggleDetails={toggleDetails}
                    onSelectTurn={onSelectTurn}
                    onRetryTurn={onRetryTurn}
                    onDismissTurn={onDismissTurn}
                    onShowToOtherPerson={setFullScreenTurn}
                  />
                ))}

                {busyLabel && (
                  <div className="flex justify-start" role="status" aria-live="polite">
                    <div className="w-[78%] max-w-md rounded-[20px] rounded-tl-[6px] bg-[var(--bg-card)] px-4 py-3.5">
                      <div className="flex items-center gap-2 text-xs font-medium text-[var(--accent-primary)]">
                        <span className="h-2 w-2 rounded-full bg-[var(--accent-primary)]" />
                        <span>{busyLabel}</span>
                      </div>
                      <div className="shimmer-bar mt-2.5 h-4 w-4/5 rounded-full" />
                      <div className="shimmer-bar mt-2 h-3.5 w-3/5 rounded-full" />
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        </main>

        {/* Floating Jump-to-Latest Pill */}
        {showJumpToBottom && (
          <button
            type="button"
            onClick={() => scrollToBottom("smooth")}
            className="absolute bottom-3 left-1/2 z-10 inline-flex min-h-10 -translate-x-1/2 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-4 text-xs font-semibold text-[var(--text)] shadow-md transition-transform duration-150 active:scale-95"
          >
            <ArrowDown className="h-4 w-4 text-[var(--accent-primary)]" />
            <span>{unseenCount > 0 ? `${unseenCount} new` : "Latest"}</span>
          </button>
        )}
      </div>

      {/* Bottom Interaction Dock */}
      <footer className="shrink-0 bg-[var(--bg-elev)] px-4 pt-3 pb-3">
        <div className="mx-auto flex w-full max-w-2xl flex-col gap-2.5">
          {/* Error Banner */}
          {activeErrorMessage && (
            <div
              role="alert"
              className="flex items-start justify-between gap-2 rounded-[var(--radius-md)] bg-[var(--bg-card)] px-3.5 py-2.5 text-sm text-[var(--accent-alert)]"
            >
              <div className="flex-1 space-y-1">
                <p className="leading-snug">{activeErrorMessage}</p>
                {showAuthShortcut && (
                  <button
                    type="button"
                    onClick={onOpenSettings}
                    className="text-xs font-semibold text-[var(--text)] underline"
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
                className="-mr-1 -mt-1 flex h-10 w-10 shrink-0 items-center justify-center rounded-full hover:bg-[var(--bg-card-2)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          )}

          {/* Re-record Banner */}
          {rerecordTurnId && (
            <div className="flex items-center justify-between rounded-[var(--radius-md)] bg-[var(--bg-card)] px-3.5 py-2 text-sm text-[var(--accent-score)]">
              <span>Re-recording turn — hold mic below</span>
              <button
                type="button"
                onClick={onCancelRerecord}
                className="min-h-10 px-2 font-semibold text-[var(--text)] underline"
              >
                Cancel
              </button>
            </div>
          )}

          {/* Collapsible Live Listen Options Drawer */}
          {inputMode === "live" && showLiveOptions && !rerecordTurnId && (
            <div className="no-scrollbar flex items-center gap-2 overflow-x-auto pb-0.5">
              <div
                className="inline-flex shrink-0 items-center gap-0.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] p-1"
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
                      className={`h-8 rounded-[var(--radius-pill)] px-3 text-xs font-semibold transition-colors ${
                        active
                          ? "bg-[var(--bg-card-2)] text-[var(--text)]"
                          : "text-[var(--text-muted)] hover:text-[var(--text)]"
                      }`}
                    >
                      {VAD_SENSITIVITY_PRESETS[sens].shortLabel}
                    </button>
                  );
                })}
              </div>

              {onChangeLiveScenario && (
                <div
                  className="inline-flex shrink-0 items-center gap-0.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] p-1"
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
                        className={`h-8 rounded-[var(--radius-pill)] px-3 text-xs font-semibold transition-colors ${
                          active
                            ? "bg-[var(--bg-card-2)] text-[var(--text)]"
                            : "text-[var(--text-muted)] hover:text-[var(--text)]"
                        }`}
                      >
                        {preset.shortLabel}
                      </button>
                    );
                  })}
                </div>
              )}

              <span className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-3 text-xs font-medium text-[var(--text-sec)]">
                <Languages className="h-3.5 w-3.5" aria-hidden="true" />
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
                  className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-3 text-xs font-semibold text-[var(--text)] hover:bg-[var(--bg-card-2)]"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Catch 15s</span>
                </button>
              )}

              {onExportFineTunePack && (
                <button
                  type="button"
                  onClick={() => void onExportFineTunePack()}
                  className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-3 text-xs font-semibold text-[var(--text)] hover:bg-[var(--bg-card-2)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Export Pack</span>
                </button>
              )}
            </div>
          )}

          {/* Contextual Suggested Reply Chips (only when conversation has turns) */}
          {conversation.turns.length > 0 && suggestedReplies.length > 0 && (
            <div className="no-scrollbar flex items-center gap-2 overflow-x-auto">
              {suggestedReplies.map((chip, idx) => (
                <button
                  key={`${chip.english}-${idx}`}
                  type="button"
                  onClick={() => onSelectSuggestedReply(chip)}
                  className="inline-flex min-h-10 shrink-0 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-3.5 text-xs font-medium text-[var(--text)] transition-colors hover:bg-[var(--bg-card-2)]"
                >
                  <Sparkles className="h-3.5 w-3.5 text-[var(--text-sec)]" aria-hidden="true" />
                  <span>{chip.english}</span>
                </button>
              ))}
            </div>
          )}

          {/* Typed Sinhala Input Box (when toggled) */}
          {showTypeBox && (
            <form onSubmit={handleTypedSubmit} className="flex gap-2">
              <input
                type="text"
                value={typedSinhala}
                onChange={(e) => setTypedSinhala(e.target.value)}
                placeholder="Type Sinhala or Singlish..."
                aria-label="Type Sinhala or Singlish"
                className="font-sinhala min-h-12 flex-1 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-4 text-base text-[var(--text)] placeholder:text-[var(--text-muted)] focus:outline-2 focus:outline-[var(--accent-primary)]"
              />
              <button
                type="submit"
                disabled={!typedSinhala.trim() || Boolean(busyLabel) || !canTranslateTyped}
                className="min-h-12 rounded-[var(--radius-pill)] bg-[var(--accent-primary)] px-5 text-sm font-semibold text-[var(--accent-on-primary)] transition-colors hover:bg-[var(--accent-primary-hover)] disabled:opacity-45"
              >
                Send
              </button>
            </form>
          )}

          {/* Slim Row of Quick Actions: Reply, Phrasebook, Type */}
          <div className="flex items-center justify-center gap-2">
            <button
              type="button"
              onClick={onOpenCustomReply}
              aria-label="Compose a reply"
              className="inline-flex min-h-12 items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-4 text-sm font-medium text-[var(--text-sec)] transition-colors duration-150 hover:bg-[var(--bg-card-2)] hover:text-[var(--text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)]"
            >
              <MessageSquarePlus className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Reply</span>
            </button>
            <button
              type="button"
              onClick={onOpenPhrasebook}
              aria-label="Open phrasebook"
              className="inline-flex min-h-12 items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-4 text-sm font-medium text-[var(--text-sec)] transition-colors duration-150 hover:bg-[var(--bg-card-2)] hover:text-[var(--text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)]"
            >
              <BookOpen className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Phrasebook</span>
            </button>
            <button
              type="button"
              onClick={() => setShowTypeBox((prev) => !prev)}
              aria-label="Type Sinhala text"
              aria-pressed={showTypeBox}
              className={`inline-flex min-h-12 items-center justify-center gap-2 rounded-[var(--radius-pill)] px-4 text-sm font-medium transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)] ${
                showTypeBox
                  ? "bg-[var(--bg-card-2)] text-[var(--text)]"
                  : "bg-[var(--bg-card)] text-[var(--text-sec)] hover:bg-[var(--bg-card-2)] hover:text-[var(--text)]"
              }`}
            >
              <Keyboard className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>Type</span>
            </button>
          </div>

          {/* Compact Segmented Mode Toggle (Hold | Live) above the mic */}
          {!rerecordTurnId && (
            <div className="flex justify-center">
              <SegmentedToggle
                mode={inputMode}
                disabled={isRecording}
                onChange={onChangeInputMode}
              />
            </div>
          )}

          {/* Single Primary Circular Mic Button */}
          <MicButton
            mode={inputMode}
            isRecording={isRecording}
            elapsedSec={elapsedSec}
            disabled={Boolean(busyLabel) || !canCaptureSpeech}
            disabledHint={micDisabledHint}
            rerecordActive={Boolean(rerecordTurnId)}
            liveState={liveState}
            canStartLive={canStartLive}
            showLiveOptions={showLiveOptions}
            onBeginHold={beginHold}
            onFinishHold={finishHold}
            onCancelHold={cancelHold}
            onStartLive={onStartLiveListen}
            onStopLive={onStopLiveListen}
            onToggleLivePause={onToggleLivePause}
            onToggleLiveOptions={() => setShowLiveOptions((prev) => !prev)}
          />
        </div>
      </footer>

      {/* Full-Screen "Show to Other Person" Modal */}
      {fullScreenTurn && (
        <ShowToOtherPerson
          sinhalaText={fullScreenTurn.sinhalaText}
          englishText={fullScreenTurn.englishText}
          singlishText={fullScreenTurn.singlishText}
          onClose={() => setFullScreenTurn(null)}
        />
      )}
    </div>
  );
}
