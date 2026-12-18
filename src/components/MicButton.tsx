import React, { useRef, useState } from "react";
import {
  ChevronLeft,
  Mic,
  Pause,
  Play,
  SlidersHorizontal,
  Square,
  Trash2
} from "lucide-react";
import type { InputMode } from "../../shared/types";
import type { LiveListenState } from "../App";
import { triggerHaptic } from "../lib/haptics";
import { WaveformVisualizer } from "./WaveformVisualizer";

const CANCEL_DRAG_THRESHOLD_PX = 72;

interface MicButtonProps {
  mode: InputMode;
  isRecording: boolean;
  elapsedSec: number;
  disabled: boolean;
  disabledHint?: string;
  rerecordActive?: boolean;
  liveState: LiveListenState;
  canStartLive: boolean;
  showLiveOptions: boolean;
  onBeginHold: () => Promise<void> | void;
  onFinishHold: () => Promise<void> | void;
  onCancelHold: () => void;
  onStartLive: () => void;
  onStopLive: () => void;
  onToggleLivePause: () => void;
  onToggleLiveOptions: () => void;
}

function formatTimer(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function MicButton({
  mode,
  isRecording,
  elapsedSec,
  disabled,
  disabledHint,
  rerecordActive = false,
  liveState,
  canStartLive,
  showLiveOptions,
  onBeginHold,
  onFinishHold,
  onCancelHold,
  onStartLive,
  onStopLive,
  onToggleLivePause,
  onToggleLiveOptions
}: MicButtonProps) {
  const [dragOffsetX, setDragOffsetX] = useState(0);
  const [willCancel, setWillCancel] = useState(false);

  const activePointerIdRef = useRef<number | null>(null);
  const startXRef = useRef(0);
  const willCancelRef = useRef(false);

  const isHoldMode = mode === "ptt" || rerecordActive;

  const resetDrag = () => {
    activePointerIdRef.current = null;
    startXRef.current = 0;
    willCancelRef.current = false;
    setDragOffsetX(0);
    setWillCancel(false);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!isHoldMode || disabled) return;
    e.preventDefault();
    activePointerIdRef.current = e.pointerId;
    startXRef.current = e.clientX;
    willCancelRef.current = false;
    setDragOffsetX(0);
    setWillCancel(false);
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // ignore synthetic events
    }
    void onBeginHold();
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!isHoldMode) return;
    if (activePointerIdRef.current === null || e.pointerId !== activePointerIdRef.current) {
      return;
    }
    const deltaX = Math.min(0, e.clientX - startXRef.current);
    const clamped = Math.max(-110, deltaX);
    setDragOffsetX(clamped);

    const nextCancel = clamped <= -CANCEL_DRAG_THRESHOLD_PX;
    if (nextCancel !== willCancelRef.current) {
      willCancelRef.current = nextCancel;
      setWillCancel(nextCancel);
      if (nextCancel) {
        triggerHaptic("cancel");
      }
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!isHoldMode) return;
    if (activePointerIdRef.current !== null && e.pointerId !== activePointerIdRef.current) {
      return;
    }
    e.preventDefault();
    const shouldCancel = willCancelRef.current;
    resetDrag();
    if (shouldCancel) {
      onCancelHold();
    } else {
      void onFinishHold();
    }
  };

  const handlePointerCancel = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!isHoldMode) return;
    if (activePointerIdRef.current !== null && e.pointerId !== activePointerIdRef.current) {
      return;
    }
    resetDrag();
    onCancelHold();
  };

  const handleLiveToggle = () => {
    if (liveState.active) {
      triggerHaptic("stop");
      onStopLive();
    } else if (canStartLive && !liveState.starting && !disabled) {
      triggerHaptic("start");
      onStartLive();
    }
  };

  const isLiveActive = !isHoldMode && liveState.active;
  const isActivelyCapturing = isHoldMode ? isRecording : isLiveActive && !liveState.paused;

  const liveStatusText = liveState.paused
    ? "Paused"
    : liveState.mutedByTts
      ? "Muted during speech"
      : liveState.isSpeaking
        ? `Hearing Sinhala · ${Math.max(1, Math.round(liveState.activeSpeechMs / 1000))}s`
        : "Listening for Sinhala...";

  return (
    <div className="flex flex-col items-center gap-2">
      {/* Live waveform + timer bar while recording or listening live */}
      {(isRecording || isLiveActive) && (
        <div
          className="flex min-h-[32px] items-center justify-center gap-3 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-4 py-1"
          role="status"
          aria-live="polite"
        >
          <WaveformVisualizer
            active={isActivelyCapturing}
            level={isLiveActive ? liveState.level : undefined}
            paused={isLiveActive && (liveState.paused || liveState.mutedByTts)}
            cancelHighlight={willCancel}
          />
          <span
            className={`text-sm font-semibold tabular-nums ${
              willCancel
                ? "text-[var(--accent-alert)]"
                : "text-[var(--text)]"
            }`}
          >
            {isRecording
              ? willCancel
                ? "Release to cancel"
                : formatTimer(elapsedSec)
              : liveStatusText}
          </span>
          {isLiveActive && liveState.pendingCount > 0 && (
            <span className="rounded-[var(--radius-pill)] bg-[var(--accent-soft-bg)] px-2 py-0.5 text-xs font-semibold text-[var(--accent-soft-text)]">
              {liveState.pendingCount}
            </span>
          )}
        </div>
      )}

      {/* Primary Mic Row: left zone / centered 72px circular mic / right zone */}
      <div className="grid w-full max-w-sm grid-cols-[1fr_auto_1fr] items-center gap-3">
        {/* Left Zone: Slide-to-cancel target (when recording) OR Pause button (when Live active) */}
        <div className="flex items-center justify-end">
          {isRecording ? (
            <div
              className={`flex min-h-12 items-center gap-1.5 rounded-[var(--radius-pill)] px-3 py-2 text-xs font-semibold transition-all duration-150 ${
                willCancel
                  ? "scale-105 bg-[var(--accent-alert)]/18 text-[var(--accent-alert)]"
                  : "bg-[var(--bg-card)] text-[var(--text-sec)]"
              }`}
              aria-hidden="true"
            >
              {willCancel ? (
                <Trash2 className="h-4 w-4 shrink-0" />
              ) : (
                <ChevronLeft className="h-4 w-4 shrink-0" />
              )}
              <span className="whitespace-nowrap">
                {willCancel ? "Cancel" : "Slide left"}
              </span>
            </div>
          ) : !isHoldMode && liveState.active ? (
            <button
              type="button"
              onClick={onToggleLivePause}
              aria-label={liveState.paused ? "Resume live listening" : "Pause live listening"}
              className={`flex h-12 w-12 items-center justify-center rounded-full transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)] ${
                liveState.paused
                  ? "bg-[var(--accent-soft-bg)] text-[var(--accent-soft-text)]"
                  : "bg-[var(--bg-card)] text-[var(--text)] hover:bg-[var(--bg-card-2)]"
              }`}
            >
              {liveState.paused ? (
                <Play className="h-5 w-5" />
              ) : (
                <Pause className="h-5 w-5" />
              )}
            </button>
          ) : null}
        </div>

        {/* Center: Single Large Circular Primary Mic Button (72px) */}
        <div className="relative flex items-center justify-center">
          {isActivelyCapturing && !willCancel && (
            <span
              className="mic-pulse-ring pointer-events-none absolute inset-0 rounded-full bg-[var(--accent-primary)]"
              aria-hidden="true"
            />
          )}

          {isHoldMode ? (
            <button
              type="button"
              disabled={disabled}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerCancel}
              onContextMenu={(e) => e.preventDefault()}
              aria-label={
                isRecording
                  ? "Recording Sinhala. Release to translate, or slide left to cancel"
                  : rerecordActive
                    ? "Hold to re-record Sinhala"
                    : "Hold to record Sinhala"
              }
              style={
                isRecording && dragOffsetX < 0
                  ? { transform: `translateX(${Math.round(dragOffsetX * 0.35)}px) scale(1.04)` }
                  : undefined
              }
              className={`no-touch-callout relative z-10 flex h-[72px] w-[72px] items-center justify-center rounded-full shadow-lg transition-transform duration-150 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[var(--accent-primary)] disabled:opacity-45 ${
                willCancel
                  ? "bg-[var(--accent-alert)] text-white"
                  : isRecording
                    ? "scale-105 bg-[var(--accent-primary)] text-[var(--accent-on-primary)]"
                    : "bg-[var(--accent-primary)] text-[var(--accent-on-primary)] hover:bg-[var(--accent-primary-hover)] active:scale-95"
              }`}
            >
              {willCancel ? (
                <Trash2 className="h-7 w-7" />
              ) : (
                <Mic className="h-7 w-7" />
              )}
            </button>
          ) : (
            <button
              type="button"
              disabled={(!liveState.active && (!canStartLive || disabled)) || liveState.starting}
              onClick={handleLiveToggle}
              aria-label={
                liveState.active
                  ? "Stop live listening"
                  : liveState.starting
                    ? "Starting live listening"
                    : "Start live listening"
              }
              aria-pressed={liveState.active}
              className={`relative z-10 flex h-[72px] w-[72px] items-center justify-center rounded-full shadow-lg transition-all duration-200 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-[var(--accent-primary)] disabled:opacity-45 ${
                liveState.active
                  ? "bg-[var(--accent-primary)] text-[var(--accent-on-primary)] active:scale-95"
                  : "bg-[var(--accent-primary)] text-[var(--accent-on-primary)] hover:bg-[var(--accent-primary-hover)] active:scale-95"
              }`}
            >
              {liveState.active ? (
                <Square className="h-6 w-6 fill-current" />
              ) : (
                <Mic className="h-7 w-7" />
              )}
            </button>
          )}
        </div>

        {/* Right Zone: Live options trigger (in Live mode) */}
        <div className="flex items-center justify-start">
          {!isHoldMode && (
            <button
              type="button"
              onClick={onToggleLiveOptions}
              aria-label="Live listening options"
              aria-expanded={showLiveOptions}
              className={`flex h-12 w-12 items-center justify-center rounded-full transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)] ${
                showLiveOptions
                  ? "bg-[var(--accent-soft-bg)] text-[var(--accent-soft-text)]"
                  : "bg-[var(--bg-card)] text-[var(--text-sec)] hover:bg-[var(--bg-card-2)] hover:text-[var(--text)]"
              }`}
            >
              <SlidersHorizontal className="h-5 w-5" />
            </button>
          )}
        </div>
      </div>

      {/* Subtle status / hint caption below the mic */}
      <p className="min-h-[20px] text-center text-xs font-medium text-[var(--text-muted)]">
        {disabledHint
          ? disabledHint
          : isHoldMode
            ? isRecording
              ? "Release to translate"
              : rerecordActive
                ? "Hold to re-record"
                : "Hold to speak Sinhala"
            : liveState.starting
              ? "Starting live listening..."
              : liveState.active
                ? "Tap to stop"
                : "Tap to start live listening"}
      </p>
    </div>
  );
}
