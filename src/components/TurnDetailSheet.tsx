import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  BookmarkPlus,
  CheckCircle2,
  Mic,
  Play,
  RefreshCw,
  Volume2,
  VolumeX,
  X
} from "lucide-react";
import type { Turn } from "../../shared/types";
import {
  speakSinhala,
  stopSpeaking,
  subscribeVoicesChanged
} from "../lib/tts";

interface TurnDetailSheetProps {
  turn: Turn;
  busy: boolean;
  errorMessage?: string | null;
  onClose: () => void;
  onSaveAndRetranslate: (turnId: string, editedSinhala: string) => Promise<void>;
  onStartRerecord: (turnId: string) => void;
  onVerifyClip?: (turn: Turn) => Promise<void> | void;
  onPlayRawClip?: (clipId: string) => Promise<void> | void;
  onSaveAsUserSlang?: (entry: {
    sinhala: string;
    singlish: string;
    english: string;
  }) => Promise<void> | void;
}

export function TurnDetailSheet({
  turn,
  busy,
  errorMessage,
  onClose,
  onSaveAndRetranslate,
  onStartRerecord,
  onVerifyClip,
  onPlayRawClip,
  onSaveAsUserSlang
}: TurnDetailSheetProps) {
  const [editedSinhala, setEditedSinhala] = useState(turn.sinhalaText);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [ttsNotice, setTtsNotice] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);

  useEffect(() => {
    setEditedSinhala(turn.sinhalaText);
  }, [turn.id, turn.sinhalaText]);

  useEffect(() => {
    const unsub = subscribeVoicesChanged(() => setTtsNotice(null));
    return () => {
      unsub();
      stopSpeaking();
    };
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = editedSinhala.trim();
    if (!trimmed || busy) return;
    await onSaveAndRetranslate(turn.id, trimmed);
  };

  const handleToggleSpeak = () => {
    if (isSpeaking) {
      stopSpeaking();
      setIsSpeaking(false);
      return;
    }

    const res = speakSinhala(turn.sinhalaText, {
      onEnd: () => setIsSpeaking(false),
      onError: () => setIsSpeaking(false)
    });
    if (res.ok) {
      setTtsNotice(null);
      setIsSpeaking(true);
    } else {
      setIsSpeaking(false);
      setTtsNotice(res.message);
    }
  };

  return (
    <div
      className="fixed inset-0 z-40 flex items-end justify-center bg-[var(--backdrop)] p-0 sm:items-center sm:p-4"
      onClick={() => {
        stopSpeaking();
        onClose();
      }}
    >
      <div
        className="w-full max-w-lg rounded-t-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-elev)] p-4 pb-[max(1.25rem,env(safe-area-inset-bottom))] shadow-xl sm:rounded-[var(--radius-md)]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-[var(--text)]">
              Turn Details
            </h2>
            <p className="text-xs text-[var(--text-sec)]">
              {turn.speaker === "them"
                ? turn.speakerLabel || "Incoming speech"
                : "Your reply"}
              {turn.sttEngine ? ` · Engine: ${turn.sttEngine}` : ""}
              {typeof turn.sttConfidence === "number"
                ? ` · Confidence: ${Math.round(turn.sttConfidence * 100)}%`
                : ""}
              {turn.latencyTelemetry?.total_e2e_ms !== undefined
                ? ` · E2E: ${turn.latencyTelemetry.total_e2e_ms}ms`
                : ""}
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              stopSpeaking();
              onClose();
            }}
            aria-label="Close details"
            className="flex h-10 w-10 items-center justify-center rounded-[var(--radius-sm)] text-[var(--text-sec)] hover:bg-[var(--bg-card-2)]"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {turn.fallbackFrom && (
          <div className="mb-3 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 py-2 text-xs text-[var(--accent-focus)]">
            {turn.sttEngine === "whisper-native"
              ? "Used offline Whisper fallback"
              : turn.sttEngine === "gemini-flash-audio"
                ? "Used Gemini fallback"
                : turn.sttEngine
                  ? `Used ${turn.sttEngine} fallback`
                  : "Used fallback engine"}{" "}
            ({turn.fallbackFrom} unavailable
            {turn.fallbackReason ? `: ${turn.fallbackReason}` : ""}).
          </div>
        )}

        {turn.isUncertain && (
          <div className="mb-3 flex items-start gap-2 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] p-2.5 text-xs text-[var(--accent-score)]">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent-score)]" />
            <div>
              <p className="font-semibold">Uncertain transcript</p>
              <p>{turn.uncertaintyNote || "Some words may be unclear. You can edit the Sinhala text or re-record."}</p>
            </div>
          </div>
        )}

        {errorMessage && (
          <div
            role="alert"
            className="mb-3 rounded-[var(--radius-sm)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] px-3 py-2 text-xs text-[var(--accent-alert)]"
          >
            {errorMessage}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label
              htmlFor="turn-sinhala-input"
              className="mb-1 block text-xs font-medium text-[var(--text-sec)]"
            >
              Sinhala Script (editable)
            </label>
            <textarea
              id="turn-sinhala-input"
              rows={3}
              value={editedSinhala}
              onChange={(e) => setEditedSinhala(e.target.value)}
              readOnly={turn.speaker === "me"}
              className="font-sinhala w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] p-3 text-[18px] leading-relaxed text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
            />
            {turn.originalSinhalaText &&
              turn.originalSinhalaText !== turn.sinhalaText && (
                <p className="font-sinhala mt-1 text-xs text-[var(--text-muted)]">
                  Original STT: {turn.originalSinhalaText}
                </p>
              )}
          </div>

          <div className="rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] p-3">
            <p className="text-xs font-medium text-[var(--text-muted)]">English</p>
            <p className="mt-0.5 text-sm font-medium text-[var(--text)]">
              {turn.englishText}
            </p>
            {turn.singlishText && (
              <p className="mt-1 text-xs italic text-[var(--text-sec)]">
                Singlish: {turn.singlishText}
              </p>
            )}
          </div>

          {turn.speaker === "me" && (
            <div className="space-y-2 pt-1">
              <button
                type="button"
                onClick={handleToggleSpeak}
                className="flex min-h-12 w-full items-center justify-center gap-2 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card)] px-4 text-sm font-semibold text-[var(--text)] hover:bg-[var(--bg-card-2)]"
              >
                {isSpeaking ? (
                  <>
                    <VolumeX className="h-4 w-4 text-[var(--accent-alert)]" />
                    <span>Stop reading aloud</span>
                  </>
                ) : (
                  <>
                    <Volume2 className="h-4 w-4 text-[var(--accent-primary)]" />
                    <span>Read aloud (Sinhala)</span>
                  </>
                )}
              </button>
              {ttsNotice && (
                <p className="rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 py-2 text-xs text-[var(--accent-score)]">
                  {ttsNotice}
                </p>
              )}
            </div>
          )}

          {turn.speaker === "them" && (
            <div className="space-y-2 pt-1">
              {(onPlayRawClip || onVerifyClip || onSaveAsUserSlang) && (
                <div className="flex flex-wrap gap-1.5">
                  {turn.clipId && onPlayRawClip && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void onPlayRawClip(turn.clipId!)}
                      className="inline-flex min-h-9 items-center gap-1.5 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-xs font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                    >
                      <Play className="h-3.5 w-3.5" />
                      <span>Play Raw WAV</span>
                    </button>
                  )}
                  {onVerifyClip && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={async () => {
                        await onVerifyClip(turn);
                        setActionNotice("Clip marked verified for fine-tune export.");
                      }}
                      className="inline-flex min-h-9 items-center gap-1.5 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-xs font-semibold text-[var(--accent-primary)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                    >
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      <span>Verify Clip</span>
                    </button>
                  )}
                  {onSaveAsUserSlang && turn.englishText.trim() && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={async () => {
                        await onSaveAsUserSlang({
                          sinhala: editedSinhala.trim() || turn.sinhalaText,
                          singlish: turn.singlishText ?? "",
                          english: turn.englishText.trim()
                        });
                        setActionNotice("Saved to personal slang memory.");
                      }}
                      className="inline-flex min-h-9 items-center gap-1.5 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-xs font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                    >
                      <BookmarkPlus className="h-3.5 w-3.5" />
                      <span>Save Slang</span>
                    </button>
                  )}
                </div>
              )}
              {actionNotice && (
                <p className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card-2)] px-3 py-1.5 text-xs text-[var(--accent-primary)]">
                  {actionNotice}
                </p>
              )}
              <div className="flex gap-2">
                <button
                  type="submit"
                  disabled={busy || !editedSinhala.trim()}
                  className="inline-flex min-h-12 flex-1 items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-4 text-sm font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)] disabled:opacity-50"
                >
                  <RefreshCw className={`h-4 w-4 ${busy ? "animate-spin" : ""}`} />
                  <span>Edit & Re-translate</span>
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onStartRerecord(turn.id)}
                  className="inline-flex min-h-12 items-center justify-center gap-2 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card)] px-4 text-sm font-semibold text-[var(--text)] hover:bg-[var(--bg-card-2)] disabled:opacity-50"
                >
                  <Mic className="h-4 w-4" />
                  <span>Re-record</span>
                </button>
              </div>
            </div>
          )}
        </form>
      </div>
    </div>
  );
}
