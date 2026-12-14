import React, { useEffect, useState } from "react";
import { AlertTriangle, Mic, RefreshCw, Volume2, VolumeX, X } from "lucide-react";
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
}

export function TurnDetailSheet({
  turn,
  busy,
  errorMessage,
  onClose,
  onSaveAndRetranslate,
  onStartRerecord
}: TurnDetailSheetProps) {
  const [editedSinhala, setEditedSinhala] = useState(turn.sinhalaText);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [ttsNotice, setTtsNotice] = useState<string | null>(null);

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
      className="fixed inset-0 z-40 flex items-end justify-center bg-black/45 p-0 sm:items-center sm:p-4"
      onClick={() => {
        stopSpeaking();
        onClose();
      }}
    >
      <div
        className="w-full max-w-lg rounded-t-3xl bg-white p-4 pb-[max(1.25rem,env(safe-area-inset-bottom))] shadow-xl sm:rounded-3xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-stone-900">
              Turn Details
            </h2>
            <p className="text-xs text-stone-500">
              {turn.speaker === "them" ? "Incoming speech" : "Your reply"}
              {turn.sttEngine ? ` · Engine: ${turn.sttEngine}` : ""}
              {typeof turn.sttConfidence === "number"
                ? ` · Confidence: ${Math.round(turn.sttConfidence * 100)}%`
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
            className="flex h-10 w-10 items-center justify-center rounded-xl text-stone-500 hover:bg-stone-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {turn.fallbackFrom && (
          <div className="mb-3 rounded-xl border border-sky-200 bg-sky-50 px-3 py-2 text-xs text-sky-900">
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
          <div className="mb-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-900">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div>
              <p className="font-semibold">Uncertain transcript</p>
              <p>{turn.uncertaintyNote || "Some words may be unclear. You can edit the Sinhala text or re-record."}</p>
            </div>
          </div>
        )}

        {errorMessage && (
          <div
            role="alert"
            className="mb-3 rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800"
          >
            {errorMessage}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label
              htmlFor="turn-sinhala-input"
              className="mb-1 block text-xs font-medium text-stone-600"
            >
              Sinhala Script (editable)
            </label>
            <textarea
              id="turn-sinhala-input"
              rows={3}
              value={editedSinhala}
              onChange={(e) => setEditedSinhala(e.target.value)}
              readOnly={turn.speaker === "me"}
              className="font-sinhala w-full rounded-xl border border-stone-300 p-3 text-[18px] leading-relaxed text-stone-900 focus:border-teal-600 focus:outline-none"
            />
            {turn.originalSinhalaText &&
              turn.originalSinhalaText !== turn.sinhalaText && (
                <p className="font-sinhala mt-1 text-xs text-stone-400">
                  Original STT: {turn.originalSinhalaText}
                </p>
              )}
          </div>

          <div className="rounded-xl bg-stone-50 p-3">
            <p className="text-xs font-medium text-stone-500">English</p>
            <p className="mt-0.5 text-sm font-medium text-stone-900">
              {turn.englishText}
            </p>
            {turn.singlishText && (
              <p className="mt-1 text-xs italic text-stone-600">
                Singlish: {turn.singlishText}
              </p>
            )}
          </div>

          {turn.speaker === "me" && (
            <div className="space-y-2 pt-1">
              <button
                type="button"
                onClick={handleToggleSpeak}
                className="flex min-h-12 w-full items-center justify-center gap-2 rounded-xl border border-stone-300 bg-white px-4 text-sm font-semibold text-stone-800 hover:bg-stone-100"
              >
                {isSpeaking ? (
                  <>
                    <VolumeX className="h-4 w-4 text-rose-600" />
                    <span>Stop reading aloud</span>
                  </>
                ) : (
                  <>
                    <Volume2 className="h-4 w-4 text-teal-700" />
                    <span>Read aloud (Sinhala)</span>
                  </>
                )}
              </button>
              {ttsNotice && (
                <p className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                  {ttsNotice}
                </p>
              )}
            </div>
          )}

          {turn.speaker === "them" && (
            <div className="flex gap-2 pt-1">
              <button
                type="submit"
                disabled={busy || !editedSinhala.trim()}
                className="inline-flex min-h-12 flex-1 items-center justify-center gap-2 rounded-xl bg-teal-700 px-4 text-sm font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
              >
                <RefreshCw className={`h-4 w-4 ${busy ? "animate-spin" : ""}`} />
                <span>Edit & Re-translate</span>
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => onStartRerecord(turn.id)}
                className="inline-flex min-h-12 items-center justify-center gap-2 rounded-xl border border-stone-300 bg-white px-4 text-sm font-semibold text-stone-800 hover:bg-stone-100 disabled:opacity-50"
              >
                <Mic className="h-4 w-4" />
                <span>Re-record</span>
              </button>
            </div>
          )}
        </form>
      </div>
    </div>
  );
}
