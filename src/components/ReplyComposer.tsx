import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  Maximize2,
  Minimize2,
  Sparkles,
  Volume2,
  VolumeX
} from "lucide-react";
import type { ReplyRegister, SuggestedReply } from "../../shared/types";
import {
  getSinhalaTtsStatus,
  speakSinhala,
  stopSpeaking,
  subscribeVoicesChanged
} from "../lib/tts";

interface ReplyComposerProps {
  initialChip?: SuggestedReply;
  defaultRegister: ReplyRegister;
  showSinglish: boolean;
  busy: boolean;
  errorMessage: string | null;
  onGenerateSinhala: (
    englishText: string,
    register: ReplyRegister,
    signal?: AbortSignal
  ) => Promise<{ sinhalaText: string; singlishText: string; register: ReplyRegister }>;
  onAddToConversation: (params: {
    englishText: string;
    sinhalaText: string;
    singlishText: string;
    register: ReplyRegister;
  }) => void;
  onBack: () => void;
}

const REGISTERS: ReadonlyArray<{ id: ReplyRegister; label: string }> = [
  { id: "casual", label: "Casual" },
  { id: "polite", label: "Polite" },
  { id: "formal", label: "Formal" }
];

export function ReplyComposer({
  initialChip,
  defaultRegister,
  showSinglish,
  busy,
  errorMessage,
  onGenerateSinhala,
  onAddToConversation,
  onBack
}: ReplyComposerProps) {
  const initialRegister: ReplyRegister =
    initialChip?.tone === "casual" ? "casual" : defaultRegister;
  const [englishText, setEnglishText] = useState(initialChip?.english ?? "");
  const [sinhalaText, setSinhalaText] = useState(initialChip?.sinhala ?? "");
  const [singlishText, setSinglishText] = useState(initialChip?.singlish ?? "");
  const [register, setRegister] = useState<ReplyRegister>(initialRegister);
  const replyCacheRef = useRef<
    Map<string, { sinhalaText: string; singlishText: string; register: ReplyRegister }>
  >(new Map());
  const mountedRef = useRef(true);
  const requestIdRef = useRef(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const [fullscreenCard, setFullscreenCard] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [ttsNotice, setTtsNotice] = useState<string | null>(null);
  const [hasSinhalaVoice, setHasSinhalaVoice] = useState(
    () => getSinhalaTtsStatus().hasSinhalaVoice
  );

  useEffect(() => {
    const trimmed = initialChip?.english.trim();
    if (trimmed && initialChip?.sinhala.trim()) {
      replyCacheRef.current.set(`${trimmed}\0${initialRegister}`, {
        sinhalaText: initialChip.sinhala,
        singlishText: initialChip.singlish,
        register: initialRegister
      });
    }
  }, [initialChip, initialRegister]);

  useEffect(() => {
    const syncVoice = () => {
      const status = getSinhalaTtsStatus();
      setHasSinhalaVoice(status.hasSinhalaVoice);
      if (status.hasSinhalaVoice) {
        setTtsNotice(null);
      }
    };
    syncVoice();
    return subscribeVoicesChanged(syncVoice);
  }, []);

  const abortInFlight = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  };

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestIdRef.current += 1;
      abortInFlight();
      stopSpeaking();
    };
  }, []);

  const handleGenerate = async (
    targetReg = register,
    opts?: { allowWhileBusy?: boolean }
  ) => {
    const trimmed = englishText.trim();
    if (!trimmed || (busy && !opts?.allowWhileBusy)) return;
    stopSpeaking();
    setIsSpeaking(false);
    abortInFlight();

    const requestId = ++requestIdRef.current;
    const cacheKey = `${trimmed}\0${targetReg}`;
    const cached = replyCacheRef.current.get(cacheKey);
    if (cached) {
      setSinhalaText(cached.sinhalaText);
      setSinglishText(cached.singlishText);
      setRegister(cached.register);
      return;
    }

    const controller =
      typeof AbortController !== "undefined" ? new AbortController() : null;
    abortControllerRef.current = controller;

    try {
      const res = await onGenerateSinhala(trimmed, targetReg, controller?.signal);
      replyCacheRef.current.set(cacheKey, res);
      if (
        !mountedRef.current ||
        controller?.signal.aborted ||
        requestIdRef.current !== requestId
      ) {
        return;
      }
      setSinhalaText(res.sinhalaText);
      setSinglishText(res.singlishText);
      setRegister(res.register);
    } catch {
      /* error surfaced via App errorState (or ignored on abort) */
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  };

  const handleRegisterChange = async (nextReg: ReplyRegister) => {
    if (nextReg === register) return;
    setRegister(nextReg);
    if (englishText.trim()) {
      try {
        await handleGenerate(nextReg, { allowWhileBusy: true });
      } catch {
        /* error surfaced via App errorState */
      }
    }
  };

  const handleToggleSpeak = () => {
    if (isSpeaking) {
      stopSpeaking();
      setIsSpeaking(false);
      return;
    }

    const res = speakSinhala(sinhalaText, {
      onEnd: () => {
        if (mountedRef.current) setIsSpeaking(false);
      },
      onError: () => {
        if (mountedRef.current) setIsSpeaking(false);
      }
    });

    if (res.ok) {
      setTtsNotice(null);
      setIsSpeaking(true);
    } else {
      setIsSpeaking(false);
      setTtsNotice(res.message);
    }
  };

  const handleSave = () => {
    if (!englishText.trim() || !sinhalaText.trim()) return;
    stopSpeaking();
    setIsSpeaking(false);
    onAddToConversation({
      englishText: englishText.trim(),
      sinhalaText: sinhalaText.trim(),
      singlishText: singlishText.trim(),
      register
    });
  };

  if (fullscreenCard && sinhalaText) {
    return (
      <div className="flex h-full flex-col justify-between bg-stone-950 px-5 pb-[max(1.5rem,env(safe-area-inset-bottom))] pt-[max(1.5rem,env(safe-area-inset-top))] text-white">
        <div className="flex items-center justify-between gap-2">
          <span className="rounded-full bg-stone-800 px-3 py-1 text-xs text-stone-300">
            Show to other person
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleToggleSpeak}
              className="inline-flex h-11 items-center gap-1.5 rounded-xl bg-stone-800 px-3 text-xs font-medium text-white"
            >
              {isSpeaking ? (
                <>
                  <VolumeX className="h-4 w-4 text-rose-300" />
                  <span>Stop</span>
                </>
              ) : (
                <>
                  <Volume2 className="h-4 w-4 text-teal-300" />
                  <span>{hasSinhalaVoice ? "Read aloud" : "No Sinhala voice"}</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() => setFullscreenCard(false)}
              className="flex h-11 w-11 items-center justify-center rounded-xl bg-stone-800 text-white"
              aria-label="Exit full screen card"
            >
              <Minimize2 className="h-5 w-5" />
            </button>
          </div>
        </div>

        <div className="my-auto space-y-5 text-center">
          <p className="font-sinhala text-[32px] font-semibold leading-snug text-white">
            {sinhalaText}
          </p>
          {showSinglish && singlishText && (
            <p className="text-lg italic text-teal-300">{singlishText}</p>
          )}
          <p className="text-sm text-stone-400">{englishText}</p>
          {ttsNotice && (
            <p className="mx-auto max-w-xs rounded-xl bg-stone-900 px-3 py-2 text-xs text-amber-300">
              {ttsNotice}
            </p>
          )}
        </div>

        <button
          type="button"
          onClick={handleSave}
          className="flex h-14 w-full items-center justify-center gap-2 rounded-2xl bg-teal-600 text-base font-semibold text-white"
        >
          <Check className="h-5 w-5" />
          <span>Add to conversation</span>
        </button>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col bg-stone-50">
      <header className="flex items-center justify-between border-b border-stone-200 bg-white px-3 pb-2.5 pt-[max(0.625rem,env(safe-area-inset-top))]">
        <button
          type="button"
          onClick={() => {
            abortInFlight();
            stopSpeaking();
            onBack();
          }}
          aria-label="Back to conversation"
          className="flex h-11 min-w-11 items-center justify-center rounded-xl text-stone-700 hover:bg-stone-100"
        >
          <ArrowLeft className="h-5 w-5" />
        </button>
        <h1 className="text-base font-semibold text-stone-900">Reply in Sinhala</h1>
        <div className="w-11" />
      </header>

      <main className="flex-1 space-y-4 overflow-y-auto p-4">
        {/* English Input */}
        <div className="space-y-2 rounded-2xl border border-stone-200 bg-white p-3.5 shadow-xs">
          <label
            htmlFor="reply-english"
            className="block text-xs font-semibold uppercase tracking-wide text-stone-500"
          >
            Your Reply (English)
          </label>
          <textarea
            id="reply-english"
            rows={2}
            value={englishText}
            onChange={(e) => {
              requestIdRef.current += 1;
              abortInFlight();
              setEnglishText(e.target.value);
            }}
            placeholder="Type what you want to say in English..."
            className="w-full rounded-xl border border-stone-300 p-2.5 text-base text-stone-900 focus:border-teal-600 focus:outline-none"
          />

          {/* Tone / Register Selector */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <div className="flex flex-wrap gap-1.5">
              {REGISTERS.map((r) => (
                <button
                  key={r.id}
                  type="button"
                  onClick={() => void handleRegisterChange(r.id)}
                  className={`min-h-10 rounded-xl px-3 text-xs font-semibold transition ${
                    register === r.id
                      ? "bg-teal-700 text-white"
                      : "border border-stone-200 bg-stone-50 text-stone-700 hover:bg-stone-100"
                  }`}
                >
                  {r.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              disabled={busy || !englishText.trim()}
              onClick={() => void handleGenerate()}
              className="inline-flex min-h-10 items-center gap-1.5 rounded-xl bg-stone-900 px-3.5 text-xs font-semibold text-white hover:bg-stone-800 disabled:opacity-50"
            >
              <Sparkles className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
              <span>{busy ? "Converting..." : "Translate"}</span>
            </button>
          </div>
        </div>

        {errorMessage && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
            {errorMessage}
          </div>
        )}

        {/* High-Contrast Show Card */}
        <div className="rounded-3xl border-2 border-teal-700 bg-white p-5 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-teal-800">
              Show Phone Screen
            </span>
            {sinhalaText && (
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={handleToggleSpeak}
                  className={`inline-flex min-h-9 items-center gap-1 rounded-lg px-2.5 text-xs font-medium ${
                    hasSinhalaVoice
                      ? "bg-stone-100 text-stone-800 hover:bg-stone-200"
                      : "bg-amber-50 text-amber-800 hover:bg-amber-100"
                  }`}
                >
                  {isSpeaking ? (
                    <>
                      <VolumeX className="h-3.5 w-3.5 text-rose-600" />
                      <span>Stop</span>
                    </>
                  ) : (
                    <>
                      <Volume2 className="h-3.5 w-3.5" />
                      <span>Read aloud</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => setFullscreenCard(true)}
                  className="inline-flex min-h-9 items-center gap-1 rounded-lg bg-teal-50 px-2.5 text-xs font-medium text-teal-800 hover:bg-teal-100"
                >
                  <Maximize2 className="h-3.5 w-3.5" />
                  <span>Full screen</span>
                </button>
              </div>
            )}
          </div>

          {sinhalaText ? (
            <div className="space-y-3">
              <p className="font-sinhala text-[28px] font-semibold leading-snug text-stone-950">
                {sinhalaText}
              </p>
              {showSinglish && singlishText && (
                <div className="rounded-xl bg-teal-50 px-3 py-2">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-teal-800">
                    Read aloud (Singlish)
                  </p>
                  <p className="mt-0.5 text-base font-medium text-teal-950">
                    {singlishText}
                  </p>
                </div>
              )}
              {ttsNotice && (
                <p className="rounded-xl border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-900">
                  {ttsNotice}
                </p>
              )}
            </div>
          ) : (
            <p className="py-6 text-center text-sm text-stone-400">
              Type your reply above and tap Translate to show Sinhala script here.
            </p>
          )}
        </div>
      </main>

      <footer className="border-t border-stone-200 bg-white p-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
        <button
          type="button"
          disabled={!englishText.trim() || !sinhalaText.trim() || busy}
          onClick={handleSave}
          className="flex h-14 w-full items-center justify-center gap-2 rounded-2xl bg-teal-700 text-base font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
        >
          <Check className="h-5 w-5" />
          <span>Add to conversation</span>
        </button>
      </footer>
    </div>
  );
}
