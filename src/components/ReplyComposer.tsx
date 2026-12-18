import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  Check,
  Maximize2,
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
import { ShowToOtherPerson } from "./ShowToOtherPerson";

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

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--bg)]">
      <header className="flex shrink-0 items-center justify-between bg-[var(--bg)] px-2 py-2">
        <button
          type="button"
          onClick={() => {
            abortInFlight();
            stopSpeaking();
            onBack();
          }}
          aria-label="Back to translate"
          className="flex h-12 w-12 items-center justify-center rounded-full text-[var(--text-sec)] transition-colors hover:bg-[var(--bg-card)] hover:text-[var(--text)]"
        >
          <ArrowLeft className="h-5 w-5" />
        </button>
        <h2 className="text-base font-semibold text-[var(--text)]">Reply in Sinhala</h2>
        <div className="w-12" />
      </header>

      <main className="feed-scroll min-h-0 flex-1">
        <div className="mx-auto w-full max-w-2xl space-y-4 px-4 py-3">
          {/* English Input Card */}
          <section className="space-y-3 rounded-[var(--radius-lg)] bg-[var(--bg-card)] p-4">
            <label
              htmlFor="reply-english"
              className="block text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]"
            >
              Your reply (English)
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
              placeholder="Type what you want to say..."
              className="w-full rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] p-3.5 text-base text-[var(--text)] placeholder:text-[var(--text-muted)] focus:outline-2 focus:outline-[var(--accent-primary)]"
            />

            {/* Tone / Register Selector + Convert */}
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div
                role="radiogroup"
                aria-label="Reply tone"
                className="inline-flex rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] p-1"
              >
                {REGISTERS.map((r) => {
                  const selected = register === r.id;
                  return (
                    <button
                      key={r.id}
                      type="button"
                      role="radio"
                      aria-checked={selected}
                      onClick={() => void handleRegisterChange(r.id)}
                      className={`min-h-10 rounded-[var(--radius-pill)] px-3.5 text-sm font-semibold transition-colors duration-150 ${
                        selected
                          ? "bg-[var(--bg-card)] text-[var(--text)] shadow-xs"
                          : "text-[var(--text-muted)] hover:text-[var(--text)]"
                      }`}
                    >
                      {r.label}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                disabled={busy || !englishText.trim()}
                onClick={() => void handleGenerate()}
                className="inline-flex min-h-12 items-center gap-2 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-4 text-sm font-semibold text-[var(--text)] transition-colors hover:opacity-90 disabled:opacity-45"
              >
                <Sparkles className={`h-4 w-4 ${busy ? "animate-spin" : ""}`} />
                <span>{busy ? "Translating..." : "Translate"}</span>
              </button>
            </div>
          </section>

          {errorMessage && (
            <div
              role="alert"
              className="rounded-[var(--radius-md)] bg-[var(--bg-card)] px-4 py-3 text-sm text-[var(--accent-alert)]"
            >
              {errorMessage}
            </div>
          )}

          {/* Sinhala Preview & Show Card */}
          <section className="rounded-[var(--radius-lg)] bg-[var(--bg-card)] p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Sinhala Reply
              </span>
              {sinhalaText && (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={handleToggleSpeak}
                    aria-label={isSpeaking ? "Stop reading aloud" : "Speak Sinhala aloud"}
                    className={`inline-flex min-h-12 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-3.5 text-sm font-medium transition-colors ${
                      hasSinhalaVoice ? "text-[var(--text)]" : "text-[var(--text-sec)]"
                    }`}
                  >
                    {isSpeaking ? (
                      <>
                        <VolumeX className="h-4 w-4 text-[var(--accent-alert)]" />
                        <span>Stop</span>
                      </>
                    ) : (
                      <>
                        <Volume2 className="h-4 w-4" />
                        <span>Speak</span>
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() => setFullscreenCard(true)}
                    aria-label="Show full screen to other person"
                    className="inline-flex min-h-12 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-3.5 text-sm font-medium text-[var(--text)] transition-colors hover:opacity-90"
                  >
                    <Maximize2 className="h-4 w-4" />
                    <span>Show</span>
                  </button>
                </div>
              )}
            </div>

            {sinhalaText ? (
              <div className="space-y-3">
                <p
                  lang="si"
                  className="font-sinhala text-[1.75rem] font-semibold leading-snug text-[var(--text)]"
                >
                  {sinhalaText}
                </p>
                {showSinglish && singlishText && (
                  <div className="rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] px-3.5 py-2.5">
                    <p className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Singlish guide
                    </p>
                    <p className="mt-0.5 text-base font-medium italic text-[var(--text)]">
                      {singlishText}
                    </p>
                  </div>
                )}
                {ttsNotice && (
                  <p className="rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] px-3.5 py-2 text-sm text-[var(--text-sec)]">
                    {ttsNotice}
                  </p>
                )}
              </div>
            ) : (
              <p className="py-8 text-center text-base text-[var(--text-muted)]">
                Type your reply above and tap Translate.
              </p>
            )}
          </section>
        </div>
      </main>

      <footer className="bg-[var(--bg-elev)] p-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
        <div className="mx-auto w-full max-w-2xl">
          <button
            type="button"
            disabled={!englishText.trim() || !sinhalaText.trim() || busy}
            onClick={handleSave}
            className="flex min-h-14 w-full items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--accent-primary)] text-base font-semibold text-[var(--accent-on-primary)] transition-colors duration-150 hover:bg-[var(--accent-primary-hover)] disabled:opacity-45"
          >
            <Check className="h-5 w-5" />
            <span>Add to conversation</span>
          </button>
        </div>
      </footer>

      {fullscreenCard && sinhalaText && (
        <ShowToOtherPerson
          sinhalaText={sinhalaText}
          englishText={englishText}
          singlishText={showSinglish ? singlishText : undefined}
          onClose={() => setFullscreenCard(false)}
        />
      )}
    </div>
  );
}
