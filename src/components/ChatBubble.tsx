import { useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Maximize2,
  RotateCcw,
  Volume2,
  VolumeX,
  X
} from "lucide-react";
import type { Turn } from "../../shared/types";
import { speakSinhala, stopSpeaking } from "../lib/tts";

export interface ParsedTurnDisplay {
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

export function parseTurnDisplay(turn: Turn): ParsedTurnDisplay {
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
      fallbackNotice =
        fallbackNotice.replace(/(?:·\s*)?Singlish:\s*.+$/i, "").trim() || null;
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
  const hasDetails = Boolean(
    showSinglishInDetails || keywords.length > 0 || fallbackNotice
  );

  const summaryParts: string[] = [];
  if (showSinglishInDetails) summaryParts.push("Singlish");
  if (keywords.length > 0) {
    summaryParts.push(
      `${keywords.length} ${keywords.length === 1 ? "keyword" : "keywords"}`
    );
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

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

interface ChatBubbleProps {
  turn: Turn;
  showSinglish: boolean;
  busy?: boolean;
  detailsExpanded: boolean;
  onToggleDetails: (turnId: string) => void;
  onSelectTurn: (turn: Turn) => void;
  onRetryTurn?: (turn: Turn) => void;
  onDismissTurn: (turnId: string) => void;
  onShowToOtherPerson: (turn: Turn) => void;
}

export function ChatBubble({
  turn,
  showSinglish,
  busy = false,
  detailsExpanded,
  onToggleDetails,
  onSelectTurn,
  onRetryTurn,
  onDismissTurn,
  onShowToOtherPerson
}: ChatBubbleProps) {
  const [copied, setCopied] = useState(false);
  const [speaking, setSpeaking] = useState(false);

  const isThem = turn.speaker === "them";
  const isTranscribing = turn.status === "transcribing";
  const isTranslating = turn.status === "translating";
  const isError = turn.status === "error";
  const timeLabel = formatTimestamp(turn.createdAt);

  // Shimmer bubble while transcribing
  if (isThem && isTranscribing) {
    return (
      <div className="flex justify-start" role="status" aria-live="polite">
        <div className="w-[82%] max-w-md rounded-[20px] rounded-tl-[6px] bg-[var(--bg-card)] px-4 py-3.5">
          <div className="flex items-center gap-2 text-xs font-medium text-[var(--accent-primary)]">
            <span className="h-2 w-2 rounded-full bg-[var(--accent-primary)]" />
            <span>Listening &amp; transcribing...</span>
          </div>
          <div className="shimmer-bar mt-2.5 h-4 w-4/5 rounded-full" />
          <div className="shimmer-bar mt-2 h-3.5 w-3/5 rounded-full" />
        </div>
      </div>
    );
  }

  // Failed transcription bubble
  if (isThem && isError && !turn.sinhalaText) {
    return (
      <div className="flex justify-start">
        <div className="flex w-full max-w-md items-start gap-2.5 rounded-[20px] rounded-tl-[6px] bg-[var(--bg-card)] px-4 py-3 text-sm text-[var(--accent-alert)]">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div className="min-w-0 flex-1">
            <p className="font-semibold">Could not transcribe audio</p>
            {turn.errorMessage && (
              <p className="mt-0.5 text-xs text-[var(--text-sec)]">
                {turn.errorMessage}
              </p>
            )}
          </div>
          <button
            type="button"
            onClick={() => onDismissTurn(turn.id)}
            aria-label="Dismiss failed clip"
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full text-[var(--text-sec)] hover:bg-[var(--bg-card-2)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>
    );
  }

  const parsed = isThem ? parseTurnDisplay(turn) : null;
  const englishDisplay = isThem && parsed ? parsed.primaryText : turn.englishText;
  const sinhalaDisplay = turn.sinhalaText;
  const canUseActions = !isTranslating && !isError && Boolean(sinhalaDisplay || englishDisplay);

  const handleCopy = async () => {
    const parts = [englishDisplay, sinhalaDisplay].filter(Boolean);
    if (parts.length === 0) return;
    try {
      await navigator.clipboard.writeText(parts.join("\n"));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard API unavailable
    }
  };

  const handleSpeak = () => {
    if (!sinhalaDisplay) return;
    if (speaking) {
      stopSpeaking();
      setSpeaking(false);
      return;
    }
    const res = speakSinhala(sinhalaDisplay, {
      onEnd: () => setSpeaking(false),
      onError: () => setSpeaking(false)
    });
    setSpeaking(res.ok);
  };

  return (
    <div className={`flex ${isThem ? "justify-start" : "justify-end"}`}>
      <article
        className={`flex max-w-[88%] flex-col transition-colors duration-150 ${
          isThem
            ? "rounded-[20px] rounded-tl-[6px] bg-[var(--bg-card)]"
            : "rounded-[20px] rounded-tr-[6px] bg-[var(--bg-bubble-me)]"
        }`}
      >
        {/* Main clickable content area (opens TurnDetailSheet) */}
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
          className={`px-4 pt-3.5 pb-2 text-left ${
            isTranslating ? "cursor-default" : "cursor-pointer"
          }`}
        >
          {/* Meta row: speaker / timestamp / status pill */}
          <div className="mb-1 flex items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
            <span className="font-medium">
              {isThem ? turn.speakerLabel || "Sinhala" : `You${turn.register ? ` · ${turn.register}` : ""}`}
            </span>
            <div className="flex items-center gap-1.5">
              {isThem &&
                !isTranslating &&
                !isError &&
                (turn.isUncertain ||
                  turn.translationEngine === "offline-rules" ||
                  turn.translationEngine === "offline-model") && (
                  <span className="rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-sec)]">
                    {turn.isUncertain
                      ? "Check"
                      : turn.translationEngine === "offline-rules"
                        ? "Offline"
                        : "On-device"}
                  </span>
                )}
              {timeLabel && <time dateTime={turn.createdAt}>{timeLabel}</time>}
            </div>
          </div>

          {/* Primary English translation (18-20px, high contrast) */}
          {isThem && isTranslating ? (
            <div className="space-y-2 py-1" role="status" aria-live="polite">
              <div className="shimmer-bar h-5 w-48 rounded-full" />
              <div className="shimmer-bar h-4 w-32 rounded-full" />
            </div>
          ) : isThem && isError ? (
            <div className="flex items-center justify-between gap-3 py-1 text-sm text-[var(--accent-alert)]">
              <p className="flex-1 leading-snug">
                {turn.errorMessage || "Translation failed — tap to retry."}
              </p>
              {turn.sinhalaText && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onRetryTurn?.(turn);
                  }}
                  disabled={busy}
                  className="inline-flex min-h-10 shrink-0 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-3 text-xs font-semibold text-[var(--accent-alert)] hover:opacity-90 disabled:opacity-50"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  <span>Retry</span>
                </button>
              )}
            </div>
          ) : (
            <>
              {isThem && parsed && parsed.primaryKind !== "english" && (
                <span className="mb-0.5 inline-block text-xs font-semibold text-[var(--text-sec)]">
                  {parsed.primaryKind === "singlish" ? "Singlish" : "Closest match"}
                </span>
              )}
              <p
                className="whitespace-pre-line font-semibold leading-snug text-[var(--text)]"
                style={{ fontSize: "var(--en-base)" }}
              >
                {englishDisplay}
              </p>
            </>
          )}

          {/* Secondary Sinhala transcript beneath English */}
          {sinhalaDisplay && (
            <p
              lang="si"
              className="font-sinhala mt-1.5 whitespace-pre-line leading-relaxed text-[var(--text-sec)]"
              style={{ fontSize: "var(--si-base)" }}
            >
              {sinhalaDisplay}
            </p>
          )}

          {/* Singlish guide on my replies when enabled */}
          {!isThem && showSinglish && turn.singlishText && (
            <p className="mt-1 text-sm italic text-[var(--text-muted)]">
              {turn.singlishText}
            </p>
          )}

          {/* Collapsible details for Sinhala turns */}
          {isThem && !isTranslating && !isError && parsed?.hasDetails && (
            <div className="mt-2">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onToggleDetails(turn.id);
                }}
                aria-expanded={detailsExpanded}
                className="inline-flex min-h-8 items-center gap-1 text-xs font-medium text-[var(--text-muted)] transition-colors hover:text-[var(--text)]"
              >
                {detailsExpanded ? (
                  <ChevronDown className="h-3.5 w-3.5 shrink-0" />
                ) : (
                  <ChevronRight className="h-3.5 w-3.5 shrink-0" />
                )}
                <span>{parsed.detailSummary}</span>
              </button>

              {detailsExpanded && (
                <div
                  className="mt-1.5 space-y-1.5 rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] p-2.5 text-xs"
                  onClick={(e) => e.stopPropagation()}
                >
                  {parsed.singlish && (
                    <p className="text-[var(--text-sec)]">
                      <span className="font-semibold text-[var(--text-muted)]">
                        Singlish:{" "}
                      </span>
                      <span className="italic">{parsed.singlish}</span>
                    </p>
                  )}
                  {parsed.keywords.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {parsed.keywords.map((kw, idx) => (
                        <span
                          key={`${kw}-${idx}`}
                          className="rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-2.5 py-0.5 text-xs text-[var(--text-sec)]"
                        >
                          {kw}
                        </span>
                      ))}
                    </div>
                  )}
                  {parsed.fallbackNotice && (
                    <p className="leading-snug text-[var(--text-sec)]">
                      {parsed.fallbackNotice}
                    </p>
                  )}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Per-bubble Action Row: Speak, Copy, Show to Other Person (48px targets) */}
        {canUseActions && (
          <div className="flex items-center gap-1 px-1.5 pb-1">
            {sinhalaDisplay && (
              <button
                type="button"
                onClick={handleSpeak}
                aria-label={speaking ? "Stop speaking Sinhala" : "Speak Sinhala aloud"}
                className={`flex h-12 min-w-12 items-center justify-center rounded-full transition-colors duration-150 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)] ${
                  speaking
                    ? "text-[var(--accent-primary)]"
                    : "text-[var(--text-muted)] hover:bg-[var(--bg-card-2)] hover:text-[var(--text)]"
                }`}
              >
                {speaking ? (
                  <VolumeX className="h-[18px] w-[18px]" />
                ) : (
                  <Volume2 className="h-[18px] w-[18px]" />
                )}
              </button>
            )}

            <button
              type="button"
              onClick={() => void handleCopy()}
              aria-label={copied ? "Copied to clipboard" : "Copy translation"}
              className="flex h-12 min-w-12 items-center justify-center rounded-full text-[var(--text-muted)] transition-colors duration-150 hover:bg-[var(--bg-card-2)] hover:text-[var(--text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)]"
            >
              {copied ? (
                <Check className="h-[18px] w-[18px] text-[var(--accent-primary)]" />
              ) : (
                <Copy className="h-[18px] w-[18px]" />
              )}
            </button>

            {sinhalaDisplay && (
              <button
                type="button"
                onClick={() => onShowToOtherPerson(turn)}
                aria-label="Show Sinhala to other person"
                className="flex h-12 items-center gap-1.5 rounded-full px-3 text-xs font-medium text-[var(--text-sec)] transition-colors duration-150 hover:bg-[var(--bg-card-2)] hover:text-[var(--text)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)]"
              >
                <Maximize2 className="h-4 w-4 shrink-0" />
                <span>Show</span>
              </button>
            )}
          </div>
        )}
      </article>
    </div>
  );
}
