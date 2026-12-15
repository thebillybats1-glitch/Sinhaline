import type { z } from "zod";
import {
  ToSinhalaRequestSchema,
  ToSinhalaResponseSchema,
  TranslateAndSuggestRequestSchema,
  TranslateAndSuggestResponseSchema
} from "../../../shared/schemas.js";
import type {
  ToSinhalaResponse,
  TranslateAndSuggestResponse
} from "../../../shared/types.js";
import type { OfflineModelTranslator } from "./model-translator.js";
import {
  matchExactPhraseOrSlang,
  searchCombinedSlang,
  type PhraseMatchProvenance
} from "./colombo-slang.js";
import {
  extractGlossaryHints,
  getOfflineSuggestedReplies,
  inferCategoryFromNote,
  matchEnglishPhrase,
  matchSinhalaPhrase,
  type PhraseCategory
} from "./offline-phrasebook.js";
import {
  containsSinhalaScript,
  transliterateSinhalaToSinglish
} from "./sinhala-transliterate.js";

export type OfflineTranslationEngine = "offline-model" | "offline-rules";

export interface OfflineTranslateAndSuggestResult extends TranslateAndSuggestResponse {
  translationEngine: OfflineTranslationEngine;
  singlishText?: string;
  matchProvenance?: PhraseMatchProvenance;
}

export interface OfflineToSinhalaResult extends ToSinhalaResponse {
  translationEngine: OfflineTranslationEngine;
}

interface ParsedBilingualLines {
  sinhalaLines: string[];
  englishLines: string[];
  hasBilingualTags: boolean;
}

function parseLiveTaggedLines(raw: string): ParsedBilingualLines {
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  const sinhalaLines: string[] = [];
  const englishLines: string[] = [];
  let hasBilingualTags = false;

  for (const line of lines) {
    if (/^\[EN\]/i.test(line)) {
      hasBilingualTags = true;
      const body = line.replace(/^\[EN\]\s*/i, "").trim();
      if (body) englishLines.push(body);
    } else if (/^\[SI\]/i.test(line)) {
      hasBilingualTags = true;
      const body = line.replace(/^\[SI\]\s*/i, "").trim();
      if (body) sinhalaLines.push(body);
    } else {
      sinhalaLines.push(line);
    }
  }

  return { sinhalaLines, englishLines, hasBilingualTags };
}

/**
 * Two-layer true offline translation pipeline:
 * - **Layer 2 (Pluggable Model):** Uses a local quantized NLLB-200 or GGUF model
 *   loaded from Android `filesDir/models/` when installed and ready.
 * - **Layer 1 (Immediate Zero-Model Fallback):** Always available offline via
 *   curated Sri Lanka phrasebook/glossary + rule-based Sinhala → Singlish
 *   transliteration and context-aware suggested replies.
 */
export class OfflineTranslationPipeline {
  private readonly modelTranslator?: OfflineModelTranslator | null;

  constructor(opts?: { modelTranslator?: OfflineModelTranslator | null }) {
    this.modelTranslator = opts?.modelTranslator ?? null;
  }

  async translateAndSuggest(
    input: z.infer<typeof TranslateAndSuggestRequestSchema>
  ): Promise<OfflineTranslateAndSuggestResult> {
    const req = TranslateAndSuggestRequestSchema.parse(input);
    const parsed = parseLiveTaggedLines(req.sinhalaText);
    const primarySinhala = parsed.sinhalaLines.join(" ").trim();
    const noteCategory = inferCategoryFromNote(req.conversationNote);

    // Pure English tagged clip in Live Listen: no translation needed
    if (!primarySinhala && parsed.englishLines.length > 0) {
      const englishText = parsed.englishLines.join(" ");
      const validated = TranslateAndSuggestResponseSchema.parse({
        englishText,
        isUncertain: false,
        suggestedReplies: getOfflineSuggestedReplies(noteCategory, req.conversationNote)
      });
      return {
        ...validated,
        translationEngine: "offline-rules"
      };
    }

    const sinhalaSource = primarySinhala || req.sinhalaText;
    const singlish = containsSinhalaScript(sinhalaSource)
      ? transliterateSinhalaToSinglish(sinhalaSource)
      : sinhalaSource;

    // Layer 2: Pluggable on-device neural translation model (LiteRT-LM / NLLB-200 / GGUF)
    if (this.modelTranslator) {
      try {
        if (await this.modelTranslator.isReady()) {
          const modelOut = await this.modelTranslator.translateSiToEn(
            sinhalaSource,
            {
              conversationNote: req.conversationNote,
              history: req.history.slice(-2)
            }
          );
          const combinedEnglish =
            parsed.englishLines.length > 0
              ? `Sinhala: ${modelOut.englishText}\nEnglish: ${parsed.englishLines.join(" ")}`
              : modelOut.englishText;

          const glossary = extractGlossaryHints(sinhalaSource);
          const category = glossary.inferredCategory ?? noteCategory;
          const validated = TranslateAndSuggestResponseSchema.parse({
            englishText: combinedEnglish,
            isUncertain: false,
            suggestedReplies: getOfflineSuggestedReplies(
              category,
              req.conversationNote
            ),
            ...(modelOut.translateDoneMs !== undefined
              ? { translateDoneMs: modelOut.translateDoneMs }
              : {})
          });
          return {
            ...validated,
            translationEngine: "offline-model",
            singlishText: singlish
          };
        }
      } catch (err) {
        console.warn(
          `[OfflineTranslationPipeline] Layer-2 translateSiToEn failed, falling back to Layer-1 rules: ${
            err instanceof Error ? err.message : String(err)
          }`,
          err
        );
      }
    }

    // Layer 1: Exact phrasebook/slang match first, then fuzzy phrasebook + combined user/Colombo FTS5 slang + glossary
    const exactMatch = matchExactPhraseOrSlang(sinhalaSource);
    const phraseMatch = exactMatch ?? matchSinhalaPhrase(sinhalaSource);
    const slangFtsHits = !exactMatch
      ? await searchCombinedSlang(sinhalaSource, { limit: 3 }).catch(() => [])
      : [];
    const glossary = extractGlossaryHints(sinhalaSource);
    const category: PhraseCategory | null =
      phraseMatch?.entry.category ??
      slangFtsHits[0]?.entry.category ??
      glossary.inferredCategory ??
      noteCategory;

    let englishBody: string;
    let isUncertain: boolean;
    let uncertaintyNote: string | undefined;

    if (exactMatch) {
      englishBody = exactMatch.entry.english;
      if (glossary.matches.length > 0) {
        const numberHints = glossary.matches
          .filter((m) => m.category === "numbers")
          .map((m) => m.english);
        if (
          numberHints.length > 0 &&
          !numberHints.every((n) => englishBody.toLowerCase().includes(n.toLowerCase()))
        ) {
          englishBody = `${englishBody} (${numberHints.join(" ")})`;
        }
      }
      isUncertain = false;
      const sourceLabel =
        exactMatch.provenance.source === "user-slang"
          ? "User slang"
          : exactMatch.provenance.source === "colombo-slang"
            ? "Colombo slang"
            : "Offline phrasebook";
      const registerPart = `register: ${exactMatch.provenance.register}`;
      uncertaintyNote = `${sourceLabel} · ${registerPart} · Singlish: ${singlish}`;
    } else if (phraseMatch && phraseMatch.score >= 0.78) {
      englishBody = phraseMatch.entry.english;
      if (glossary.matches.length > 0) {
        const numberHints = glossary.matches
          .filter((m) => m.category === "numbers")
          .map((m) => m.english);
        if (
          numberHints.length > 0 &&
          !numberHints.every((n) => englishBody.toLowerCase().includes(n.toLowerCase()))
        ) {
          englishBody = `${englishBody} (${numberHints.join(" ")})`;
        }
      }
      isUncertain = true;
      uncertaintyNote = `Offline phrasebook match · Singlish: ${singlish}`;
    } else if (!containsSinhalaScript(sinhalaSource) && slangFtsHits.length === 0) {
      // Already English / Singlish text
      englishBody = sinhalaSource;
      isUncertain = false;
      uncertaintyNote = "Offline mode (no Sinhala script detected).";
    } else {
      const hintParts = glossary.matches.map((m) => m.english);
      for (const hit of slangFtsHits) {
        hintParts.push(`${hit.entry.singlish} (${hit.entry.english}, ${hit.entry.register})`);
      }
      const hintLine =
        hintParts.length > 0 ? `Keywords: ${hintParts.join(", ")}` : null;
      const phraseHint = phraseMatch
        ? `Closest phrase: ${phraseMatch.entry.english}`
        : null;

      englishBody = [
        `Singlish: ${singlish}`,
        phraseHint,
        hintLine
      ]
        .filter(Boolean)
        .join("\n");
      isUncertain = true;
      uncertaintyNote =
        "Offline Singlish fallback — load an offline translation model in Settings or reconnect for full English translation.";
    }

    const finalEnglish =
      parsed.englishLines.length > 0
        ? `Sinhala: ${englishBody}\nEnglish: ${parsed.englishLines.join(" ")}`
        : englishBody;

    const validated = TranslateAndSuggestResponseSchema.parse({
      englishText: finalEnglish,
      isUncertain,
      uncertaintyNote,
      suggestedReplies: getOfflineSuggestedReplies(category, req.conversationNote)
    });

    return {
      ...validated,
      translationEngine: "offline-rules",
      singlishText: singlish,
      ...(exactMatch ? { matchProvenance: exactMatch.provenance } : {})
    };
  }

  async toSinhala(
    input: z.infer<typeof ToSinhalaRequestSchema>
  ): Promise<OfflineToSinhalaResult> {
    const req = ToSinhalaRequestSchema.parse(input);

    // Layer 2: Pluggable on-device neural translation model (NLLB-200 / GGUF / LiteRT-LM)
    if (this.modelTranslator) {
      try {
        if (await this.modelTranslator.isReady()) {
          const modelOut = await this.modelTranslator.translateEnToSi(
            req.englishText,
            req.register,
            {
              conversationNote: req.conversationNote,
              history: req.history.slice(-2)
            }
          );
          const singlishText =
            transliterateSinhalaToSinglish(modelOut.sinhalaText) ||
            modelOut.sinhalaText;
          const validated = ToSinhalaResponseSchema.parse({
            sinhalaText: modelOut.sinhalaText,
            singlishText,
            register: req.register
          });
          return {
            ...validated,
            translationEngine: "offline-model"
          };
        }
      } catch (err) {
        console.warn(
          `[OfflineTranslationPipeline] Layer-2 translateEnToSi failed, falling back to Layer-1 phrasebook: ${
            err instanceof Error ? err.message : String(err)
          }`,
          err
        );
      }
    }

    // Layer 1: Exact phrasebook/slang match first, then bi-directional phrasebook match
    const exactMatch = matchExactPhraseOrSlang(req.englishText);
    const match = exactMatch ?? matchEnglishPhrase(req.englishText);
    if (match) {
      const validated = ToSinhalaResponseSchema.parse({
        sinhalaText: match.entry.sinhala,
        singlishText: match.entry.singlish,
        register: req.register
      });
      return {
        ...validated,
        translationEngine: "offline-rules"
      };
    }

    throw new Error(
      "That custom English phrase is not in the offline phrasebook. Pick a starter card, load an offline translation model in Settings, or reconnect."
    );
  }
}
