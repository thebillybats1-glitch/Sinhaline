import type { HistoryTurn, ReplyRegister, UserSlangEntry } from "../../../shared/types.js";
import {
  OFFLINE_PHRASEBOOK,
  normalizeLookupText,
  type OfflinePhraseEntry,
  type PhraseCategory
} from "./offline-phrasebook.js";
import {
  containsSinhalaScript,
  transliterateSinhalaToSinglish
} from "./sinhala-transliterate.js";

export interface ColomboSlangEntry {
  id: string;
  sinhala: string;
  singlish: string;
  singlishVariants: readonly string[];
  sinhalaAliases?: readonly string[];
  english: string;
  englishAliases?: readonly string[];
  register: ReplyRegister;
  context: string;
  category?: PhraseCategory;
}

export interface PhraseMatchProvenance {
  source: "phrasebook" | "colombo-slang" | "user-slang";
  entryId: string;
  register: ReplyRegister | "neutral";
  context?: string;
  matchedField:
    | "sinhala"
    | "sinhalaAlias"
    | "singlish"
    | "singlishVariant"
    | "english"
    | "englishAlias";
}

export interface ExactPhraseMatchResult {
  entry: OfflinePhraseEntry;
  score: 1;
  exact: true;
  provenance: PhraseMatchProvenance;
  slangEntry?: ColomboSlangEntry;
}

export interface ColomboSlangFtsResult {
  entry: ColomboSlangEntry;
  score: number;
  matchedTokens: string[];
  backend: "sqlite-fts5" | "bm25-memory";
}

export interface ColomboSlangFtsRetriever {
  readonly backend: "sqlite-fts5" | "bm25-memory";
  search(
    query: string,
    opts?: { limit?: number; register?: ReplyRegister }
  ): Promise<ColomboSlangFtsResult[]>;
  close(): void;
}

export const COLOMBO_SLANG_CORPUS: readonly ColomboSlangEntry[] = [
  {
    id: "cmb_machan",
    sinhala: "මචං",
    singlish: "machan",
    singlishVariants: ["machang", "mchn", "macho"],
    sinhalaAliases: ["මචන්"],
    english: "bro / buddy / mate",
    englishAliases: ["bro", "buddy", "dude", "mate"],
    register: "casual",
    context: "Everyday friendly address between peers or friends in Colombo.",
    category: "general"
  },
  {
    id: "cmb_ela",
    sinhala: "එළ",
    singlish: "ela",
    singlishVariants: ["ela kiri", "elakiri", "elaz", "ela machan"],
    sinhalaAliases: ["එළකිරි", "එළ කිරි"],
    english: "awesome / cool / great",
    englishAliases: ["awesome", "cool", "great", "solid"],
    register: "casual",
    context: "Colombo approval or excitement ('ela kiri' means extra awesome).",
    category: "general"
  },
  {
    id: "cmb_patta",
    sinhala: "පට්ට",
    singlish: "patta",
    singlishVariants: ["patta scene", "patta wadak", "patta gemak"],
    sinhalaAliases: ["පට්ටයි"],
    english: "intense / epic / really good",
    englishAliases: ["epic", "intense", "wild", "super good"],
    register: "casual",
    context: "Colombo intensifier used before adjectives or events (e.g. patta traffic).",
    category: "general"
  },
  {
    id: "cmb_awlak_na",
    sinhala: "අවුලක් නෑ",
    singlish: "awlak na",
    singlishVariants: ["aulak na", "awulak nae", "aulak nae", "awlak ne", "aulak ne"],
    sinhalaAliases: ["අවුලක් නැහැ", "අවුලක් නෙ"],
    english: "no problem / no worries",
    englishAliases: ["no problem", "no worries", "all good", "it's fine"],
    register: "casual",
    context: "Reassuring someone there is no issue, delay, or trouble.",
    category: "general"
  },
  {
    id: "cmb_scene_eka",
    sinhala: "සීන් එක",
    singlish: "scene eka",
    singlishVariants: ["seen eka", "scene eka mokakda", "mokakda scene eka"],
    sinhalaAliases: ["මොකක්ද සීන් එක", "සීන් එක මොකක්ද"],
    english: "the situation / what's going on",
    englishAliases: ["what's the scene", "what's going on", "the situation", "what happened"],
    register: "casual",
    context: "Colombo Singlish for situation, plan, or 'what is happening?'.",
    category: "general"
  },
  {
    id: "cmb_sirawata",
    sinhala: "සිරාවට",
    singlish: "sirawata",
    singlishVariants: ["siraawatama", "siraawata", "sira da", "sirada"],
    sinhalaAliases: ["සිරාවටම", "සිරාද"],
    english: "seriously / for real?",
    englishAliases: ["seriously", "for real", "really"],
    register: "casual",
    context: "Checking if a statement or story is genuine or exaggerated.",
    category: "general"
  },
  {
    id: "cmb_kammali",
    sinhala: "කම්මැලි",
    singlish: "kammali",
    singlishVariants: ["kammaliyi", "kammali kamak", "kammali na"],
    sinhalaAliases: ["කම්මැලියි"],
    english: "lazy / bored / feeling unmotivated",
    englishAliases: ["lazy", "bored", "don't feel like it"],
    register: "casual",
    context: "Describing low energy, boredom, or reluctance to head out in Colombo heat/traffic.",
    category: "general"
  },
  {
    id: "cmb_set_wemu",
    sinhala: "සෙට් වෙමු",
    singlish: "set wemu",
    singlishVariants: ["set wenna", "set wemu machan", "api set wemu"],
    sinhalaAliases: ["සෙට් වෙන්න", "අපි සෙට් වෙමු"],
    english: "let's meet up / hang out",
    englishAliases: ["let's hang out", "let's meet up", "meet up"],
    register: "casual",
    context: "Colombo invitation to meet for coffee, drinks, or catching up.",
    category: "general"
  },
  {
    id: "cmb_danma",
    sinhala: "දැන්ම",
    singlish: "danma",
    singlishVariants: ["danmama", "danma yamu", "danma enna"],
    sinhalaAliases: ["දැන්මම", "දැන්ම යමු"],
    english: "right now / immediately",
    englishAliases: ["right now", "immediately", "at once"],
    register: "casual",
    context: "Asking to leave, act, or come immediately rather than later.",
    category: "tuktuk"
  },
  {
    id: "cmb_podi_welawak",
    sinhala: "පොඩි වෙලාවක්",
    singlish: "podi welawak",
    singlishVariants: ["podi time ekak", "podi wadak", "podi scene ekak"],
    sinhalaAliases: ["පොඩි වැඩක්", "පොඩි සීන් එකක්"],
    english: "a little while / a quick thing",
    englishAliases: ["a little while", "quick thing", "short while"],
    register: "casual",
    context: "Used when something takes a brief moment or is a minor matter.",
    category: "general"
  },
  {
    id: "cmb_balamu",
    sinhala: "බලමු",
    singlish: "balamu",
    singlishVariants: ["balannam", "balamu machan", "poddak balamu"],
    sinhalaAliases: ["පොඩ්ඩක් බලමු", "බලන්නම්"],
    english: "let's see / we'll check",
    englishAliases: ["let's see", "we'll see", "check it out"],
    register: "casual",
    context: "Non-committal or exploratory reply when making plans or negotiating.",
    category: "shop"
  },
  {
    id: "cmb_maru",
    sinhala: "මරු",
    singlish: "maru",
    singlishVariants: ["marune", "maru wade", "maru machan"],
    sinhalaAliases: ["මරුනේ", "මරු වැඩේ"],
    english: "wicked / awesome / crazy good",
    englishAliases: ["awesome", "wicked", "cool"],
    register: "casual",
    context: "Colombo slang praising something cool, surprising, or fun.",
    category: "general"
  },
  {
    id: "cmb_gindara",
    sinhala: "ගින්දර",
    singlish: "gindara",
    singlishVariants: ["gindara wage", "gindara machan"],
    sinhalaAliases: ["ගින්දර වගේ"],
    english: "fire / top-notch / fiery",
    englishAliases: ["fire", "top notch", "amazing"],
    register: "casual",
    context: "Colombo slang for top-tier quality or spicy/energetic vibe.",
    category: "cafe"
  },
  {
    id: "cmb_aiyo",
    sinhala: "අයියෝ",
    singlish: "aiyo",
    singlishVariants: ["aiyoo", "aiyo machan", "ayyo"],
    sinhalaAliases: ["අයියෝ මචං"],
    english: "oh no / alas / what a pity",
    englishAliases: ["oh no", "what a pity", "alas"],
    register: "casual",
    context: "Universal Sri Lankan exclamation of dismay, sympathy, or mild frustration.",
    category: "general"
  },
  {
    id: "cmb_mokatada",
    sinhala: "මොකටද",
    singlish: "mokatada",
    singlishVariants: ["mokata", "mokatada eka"],
    sinhalaAliases: ["මොකට"],
    english: "what for / why bother?",
    englishAliases: ["what for", "why for", "why bother"],
    register: "casual",
    context: "Casual question asking the purpose or reason behind something.",
    category: "general"
  },
  {
    id: "cmb_kawadda",
    sinhala: "කවද්ද",
    singlish: "kawadda",
    singlishVariants: ["kawadada", "kawadda enne", "kawadda yanne"],
    sinhalaAliases: ["කවදද"],
    english: "when (is it happening)?",
    englishAliases: ["when", "what day"],
    register: "casual",
    context: "Colloquial question asking when an event, trip, or meetup happens.",
    category: "general"
  },
  {
    id: "cmb_hithaganna_ba",
    sinhala: "හිතාගන්න බෑ",
    singlish: "hithaganna ba",
    singlishVariants: ["hithaganna bae", "hitaganna ba", "hitaganna bae"],
    sinhalaAliases: ["හිතාගන්න බැහැ"],
    english: "hard to believe / can't imagine",
    englishAliases: ["can't believe it", "hard to believe", "unbelievable"],
    register: "casual",
    context: "Expressing disbelief or surprise at news or a price.",
    category: "general"
  },
  {
    id: "cmb_pissu",
    sinhala: "පිස්සු",
    singlish: "pissu",
    singlishVariants: ["pissuda", "pissu hadenawa", "pissu wikara"],
    sinhalaAliases: ["පිස්සුද", "පිස්සු හැදෙනවා"],
    english: "crazy / wild / are you kidding?",
    englishAliases: ["crazy", "wild", "are you kidding"],
    register: "casual",
    context: "Colloquial exclamation for something wild, absurd, or surprising.",
    category: "general"
  },
  {
    id: "cmb_ganan_ganna_epa",
    sinhala: "ගණන් ගන්න එපා",
    singlish: "ganan ganna epa",
    singlishVariants: ["ganan ganna epaa", "ganan gannepa"],
    sinhalaAliases: ["ගණන් ගන්නෙපා"],
    english: "don't mind it / pay no attention",
    englishAliases: ["don't mind", "ignore it", "pay no attention"],
    register: "casual",
    context: "Telling someone not to take a remark or minor annoyance to heart.",
    category: "general"
  },
  {
    id: "cmb_adu_ganata",
    sinhala: "අඩු ගාණට",
    singlish: "adu ganata",
    singlishVariants: ["adu gaanata", "adu ganakata"],
    sinhalaAliases: ["අඩු ගානට"],
    english: "for a low price / cheap deal",
    englishAliases: ["cheap", "low price", "good deal"],
    register: "casual",
    context: "Negotiating or referring to a bargain price in Pettah, Fort, or tuk-tuks.",
    category: "shop"
  }
];

function slangToPhraseEntry(slang: ColomboSlangEntry): OfflinePhraseEntry {
  return {
    id: slang.id,
    category: slang.category ?? "general",
    sinhala: slang.sinhala,
    singlish: slang.singlish,
    english: slang.english,
    register: slang.register,
    sinhalaAliases: slang.sinhalaAliases,
    englishAliases: slang.englishAliases
  };
}

interface NormalizedLookupPair {
  primary: string;
  transliterated: string | null;
}

function buildNormalizedVariants(raw: string): NormalizedLookupPair {
  const primary = normalizeLookupText(raw);
  if (!primary) {
    return { primary: "", transliterated: null };
  }
  if (containsSinhalaScript(raw)) {
    const trans = normalizeLookupText(transliterateSinhalaToSinglish(raw));
    return {
      primary,
      transliterated: trans && trans !== primary ? trans : null
    };
  }
  return { primary, transliterated: null };
}

function matchesNormalized(
  query: NormalizedLookupPair,
  candidateRaw: string | undefined
): boolean {
  if (!candidateRaw) return false;
  const candNorm = normalizeLookupText(candidateRaw);
  if (!candNorm) return false;
  if (query.primary === candNorm) return true;
  if (query.transliterated && query.transliterated === candNorm) return true;
  return false;
}

/**
 * Performs normalized exact matching against `OFFLINE_PHRASEBOOK` entries and aliases,
 * returning match provenance and register with priority over fuzzy matching.
 */
export function matchExactPhrasebook(query: string): ExactPhraseMatchResult | null {
  const normQuery = buildNormalizedVariants(query);
  if (!normQuery.primary) return null;

  for (const entry of OFFLINE_PHRASEBOOK) {
    if (matchesNormalized(normQuery, entry.sinhala)) {
      return {
        entry,
        score: 1,
        exact: true,
        provenance: {
          source: "phrasebook",
          entryId: entry.id,
          register: entry.register ?? "neutral",
          matchedField: "sinhala"
        }
      };
    }
    if (entry.sinhalaAliases?.some((alias) => matchesNormalized(normQuery, alias))) {
      return {
        entry,
        score: 1,
        exact: true,
        provenance: {
          source: "phrasebook",
          entryId: entry.id,
          register: entry.register ?? "neutral",
          matchedField: "sinhalaAlias"
        }
      };
    }
    if (matchesNormalized(normQuery, entry.singlish)) {
      return {
        entry,
        score: 1,
        exact: true,
        provenance: {
          source: "phrasebook",
          entryId: entry.id,
          register: entry.register ?? "neutral",
          matchedField: "singlish"
        }
      };
    }
    if (matchesNormalized(normQuery, entry.english)) {
      return {
        entry,
        score: 1,
        exact: true,
        provenance: {
          source: "phrasebook",
          entryId: entry.id,
          register: entry.register ?? "neutral",
          matchedField: "english"
        }
      };
    }
    if (entry.englishAliases?.some((alias) => matchesNormalized(normQuery, alias))) {
      return {
        entry,
        score: 1,
        exact: true,
        provenance: {
          source: "phrasebook",
          entryId: entry.id,
          register: entry.register ?? "neutral",
          matchedField: "englishAlias"
        }
      };
    }
  }

  return null;
}

/**
 * Performs normalized exact matching against the Colombo slang corpus (Sinhala script,
 * Singlish primary & variants, and English meanings/aliases), returning provenance & register.
 */
export function matchExactColomboSlang(query: string): ExactPhraseMatchResult | null {
  const normQuery = buildNormalizedVariants(query);
  if (!normQuery.primary) return null;

  for (const slang of COLOMBO_SLANG_CORPUS) {
    if (matchesNormalized(normQuery, slang.sinhala)) {
      return {
        entry: slangToPhraseEntry(slang),
        score: 1,
        exact: true,
        slangEntry: slang,
        provenance: {
          source: "colombo-slang",
          entryId: slang.id,
          register: slang.register,
          context: slang.context,
          matchedField: "sinhala"
        }
      };
    }
    if (slang.sinhalaAliases?.some((alias) => matchesNormalized(normQuery, alias))) {
      return {
        entry: slangToPhraseEntry(slang),
        score: 1,
        exact: true,
        slangEntry: slang,
        provenance: {
          source: "colombo-slang",
          entryId: slang.id,
          register: slang.register,
          context: slang.context,
          matchedField: "sinhalaAlias"
        }
      };
    }
    if (matchesNormalized(normQuery, slang.singlish)) {
      return {
        entry: slangToPhraseEntry(slang),
        score: 1,
        exact: true,
        slangEntry: slang,
        provenance: {
          source: "colombo-slang",
          entryId: slang.id,
          register: slang.register,
          context: slang.context,
          matchedField: "singlish"
        }
      };
    }
    if (slang.singlishVariants.some((variant) => matchesNormalized(normQuery, variant))) {
      return {
        entry: slangToPhraseEntry(slang),
        score: 1,
        exact: true,
        slangEntry: slang,
        provenance: {
          source: "colombo-slang",
          entryId: slang.id,
          register: slang.register,
          context: slang.context,
          matchedField: "singlishVariant"
        }
      };
    }
    if (matchesNormalized(normQuery, slang.english)) {
      return {
        entry: slangToPhraseEntry(slang),
        score: 1,
        exact: true,
        slangEntry: slang,
        provenance: {
          source: "colombo-slang",
          entryId: slang.id,
          register: slang.register,
          context: slang.context,
          matchedField: "english"
        }
      };
    }
    if (slang.englishAliases?.some((alias) => matchesNormalized(normQuery, alias))) {
      return {
        entry: slangToPhraseEntry(slang),
        score: 1,
        exact: true,
        slangEntry: slang,
        provenance: {
          source: "colombo-slang",
          entryId: slang.id,
          register: slang.register,
          context: slang.context,
          matchedField: "englishAlias"
        }
      };
    }
  }

  return null;
}

/**
 * Checks exact normalized match across user-defined slang first, phrasebook second,
 * and built-in Colombo slang third, returning full provenance and register so callers
 * prioritize user corrections and exact matches over fuzzy matches.
 */
export function matchExactPhraseOrSlang(query: string): ExactPhraseMatchResult | null {
  return (
    matchExactUserSlang(query) ??
    matchExactPhrasebook(query) ??
    matchExactColomboSlang(query)
  );
}

function extractSearchTokens(query: string): string[] {
  const norm = normalizeLookupText(query);
  if (!norm) return [];
  const baseTokens = norm.split(" ").filter(Boolean);
  const expanded = new Set<string>(baseTokens);
  if (containsSinhalaScript(query)) {
    const translit = normalizeLookupText(transliterateSinhalaToSinglish(query));
    for (const tok of translit.split(" ").filter(Boolean)) {
      expanded.add(tok);
    }
  }
  return Array.from(expanded);
}

function buildEntryCorpusText(entry: ColomboSlangEntry): string {
  return [
    entry.sinhala,
    ...(entry.sinhalaAliases ?? []),
    entry.singlish,
    ...entry.singlishVariants,
    entry.english,
    ...(entry.englishAliases ?? []),
    entry.context,
    entry.register
  ]
    .map((part) => normalizeLookupText(part))
    .filter(Boolean)
    .join(" ");
}

class InMemoryBm25FtsRetriever implements ColomboSlangFtsRetriever {
  readonly backend = "bm25-memory" as const;
  private readonly entries: readonly ColomboSlangEntry[];
  private readonly docTokens: readonly string[][];
  private readonly docFreq: ReadonlyMap<string, number>;
  private readonly avgDocLen: number;

  constructor(entries: readonly ColomboSlangEntry[]) {
    this.entries = entries;
    const df = new Map<string, number>();
    let totalLen = 0;

    this.docTokens = entries.map((entry) => {
      const text = buildEntryCorpusText(entry);
      const tokens = text.split(" ").filter(Boolean);
      totalLen += tokens.length;
      const unique = new Set(tokens);
      for (const tok of unique) {
        df.set(tok, (df.get(tok) ?? 0) + 1);
      }
      return tokens;
    });

    this.docFreq = df;
    this.avgDocLen = entries.length > 0 ? totalLen / entries.length : 1;
  }

  async search(
    query: string,
    opts: { limit?: number; register?: ReplyRegister } = {}
  ): Promise<ColomboSlangFtsResult[]> {
    const limit = Math.max(1, opts.limit ?? 5);
    const qTokens = extractSearchTokens(query);
    if (qTokens.length === 0) return [];

    const k1 = 1.2;
    const b = 0.75;
    const nDocs = Math.max(1, this.entries.length);
    const normQuery = normalizeLookupText(query);
    const results: ColomboSlangFtsResult[] = [];

    for (let i = 0; i < this.entries.length; i++) {
      const entry = this.entries[i]!;
      if (opts.register && entry.register !== opts.register) {
        continue;
      }
      const tokens = this.docTokens[i] ?? [];
      const docLen = Math.max(1, tokens.length);
      const tfMap = new Map<string, number>();
      for (const t of tokens) {
        tfMap.set(t, (tfMap.get(t) ?? 0) + 1);
      }

      let score = 0;
      const matchedTokens: string[] = [];
      for (const qt of qTokens) {
        const tf = tfMap.get(qt) ?? 0;
        if (tf > 0) {
          matchedTokens.push(qt);
          const df = this.docFreq.get(qt) ?? 0;
          const idf = Math.log(1 + (nDocs - df + 0.5) / (df + 0.5));
          const tfNorm = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (docLen / this.avgDocLen)));
          score += idf * tfNorm;
        } else {
          const partialMatch = tokens.some((dt) => dt.includes(qt) || qt.includes(dt));
          if (partialMatch && qt.length >= 2) {
            matchedTokens.push(qt);
            score += 0.25;
          }
        }
      }

      if (score > 0) {
        const corpusText = buildEntryCorpusText(entry);
        if (normQuery.length >= 3 && corpusText.includes(normQuery)) {
          score += 1.5;
        }
        results.push({
          entry,
          score,
          matchedTokens,
          backend: this.backend
        });
      }
    }

    results.sort((a, b) => b.score - a.score || a.entry.id.localeCompare(b.entry.id));
    return results.slice(0, limit);
  }

  close(): void {
    // No external DB handle to release
  }
}

interface SqliteStatementLike {
  all(...params: unknown[]): Array<Record<string, unknown>>;
}

interface SqliteDatabaseLike {
  exec(sql: string): void;
  prepare(sql: string): SqliteStatementLike;
  close(): void;
}

class NodeSqliteFts5Retriever implements ColomboSlangFtsRetriever {
  readonly backend = "sqlite-fts5" as const;
  private db: SqliteDatabaseLike | null;
  private readonly byId: ReadonlyMap<string, ColomboSlangEntry>;
  private readonly fallback: InMemoryBm25FtsRetriever;
  private closed = false;

  constructor(
    db: SqliteDatabaseLike,
    entries: readonly ColomboSlangEntry[],
    byId: ReadonlyMap<string, ColomboSlangEntry>
  ) {
    this.db = db;
    this.byId = byId;
    this.fallback = new InMemoryBm25FtsRetriever(entries);
  }

  async search(
    query: string,
    opts: { limit?: number; register?: ReplyRegister } = {}
  ): Promise<ColomboSlangFtsResult[]> {
    if (this.closed || !this.db) {
      return [];
    }
    const limit = Math.max(1, opts.limit ?? 5);
    const qTokens = extractSearchTokens(query);
    if (qTokens.length === 0) return [];

    const ftsQuery = qTokens
      .map((tok) => `"${tok.replace(/"/g, '""')}"`)
      .join(" OR ");

    try {
      const rows = this.db
        .prepare(
          `SELECT entry_id, bm25(colombo_slang_fts) AS rank
           FROM colombo_slang_fts
           WHERE colombo_slang_fts MATCH ?
           ORDER BY rank ASC
           LIMIT ?`
        )
        .all(ftsQuery, limit * 2);

      const mapped: ColomboSlangFtsResult[] = [];
      for (const row of rows) {
        const entryId = typeof row.entry_id === "string" ? row.entry_id : "";
        const entry = this.byId.get(entryId);
        if (!entry) continue;
        if (opts.register && entry.register !== opts.register) continue;

        const rawRank = typeof row.rank === "number" ? row.rank : 0;
        const score = Number((1 / (1 + Math.max(0, rawRank))).toFixed(6));
        const corpus = buildEntryCorpusText(entry);
        const matchedTokens = qTokens.filter((t) => corpus.includes(t));

        mapped.push({
          entry,
          score: score > 0 ? score : 0.1,
          matchedTokens,
          backend: this.backend
        });
      }

      if (mapped.length > 0) {
        return mapped.slice(0, limit);
      }
      return this.fallback.search(query, opts);
    } catch {
      return this.fallback.search(query, opts);
    }
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.db?.close();
    } catch {
      // ignore close errors
    } finally {
      this.db = null;
    }
  }
}

async function tryCreateNodeSqliteFts5Retriever(
  entries: readonly ColomboSlangEntry[]
): Promise<ColomboSlangFtsRetriever | null> {
  const isNodeRuntime =
    typeof process !== "undefined" &&
    typeof process.versions?.node === "string" &&
    process.versions.node.length > 0;
  if (!isNodeRuntime) {
    return null;
  }

  try {
    const modName = "node:sqlite";
    const mod = (await import(/* @vite-ignore */ modName)) as {
      DatabaseSync?: new (location: string) => SqliteDatabaseLike;
    };
    if (typeof mod.DatabaseSync !== "function") {
      return null;
    }

    const db = new mod.DatabaseSync(":memory:");
    db.exec(
      `CREATE VIRTUAL TABLE colombo_slang_fts USING fts5(
        entry_id UNINDEXED,
        sinhala,
        singlish,
        variants,
        english,
        context,
        register,
        tokenize = 'unicode61'
      );`
    );

    const byId = new Map<string, ColomboSlangEntry>();
    for (const entry of entries) {
      byId.set(entry.id, entry);
      const variants = [
        ...(entry.sinhalaAliases ?? []),
        ...entry.singlishVariants,
        ...(entry.englishAliases ?? [])
      ].join(" ");
      const sql = `INSERT INTO colombo_slang_fts (entry_id, sinhala, singlish, variants, english, context, register) VALUES (${[
        entry.id,
        entry.sinhala,
        entry.singlish,
        variants,
        entry.english,
        entry.context,
        entry.register
      ]
        .map((v) => `'${String(v).replace(/'/g, "''")}'`)
        .join(", ")});`;
      db.exec(sql);
    }

    return new NodeSqliteFts5Retriever(db, entries, byId);
  } catch {
    return null;
  }
}

/**
 * Creates an FTS5-backed Colombo slang retriever using `node:sqlite` (`USING fts5`)
 * in supported Node environments with a deterministic BM25-style in-memory FTS5 fallback.
 */
export async function createColomboSlangRetriever(
  entries: readonly ColomboSlangEntry[] = COLOMBO_SLANG_CORPUS
): Promise<ColomboSlangFtsRetriever> {
  const sqliteRetriever = await tryCreateNodeSqliteFts5Retriever(entries);
  return sqliteRetriever ?? new InMemoryBm25FtsRetriever(entries);
}

let sharedRetrieverPromise: Promise<ColomboSlangFtsRetriever> | null = null;

async function getSharedRetriever(): Promise<ColomboSlangFtsRetriever> {
  if (!sharedRetrieverPromise) {
    sharedRetrieverPromise = createColomboSlangRetriever(COLOMBO_SLANG_CORPUS);
  }
  return sharedRetrieverPromise;
}

/**
 * Searches the Colombo slang corpus via FTS5 (or BM25 fallback in browser/non-SQLite runtimes).
 */
export async function searchColomboSlangFts(
  query: string,
  opts?: { limit?: number; register?: ReplyRegister }
): Promise<ColomboSlangFtsResult[]> {
  const retriever = await getSharedRetriever();
  return retriever.search(query, opts);
}

// ---------------------------------------------------------------------------
// User Slang Memory (in-memory mirror synced with Android SQLite `user_slang_fts`)
// ---------------------------------------------------------------------------

const userSlangMemory = new Map<string, UserSlangEntry>();

function userSlangToColomboEntry(entry: UserSlangEntry): ColomboSlangEntry {
  const variants = entry.variants
    .split(/[\s,]+/)
    .map((v) => v.trim())
    .filter(Boolean);
  return {
    id: entry.id,
    sinhala: entry.sinhala,
    singlish: entry.singlish,
    singlishVariants: variants,
    english: entry.english,
    register: entry.register,
    context: entry.context || "User-defined slang correction",
    category: "general"
  };
}

export function upsertUserSlangEntry(
  input: Omit<UserSlangEntry, "id" | "source" | "updatedAt"> & {
    id?: string;
    updatedAt?: number;
  }
): UserSlangEntry {
  const id =
    input.id?.trim() ||
    `usr_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const entry: UserSlangEntry = {
    id,
    sinhala: input.sinhala.trim(),
    singlish: input.singlish.trim(),
    variants: input.variants.trim(),
    english: input.english.trim(),
    register: input.register ?? "casual",
    context: input.context.trim(),
    source: "user-slang",
    score: 1.5,
    updatedAt: input.updatedAt ?? Date.now()
  };
  userSlangMemory.set(id, entry);
  return entry;
}

export function deleteUserSlangEntry(id: string): boolean {
  return userSlangMemory.delete(id.trim());
}

export function listUserSlangEntries(limit = 200): UserSlangEntry[] {
  return Array.from(userSlangMemory.values())
    .sort((a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0))
    .slice(0, Math.max(1, limit));
}

export function clearUserSlangEntries(): void {
  userSlangMemory.clear();
}

export function hydrateUserSlangEntries(entries: readonly UserSlangEntry[]): void {
  userSlangMemory.clear();
  for (const entry of entries) {
    if (entry.id) {
      userSlangMemory.set(entry.id, { ...entry, source: "user-slang" });
    }
  }
}

export function matchExactUserSlang(query: string): ExactPhraseMatchResult | null {
  if (userSlangMemory.size === 0) return null;
  const normQuery = buildNormalizedVariants(query);
  if (!normQuery.primary) return null;

  for (const userEntry of listUserSlangEntries(500)) {
    const asColombo = userSlangToColomboEntry(userEntry);
    const matchedField: PhraseMatchProvenance["matchedField"] | null =
      matchesNormalized(normQuery, userEntry.sinhala)
        ? "sinhala"
        : matchesNormalized(normQuery, userEntry.singlish)
          ? "singlish"
          : asColombo.singlishVariants.some((v) => matchesNormalized(normQuery, v))
            ? "singlishVariant"
            : matchesNormalized(normQuery, userEntry.english)
              ? "english"
              : null;

    if (matchedField) {
      return {
        entry: slangToPhraseEntry(asColombo),
        score: 1,
        exact: true,
        slangEntry: asColombo,
        provenance: {
          source: "user-slang",
          entryId: userEntry.id,
          register: userEntry.register,
          context: userEntry.context || undefined,
          matchedField
        }
      };
    }
  }
  return null;
}

export async function searchUserSlangEntries(
  query: string,
  opts: { limit?: number; register?: ReplyRegister } = {}
): Promise<ColomboSlangFtsResult[]> {
  const entries = listUserSlangEntries(500).map(userSlangToColomboEntry);
  if (entries.length === 0) return [];
  const retriever = new InMemoryBm25FtsRetriever(entries);
  const hits = await retriever.search(query, opts);
  return hits.map((h) => ({ ...h, score: h.score + 1.0 }));
}

export interface CombinedSlangHit {
  entry: ColomboSlangEntry;
  source: "user-slang" | "colombo-slang";
  score: number;
}

/**
 * Searches user-defined slang memory FIRST and merges non-duplicate hits from
 * the built-in Colombo slang FTS5 corpus.
 */
export async function searchCombinedSlang(
  query: string,
  opts: { limit?: number; register?: ReplyRegister } = {}
): Promise<CombinedSlangHit[]> {
  const limit = Math.max(1, opts.limit ?? 5);
  const [userHits, builtInHits] = await Promise.all([
    searchUserSlangEntries(query, { limit, register: opts.register }),
    searchColomboSlangFts(query, { limit, register: opts.register })
  ]);

  const merged: CombinedSlangHit[] = [];
  const seen = new Set<string>();
  const keyFor = (entry: ColomboSlangEntry): string =>
    normalizeLookupText(entry.singlish) ||
    normalizeLookupText(entry.sinhala) ||
    entry.id;

  for (const hit of userHits) {
    const key = keyFor(hit.entry);
    if (!seen.has(key)) {
      seen.add(key);
      merged.push({ entry: hit.entry, source: "user-slang", score: hit.score });
    }
  }
  for (const hit of builtInHits) {
    if (merged.length >= limit) break;
    const key = keyFor(hit.entry);
    if (!seen.has(key)) {
      seen.add(key);
      merged.push({ entry: hit.entry, source: "colombo-slang", score: hit.score });
    }
  }
  return merged.slice(0, limit);
}

/**
 * Formats prioritized user slang + built-in Colombo slang hits into a prompt block
 * for on-device LiteRT-LM translation.
 */
export async function formatCombinedSlangHintsForPrompt(
  query: string,
  limit = 4
): Promise<string> {
  const hits = await searchCombinedSlang(query, { limit });
  if (hits.length === 0) return "";
  const lines = hits.map((hit) => {
    const tag = hit.source === "user-slang" ? "[User]" : "[Colombo]";
    const term = [hit.entry.sinhala, hit.entry.singlish]
      .filter((part) => part.trim().length > 0)
      .join(" / ");
    return `- ${tag} ${term} = ${hit.entry.english} (${hit.entry.register})`;
  });
  return `Slang & User Glossary Hints:\n${lines.join("\n")}`;
}

/**
 * Formats the most recent `maxTurns` (default 2) speaker-labeled conversation turns
 * for passing into offline LiteRT-LM translation context.
 */
export function formatSpeakerContextPrompt(
  history: readonly HistoryTurn[] | undefined,
  maxTurns = 2
): string {
  if (!history || history.length === 0 || maxTurns <= 0) return "";
  const recent = history.slice(-maxTurns);
  const lines = recent
    .map((turn) => {
      const label =
        turn.speakerLabel?.trim() || (turn.speaker === "me" ? "Me" : "Speaker");
      const si = turn.sinhalaText.trim();
      const en = turn.englishText.trim();
      if (si && en) return `- ${label}: "${si}" => "${en}"`;
      if (si) return `- ${label}: "${si}"`;
      if (en) return `- ${label}: "${en}"`;
      return "";
    })
    .filter(Boolean);
  if (lines.length === 0) return "";
  return `Recent Speaker Context (last ${lines.length} turn${lines.length === 1 ? "" : "s"}):\n${lines.join("\n")}`;
}
