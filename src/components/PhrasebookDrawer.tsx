import { useEffect, useMemo, useState } from "react";
import { BookOpen, Plus, Search, Trash2, X } from "lucide-react";
import {
  COLOMBO_SLANG_CORPUS,
  type ColomboSlangEntry
} from "../../lib/llm/offline/colombo-slang";
import {
  OFFLINE_PHRASEBOOK,
  normalizeLookupText,
  type OfflinePhraseEntry,
  type PhraseCategory
} from "../../lib/llm/offline/offline-phrasebook";
import type { ReplyTone, SuggestedReply, UserSlangEntry } from "../../shared/types";

export type PhrasebookFilterCategory = "all" | Exclude<PhraseCategory, "numbers">;

export const PHRASEBOOK_CATEGORIES: readonly {
  id: PhrasebookFilterCategory;
  label: string;
}[] = [
  { id: "all", label: "All" },
  { id: "tuktuk", label: "Tuk-tuk" },
  { id: "cafe", label: "Cafe" },
  { id: "landlord", label: "Landlord" },
  { id: "shop", label: "Shop" },
  { id: "directions", label: "Directions" },
  { id: "general", label: "General" },
  { id: "emergency", label: "Emergency" }
];

const CATEGORY_LABEL_MAP: Record<PhraseCategory, string> = {
  tuktuk: "Tuk-tuk",
  cafe: "Cafe",
  landlord: "Landlord",
  shop: "Shop",
  directions: "Directions",
  general: "General",
  numbers: "Numbers",
  emergency: "Emergency"
};

function slangEntryToPhraseEntry(slang: ColomboSlangEntry): OfflinePhraseEntry {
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

export function filterPhrasebookEntries(
  entries: readonly OfflinePhraseEntry[],
  opts: {
    category?: PhrasebookFilterCategory;
    query?: string;
    includeSlang?: boolean;
  } = {}
): OfflinePhraseEntry[] {
  const category = opts.category ?? "all";
  const normQuery = normalizeLookupText(opts.query ?? "");
  const queryTokens = normQuery ? normQuery.split(" ").filter(Boolean) : [];
  const includeSlang = opts.includeSlang ?? true;

  const matchedEntries = entries.filter((entry) => {
    if (category !== "all" && entry.category !== category) {
      return false;
    }
    if (!normQuery) {
      return true;
    }

    const fields = [
      entry.english,
      entry.sinhala,
      entry.singlish,
      ...(entry.englishAliases ?? []),
      ...(entry.sinhalaAliases ?? [])
    ].map(normalizeLookupText);

    if (fields.some((field) => field.includes(normQuery))) {
      return true;
    }

    if (queryTokens.length > 1) {
      const combined = fields.join(" ");
      return queryTokens.every((token) => combined.includes(token));
    }

    return false;
  });

  if (!includeSlang || !normQuery) {
    return matchedEntries;
  }

  const seenIds = new Set(matchedEntries.map((e) => e.id));
  const slangMatches = COLOMBO_SLANG_CORPUS.filter((slang) => {
    const slangCategory = slang.category ?? "general";
    if (category !== "all" && slangCategory !== category) {
      return false;
    }
    if (seenIds.has(slang.id)) {
      return false;
    }
    const fields = [
      slang.english,
      slang.sinhala,
      slang.singlish,
      slang.context,
      ...slang.singlishVariants,
      ...(slang.sinhalaAliases ?? []),
      ...(slang.englishAliases ?? [])
    ].map(normalizeLookupText);

    if (fields.some((field) => field.includes(normQuery))) {
      return true;
    }
    if (queryTokens.length > 1) {
      const combined = fields.join(" ");
      return queryTokens.every((token) => combined.includes(token));
    }
    return false;
  }).map(slangEntryToPhraseEntry);

  return [...matchedEntries, ...slangMatches];
}

export function phraseEntryToSuggestedReply(
  entry: OfflinePhraseEntry
): SuggestedReply {
  const tone: ReplyTone = entry.register === "casual" ? "casual" : "polite";
  return {
    english: entry.english,
    sinhala: entry.sinhala,
    singlish: entry.singlish,
    tone
  };
}

export interface PhrasebookDrawerProps {
  open?: boolean;
  initialCategory?: PhrasebookFilterCategory;
  showSinglish?: boolean;
  onClose: () => void;
  onSelectPhrase: (reply: SuggestedReply) => void;
  userSlangEntries?: readonly UserSlangEntry[];
  onAddUserSlang?: (entry: {
    sinhala: string;
    singlish: string;
    english: string;
  }) => Promise<void> | void;
  onDeleteUserSlang?: (id: string) => Promise<void> | void;
}

export function PhrasebookDrawer({
  open = true,
  initialCategory = "all",
  showSinglish = true,
  onClose,
  onSelectPhrase,
  userSlangEntries = [],
  onAddUserSlang,
  onDeleteUserSlang
}: PhrasebookDrawerProps) {
  const [selectedCategory, setSelectedCategory] =
    useState<PhrasebookFilterCategory>(initialCategory);
  const [searchQuery, setSearchQuery] = useState("");
  const [showAddSlang, setShowAddSlang] = useState(false);
  const [newSinglish, setNewSinglish] = useState("");
  const [newSinhala, setNewSinhala] = useState("");
  const [newEnglish, setNewEnglish] = useState("");

  useEffect(() => {
    setSelectedCategory(initialCategory);
  }, [initialCategory]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const filteredEntries = useMemo(
    () =>
      filterPhrasebookEntries(OFFLINE_PHRASEBOOK, {
        category: selectedCategory,
        query: searchQuery
      }),
    [selectedCategory, searchQuery]
  );

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-40 flex items-end justify-center bg-[var(--backdrop)] p-0 sm:items-center sm:p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Offline Phrasebook"
        className="flex max-h-[88vh] w-full max-w-lg flex-col rounded-t-[20px] bg-[var(--bg-elev)] shadow-xl sm:rounded-[20px]"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between px-4 pt-4 pb-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] text-[var(--text-sec)]">
              <BookOpen className="h-5 w-5" aria-hidden="true" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-[var(--text)]">
                Phrasebook
              </h2>
              <p className="text-xs text-[var(--text-muted)]">
                {filteredEntries.length} phrase{filteredEntries.length === 1 ? "" : "s"} · tap to show or speak
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1">
            {onAddUserSlang && (
              <button
                type="button"
                onClick={() => setShowAddSlang((v) => !v)}
                className="inline-flex min-h-11 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-3 text-xs font-semibold text-[var(--text)] transition-colors hover:bg-[var(--bg-card-2)]"
              >
                <Plus className="h-4 w-4" />
                <span>Add Slang</span>
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close phrasebook"
              className="flex h-12 w-12 items-center justify-center rounded-full text-[var(--text-sec)] transition-colors hover:bg-[var(--bg-card)] hover:text-[var(--text)]"
            >
              <X className="h-5 w-5" />
            </button>
          </div>
        </div>

        {showAddSlang && onAddUserSlang && (
          <form
            onSubmit={async (e) => {
              e.preventDefault();
              if (!newEnglish.trim() || (!newSinhala.trim() && !newSinglish.trim())) return;
              await onAddUserSlang({
                sinhala: newSinhala.trim(),
                singlish: newSinglish.trim(),
                english: newEnglish.trim()
              });
              setNewSinhala("");
              setNewSinglish("");
              setNewEnglish("");
              setShowAddSlang(false);
            }}
            className="mx-4 mb-3 space-y-2 rounded-[var(--radius-md)] bg-[var(--bg-card)] p-3"
          >
            <div className="grid grid-cols-2 gap-2">
              <input
                type="text"
                value={newSinglish}
                onChange={(e) => setNewSinglish(e.target.value)}
                placeholder="Singlish (e.g. shape)"
                aria-label="Custom slang Singlish"
                className="min-h-11 rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] placeholder:text-[var(--text-muted)]"
              />
              <input
                type="text"
                value={newSinhala}
                onChange={(e) => setNewSinhala(e.target.value)}
                placeholder="Sinhala (optional)"
                aria-label="Custom slang Sinhala"
                className="font-sinhala min-h-11 rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] placeholder:text-[var(--text-muted)]"
              />
            </div>
            <div className="flex gap-2">
              <input
                type="text"
                value={newEnglish}
                onChange={(e) => setNewEnglish(e.target.value)}
                placeholder="English meaning"
                aria-label="Custom slang English meaning"
                className="min-h-11 flex-1 rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] placeholder:text-[var(--text-muted)]"
              />
              <button
                type="submit"
                disabled={!newEnglish.trim() || (!newSinhala.trim() && !newSinglish.trim())}
                className="min-h-11 rounded-[var(--radius-pill)] bg-[var(--accent-primary)] px-4 text-sm font-semibold text-[var(--accent-on-primary)] disabled:opacity-45"
              >
                Save
              </button>
            </div>
          </form>
        )}

        {/* Search + Category Chips */}
        <div className="space-y-2.5 px-4 pb-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search English, Sinhala, or Singlish..."
              aria-label="Search offline phrasebook"
              className="min-h-12 w-full rounded-[var(--radius-pill)] bg-[var(--bg-card)] pl-10 pr-11 text-base text-[var(--text)] placeholder:text-[var(--text-muted)] focus:outline-2 focus:outline-[var(--accent-primary)]"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                aria-label="Clear search"
                className="absolute right-1.5 top-1/2 flex h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full text-[var(--text-muted)] hover:bg-[var(--bg-card-2)] hover:text-[var(--text)]"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>

          <div
            role="tablist"
            aria-label="Phrasebook categories"
            className="no-scrollbar flex items-center gap-1.5 overflow-x-auto pb-0.5"
          >
            {PHRASEBOOK_CATEGORIES.map((cat) => {
              const active = selectedCategory === cat.id;
              return (
                <button
                  key={cat.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setSelectedCategory(cat.id)}
                  className={`min-h-10 shrink-0 rounded-[var(--radius-pill)] px-3.5 text-sm font-semibold transition-colors duration-150 ${
                    active
                      ? "bg-[var(--accent-primary)] text-[var(--accent-on-primary)]"
                      : "bg-[var(--bg-card)] text-[var(--text-sec)] hover:bg-[var(--bg-card-2)] hover:text-[var(--text)]"
                  }`}
                >
                  {cat.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Phrase List */}
        <div className="feed-scroll flex-1 space-y-2.5 px-4 py-2 pb-[max(1.25rem,env(safe-area-inset-bottom))]">
          {userSlangEntries.length > 0 && selectedCategory === "all" && !searchQuery && (
            <div className="space-y-2 pb-2">
              <p className="px-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                My Slang Memory ({userSlangEntries.length})
              </p>
              {userSlangEntries.map((item) => (
                <div
                  key={item.id}
                  className="flex items-center justify-between gap-2 rounded-[var(--radius-md)] bg-[var(--bg-card)] p-3"
                >
                  <button
                    type="button"
                    onClick={() => {
                      onSelectPhrase({
                        english: item.english,
                        sinhala: item.sinhala || item.singlish,
                        singlish: item.singlish || item.sinhala,
                        tone: item.register === "casual" ? "casual" : "polite"
                      });
                      onClose();
                    }}
                    className="flex-1 text-left"
                  >
                    <p className="text-base font-semibold text-[var(--text)]">
                      {item.english}
                    </p>
                    <p className="font-sinhala mt-0.5 text-base text-[var(--text-sec)]">
                      {item.sinhala || item.singlish}
                    </p>
                    {showSinglish && item.singlish && (
                      <p className="mt-0.5 text-sm italic text-[var(--text-muted)]">
                        {item.singlish}
                      </p>
                    )}
                  </button>
                  {onDeleteUserSlang && (
                    <button
                      type="button"
                      onClick={() => void onDeleteUserSlang(item.id)}
                      aria-label={`Delete custom slang ${item.singlish || item.sinhala}`}
                      className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full text-[var(--text-muted)] hover:bg-[var(--bg-card-2)] hover:text-[var(--accent-alert)]"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          {filteredEntries.length === 0 ? (
            <div className="rounded-[var(--radius-lg)] bg-[var(--bg-card)] p-6 text-center">
              <p className="text-base font-semibold text-[var(--text)]">
                No matching phrases
              </p>
              <p className="mt-1 text-sm text-[var(--text-sec)]">
                Try another English, Sinhala, or Singlish keyword or switch category.
              </p>
              {(selectedCategory !== "all" || searchQuery) && (
                <button
                  type="button"
                  onClick={() => {
                    setSelectedCategory("all");
                    setSearchQuery("");
                  }}
                  className="mt-4 min-h-11 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-4 text-sm font-semibold text-[var(--text)]"
                >
                  Reset filters
                </button>
              )}
            </div>
          ) : (
            filteredEntries.map((entry) => (
              <button
                key={entry.id}
                type="button"
                onClick={() => {
                  onSelectPhrase(phraseEntryToSuggestedReply(entry));
                  onClose();
                }}
                className="w-full rounded-[var(--radius-md)] bg-[var(--bg-card)] p-3.5 text-left transition-all duration-150 hover:bg-[var(--bg-card-2)] active:scale-[0.99]"
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="text-base font-semibold leading-snug text-[var(--text)]">
                    {entry.english}
                  </p>
                  <span className="shrink-0 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-2.5 py-0.5 text-xs font-medium text-[var(--text-sec)]">
                    {CATEGORY_LABEL_MAP[entry.category]}
                  </span>
                </div>
                <p
                  lang="si"
                  className="font-sinhala mt-1 text-base leading-snug text-[var(--text-sec)]"
                >
                  {entry.sinhala}
                </p>
                {showSinglish && entry.singlish && (
                  <p className="mt-0.5 text-sm italic text-[var(--text-muted)]">
                    {entry.singlish}
                  </p>
                )}
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
