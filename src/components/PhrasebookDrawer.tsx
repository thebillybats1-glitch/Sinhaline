import React, { useEffect, useMemo, useState } from "react";
import { BookOpen, Search, X } from "lucide-react";
import {
  OFFLINE_PHRASEBOOK,
  normalizeLookupText,
  type OfflinePhraseEntry,
  type PhraseCategory
} from "../../lib/llm/offline/offline-phrasebook";
import type { ReplyTone, SuggestedReply } from "../../shared/types";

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

export function filterPhrasebookEntries(
  entries: readonly OfflinePhraseEntry[],
  opts: {
    category?: PhrasebookFilterCategory;
    query?: string;
  } = {}
): OfflinePhraseEntry[] {
  const category = opts.category ?? "all";
  const normQuery = normalizeLookupText(opts.query ?? "");
  const queryTokens = normQuery ? normQuery.split(" ").filter(Boolean) : [];

  return entries.filter((entry) => {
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
}

export function PhrasebookDrawer({
  open = true,
  initialCategory = "all",
  showSinglish = true,
  onClose,
  onSelectPhrase
}: PhrasebookDrawerProps) {
  const [selectedCategory, setSelectedCategory] =
    useState<PhrasebookFilterCategory>(initialCategory);
  const [searchQuery, setSearchQuery] = useState("");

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
      className="fixed inset-0 z-40 flex items-end justify-center bg-black/45 p-0 sm:items-center sm:p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Offline Phrasebook"
        className="flex max-h-[85vh] w-full max-w-lg flex-col rounded-t-3xl bg-white shadow-xl sm:rounded-3xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-stone-200 px-4 py-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-teal-50 text-teal-700">
              <BookOpen className="h-4.5 w-4.5" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-stone-900">
                Offline Phrasebook
              </h2>
              <p className="text-xs text-stone-500">
                {filteredEntries.length} phrase{filteredEntries.length === 1 ? "" : "s"} · tap to show or read aloud
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close phrasebook"
            className="flex h-10 w-10 items-center justify-center rounded-xl text-stone-500 hover:bg-stone-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Search + Category Chips */}
        <div className="space-y-2.5 border-b border-stone-100 px-4 py-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-stone-400" />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search English, Sinhala, or Singlish..."
              aria-label="Search offline phrasebook"
              className="min-h-11 w-full rounded-xl border border-stone-300 bg-stone-50 pl-9 pr-9 text-sm text-stone-900 focus:border-teal-600 focus:bg-white focus:outline-none"
            />
            {searchQuery && (
              <button
                type="button"
                onClick={() => setSearchQuery("")}
                aria-label="Clear search"
                className="absolute right-2 top-1/2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded-lg text-stone-400 hover:bg-stone-200 hover:text-stone-700"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          <div
            role="tablist"
            aria-label="Phrasebook categories"
            className="flex items-center gap-1.5 overflow-x-auto pb-0.5"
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
                  className={`min-h-8 shrink-0 rounded-full px-3 text-xs font-semibold transition ${
                    active
                      ? "bg-teal-700 text-white"
                      : "border border-stone-200 bg-stone-50 text-stone-700 hover:bg-stone-100"
                  }`}
                >
                  {cat.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Phrase List */}
        <div className="flex-1 space-y-2 overflow-y-auto px-4 py-3 pb-[max(1.25rem,env(safe-area-inset-bottom))]">
          {filteredEntries.length === 0 ? (
            <div className="rounded-2xl border border-dashed border-stone-200 bg-stone-50 p-6 text-center">
              <p className="text-sm font-medium text-stone-700">
                No matching phrases
              </p>
              <p className="mt-1 text-xs text-stone-500">
                Try another English, Sinhala, or Singlish keyword or switch category.
              </p>
              {(selectedCategory !== "all" || searchQuery) && (
                <button
                  type="button"
                  onClick={() => {
                    setSelectedCategory("all");
                    setSearchQuery("");
                  }}
                  className="mt-3 rounded-xl border border-stone-300 bg-white px-3 py-1.5 text-xs font-semibold text-stone-700 hover:bg-stone-100"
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
                className="w-full rounded-2xl border border-stone-200 bg-white p-3 text-left shadow-xs transition hover:border-teal-300 hover:bg-teal-50/40 active:scale-[0.99]"
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="text-sm font-semibold text-stone-900">
                    {entry.english}
                  </p>
                  <span className="shrink-0 rounded-full bg-stone-100 px-2 py-0.5 text-[10px] font-medium text-stone-600">
                    {CATEGORY_LABEL_MAP[entry.category]}
                  </span>
                </div>
                <p className="font-sinhala mt-1 text-base leading-snug text-teal-900">
                  {entry.sinhala}
                </p>
                {showSinglish && entry.singlish && (
                  <p className="mt-0.5 text-xs italic text-stone-500">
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
