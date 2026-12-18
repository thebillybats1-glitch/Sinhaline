import React, { useState } from "react";
import { ArrowLeft, MessageSquare, Plus, Trash2 } from "lucide-react";
import type { Conversation, PresetId } from "../../shared/types";
import { CONVERSATION_PRESETS } from "../lib/presets";

interface HistoryScreenProps {
  conversations: Conversation[];
  activeId: string;
  onSelectConversation: (id: string) => void;
  onCreateConversation: (
    title: string,
    note: string,
    presetId?: PresetId
  ) => void;
  onDeleteConversation: (id: string) => void;
  onBack: () => void;
}

export function HistoryScreen({
  conversations,
  activeId,
  onSelectConversation,
  onCreateConversation,
  onDeleteConversation,
  onBack
}: HistoryScreenProps) {
  const [title, setTitle] = useState("");
  const [note, setNote] = useState("");
  const [selectedPresetId, setSelectedPresetId] = useState<PresetId | undefined>(
    undefined
  );
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const handleCreate = (e: React.FormEvent) => {
    e.preventDefault();
    onCreateConversation(
      title.trim() || "New Conversation",
      note.trim(),
      selectedPresetId
    );
    setTitle("");
    setNote("");
    setSelectedPresetId(undefined);
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden bg-[var(--bg)]">
      <header className="flex shrink-0 items-center justify-between bg-[var(--bg)] px-2 py-2">
        <button
          type="button"
          onClick={onBack}
          aria-label="Back to translate"
          className="flex h-12 w-12 items-center justify-center rounded-full text-[var(--text-sec)] transition-colors hover:bg-[var(--bg-card)] hover:text-[var(--text)]"
        >
          <ArrowLeft className="h-5 w-5" />
        </button>
        <h2 className="text-base font-semibold text-[var(--text)]">Conversations</h2>
        <div className="w-12" />
      </header>

      <main className="feed-scroll min-h-0 flex-1">
        <div className="mx-auto w-full max-w-2xl space-y-6 px-4 py-3">
          {/* New Conversation Form */}
          <form
            onSubmit={handleCreate}
            className="space-y-3 rounded-[var(--radius-lg)] bg-[var(--bg-card)] p-4"
          >
            <h3 className="text-base font-semibold text-[var(--text)]">
              Start New Conversation
            </h3>
            <input
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Title (e.g. Tuk-tuk to Fort)"
              aria-label="Conversation title"
              className="min-h-12 w-full rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] px-4 text-base text-[var(--text)] placeholder:text-[var(--text-muted)] focus:outline-2 focus:outline-[var(--accent-primary)]"
            />
            <input
              type="text"
              value={note}
              onChange={(e) => {
                setNote(e.target.value);
                if (!e.target.value.trim()) {
                  setSelectedPresetId(undefined);
                }
              }}
              placeholder="Optional context note"
              aria-label="Optional context note"
              className="min-h-12 w-full rounded-[var(--radius-sm)] bg-[var(--bg-card-2)] px-4 text-base text-[var(--text)] placeholder:text-[var(--text-muted)] focus:outline-2 focus:outline-[var(--accent-primary)]"
            />

            <div className="space-y-2 pt-1">
              <p className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Scenario presets
              </p>
              <div className="flex flex-wrap gap-2">
                {CONVERSATION_PRESETS.map((preset) => {
                  const isSelected = selectedPresetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => {
                        if (!title.trim() || selectedPresetId !== undefined) {
                          setTitle(preset.title);
                        }
                        setNote(preset.note);
                        setSelectedPresetId(preset.id);
                      }}
                      className={`min-h-11 rounded-[var(--radius-pill)] px-3.5 text-sm font-medium transition-colors duration-150 ${
                        isSelected
                          ? "bg-[var(--accent-primary)] text-[var(--accent-on-primary)]"
                          : "bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:text-[var(--text)]"
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <button
              type="submit"
              className="flex min-h-12 w-full items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--accent-primary)] text-base font-semibold text-[var(--accent-on-primary)] transition-colors duration-150 hover:bg-[var(--accent-primary-hover)]"
            >
              <Plus className="h-5 w-5" />
              <span>New Conversation</span>
            </button>
          </form>

          {/* Saved Conversations */}
          <section className="space-y-2.5 pb-4">
            <h3 className="px-1 text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              History ({conversations.length})
            </h3>

            {conversations.map((conv) => {
              const isActive = conv.id === activeId;
              const isConfirming = confirmDeleteId === conv.id;

              return (
                <div
                  key={conv.id}
                  className={`flex items-center gap-2 rounded-[var(--radius-md)] p-2 transition-colors ${
                    isActive ? "bg-[var(--bg-card-2)]" : "bg-[var(--bg-card)]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onSelectConversation(conv.id)}
                    className="flex min-h-14 flex-1 items-center gap-3 rounded-[var(--radius-sm)] px-2.5 text-left"
                  >
                    <MessageSquare
                      className={`h-5 w-5 shrink-0 ${
                        isActive ? "text-[var(--accent-primary)]" : "text-[var(--text-muted)]"
                      }`}
                    />
                    <div className="min-w-0 flex-1">
                      <p className="truncate text-base font-semibold text-[var(--text)]">
                        {conv.title}
                      </p>
                      <p className="truncate text-sm text-[var(--text-sec)]">
                        {conv.turns.length} turn{conv.turns.length === 1 ? "" : "s"}
                        {conv.note ? ` · ${conv.note}` : ""}
                      </p>
                    </div>
                  </button>

                  {isConfirming ? (
                    <div className="flex items-center gap-1.5 pr-1">
                      <button
                        type="button"
                        onClick={() => {
                          setConfirmDeleteId(null);
                          onDeleteConversation(conv.id);
                        }}
                        className="min-h-12 rounded-[var(--radius-pill)] bg-[var(--accent-alert)] px-3.5 text-sm font-semibold text-white"
                      >
                        Delete
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="min-h-12 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-3 text-sm font-medium text-[var(--text-sec)]"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(conv.id)}
                      aria-label={`Delete ${conv.title}`}
                      className="flex h-12 w-12 shrink-0 items-center justify-center rounded-full text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-card-2)] hover:text-[var(--accent-alert)]"
                    >
                      <Trash2 className="h-5 w-5" />
                    </button>
                  )}
                </div>
              );
            })}
          </section>
        </div>
      </main>
    </div>
  );
}
