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
    <div className="flex h-full flex-col bg-[var(--bg)]">
      <header className="flex items-center justify-between border-b border-[var(--border)] bg-[var(--bg-elev)] px-3 pb-2.5 pt-[max(0.625rem,env(safe-area-inset-top))]">
        <button
          type="button"
          onClick={onBack}
          aria-label="Back to conversation"
          className="flex h-11 min-w-11 items-center justify-center rounded-[var(--radius-sm)] text-[var(--text-sec)] hover:bg-[var(--bg-card-2)]"
        >
          <ArrowLeft className="h-5 w-5" />
        </button>
        <h1 className="text-base font-semibold text-[var(--text)]">Conversations</h1>
        <div className="w-11" />
      </header>

      <main className="flex-1 space-y-5 overflow-y-auto p-4 pb-[max(1rem,env(safe-area-inset-bottom))]">
        {/* New Conversation Form */}
        <form
          onSubmit={handleCreate}
          className="space-y-3 rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs"
        >
          <h2 className="text-sm font-semibold text-[var(--text)]">
            Start New Conversation
          </h2>
          <input
            type="text"
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="Title (e.g. Tuk-tuk to Fort)"
            className="min-h-11 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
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
            placeholder="Optional context note (helps translation accuracy)"
            className="min-h-11 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
          />
          <div className="space-y-1">
            <p className="text-[11px] font-medium text-[var(--text-muted)]">
              Scenario presets (sets context + starter reply chips)
            </p>
            <div className="flex flex-wrap gap-1.5">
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
                    className={`min-h-9 rounded-[var(--radius-pill)] border px-3 text-xs font-medium transition ${
                      isSelected
                        ? "border-[var(--cta-bg)] bg-[var(--cta-bg)] text-[var(--cta-text)]"
                        : "border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:bg-[var(--nav-active-bg)]"
                    }`}
                  >
                    + {preset.label}
                  </button>
                );
              })}
            </div>
          </div>
          <button
            type="submit"
            className="flex h-12 w-full items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--cta-bg)] text-sm font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)]"
          >
            <Plus className="h-4 w-4" />
            <span>New Conversation</span>
          </button>
        </form>

        {/* Saved Conversations */}
        <div className="space-y-2">
          <h2 className="px-1 text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">
            History ({conversations.length})
          </h2>

          {conversations.map((conv) => {
            const isActive = conv.id === activeId;
            const isConfirming = confirmDeleteId === conv.id;

            return (
              <div
                key={conv.id}
                className={`flex items-center gap-2 rounded-[var(--radius-md)] border p-2 ${
                  isActive
                    ? "border-[var(--accent-primary)] bg-[var(--bg-card-2)]"
                    : "border-[var(--border)] bg-[var(--bg-card)]"
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectConversation(conv.id)}
                  className="flex min-h-12 flex-1 items-center gap-3 rounded-[var(--radius-sm)] px-2 text-left"
                >
                  <MessageSquare className="h-5 w-5 shrink-0 text-[var(--accent-primary)]" />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm font-semibold text-[var(--text)]">
                      {conv.title}
                    </p>
                    <p className="truncate text-xs text-[var(--text-sec)]">
                      {conv.turns.length} turn{conv.turns.length === 1 ? "" : "s"}
                      {conv.note ? ` · ${conv.note}` : ""}
                    </p>
                  </div>
                </button>

                {isConfirming ? (
                  <div className="flex items-center gap-1 pr-1">
                    <button
                      type="button"
                      onClick={() => {
                        setConfirmDeleteId(null);
                        onDeleteConversation(conv.id);
                      }}
                      className="min-h-11 rounded-[var(--radius-pill)] bg-[var(--accent-alert)] px-3 text-xs font-semibold text-white"
                    >
                      Delete
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmDeleteId(null)}
                      className="min-h-11 rounded-[var(--radius-pill)] bg-[var(--bg-card-2)] px-2.5 text-xs font-medium text-[var(--text-sec)]"
                    >
                      Cancel
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => setConfirmDeleteId(conv.id)}
                    aria-label={`Delete ${conv.title}`}
                    className="flex h-12 w-12 shrink-0 items-center justify-center rounded-[var(--radius-sm)] text-[var(--text-muted)] hover:bg-[var(--bg-card-2)] hover:text-[var(--accent-alert)]"
                  >
                    <Trash2 className="h-5 w-5" />
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </main>
    </div>
  );
}
