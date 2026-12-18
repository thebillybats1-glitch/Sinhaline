import type { InputMode } from "../../shared/types";

interface SegmentedToggleProps {
  mode: InputMode;
  disabled?: boolean;
  onChange: (mode: InputMode) => void;
}

const OPTIONS: readonly { id: InputMode; label: string }[] = [
  { id: "ptt", label: "Hold" },
  { id: "live", label: "Live" }
];

export function SegmentedToggle({
  mode,
  disabled = false,
  onChange
}: SegmentedToggleProps) {
  return (
    <div
      role="tablist"
      aria-label="Recording mode"
      className="inline-grid grid-cols-2 rounded-[var(--radius-pill)] bg-[var(--bg-card)] p-1"
    >
      {OPTIONS.map((opt) => {
        const active = mode === opt.id;
        return (
          <button
            key={opt.id}
            type="button"
            role="tab"
            aria-selected={active}
            disabled={disabled}
            onClick={() => onChange(opt.id)}
            className={`min-h-[36px] min-w-[76px] rounded-[var(--radius-pill)] px-4 text-sm font-semibold transition-all duration-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)] disabled:opacity-50 ${
              active
                ? "bg-[var(--bg-card-2)] text-[var(--text)] shadow-xs"
                : "text-[var(--text-muted)] hover:text-[var(--text)]"
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
