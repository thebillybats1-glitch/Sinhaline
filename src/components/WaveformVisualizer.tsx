interface WaveformVisualizerProps {
  active: boolean;
  /** Optional normalized audio level 0..1 (used in Live Listen mode). */
  level?: number;
  paused?: boolean;
  cancelHighlight?: boolean;
}

const BAR_WEIGHTS = [0.45, 0.72, 0.95, 0.65, 1.0, 0.68, 0.92, 0.7, 0.42] as const;
const BAR_DELAYS_MS = [0, 110, 210, 70, 160, 260, 120, 40, 190] as const;

export function WaveformVisualizer({
  active,
  level,
  paused = false,
  cancelHighlight = false
}: WaveformVisualizerProps) {
  const hasExplicitLevel = typeof level === "number";
  const clampedLevel = hasExplicitLevel ? Math.max(0.08, Math.min(1, level)) : 0;

  return (
    <div
      className="flex h-6 items-center justify-center gap-1"
      aria-hidden="true"
    >
      {BAR_WEIGHTS.map((weight, idx) => {
        const barColor = cancelHighlight
          ? "bg-[var(--accent-alert)]"
          : paused
            ? "bg-[var(--text-muted)]"
            : "bg-[var(--accent-primary)]";

        if (hasExplicitLevel) {
          const heightPct = paused || !active
            ? 20
            : Math.round(Math.max(18, Math.min(100, clampedLevel * weight * 115)));
          return (
            <span
              key={idx}
              className={`w-[3px] rounded-full transition-[height] duration-100 ${barColor}`}
              style={{ height: `${heightPct}%` }}
            />
          );
        }

        return (
          <span
            key={idx}
            className={`h-full w-[3px] origin-center rounded-full ${barColor} ${
              active && !paused ? "wave-bar-animated" : "scale-y-25 opacity-50"
            }`}
            style={
              active && !paused
                ? {
                    animationDelay: `${BAR_DELAYS_MS[idx]}ms`,
                    animationDuration: `${680 + (idx % 3) * 140}ms`
                  }
                : undefined
            }
          />
        );
      })}
    </div>
  );
}
