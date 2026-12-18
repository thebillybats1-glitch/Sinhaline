import {
  CarTaxiFront,
  Compass,
  Home,
  ShoppingBag,
  UtensilsCrossed
} from "lucide-react";
import type { PresetId } from "../../shared/types";

interface ScenarioCardProps {
  id: PresetId;
  label: string;
  onSelect: (id: PresetId) => void;
}

const SHORT_LABELS: Record<PresetId, string> = {
  tuktuk: "Tuk-tuk",
  cafe: "Café",
  landlord: "Boarding",
  shop: "Market",
  directions: "Directions"
};

function ScenarioIcon({ id }: { id: PresetId }) {
  const cls = "h-5 w-5 shrink-0 text-[var(--text-sec)]";
  switch (id) {
    case "tuktuk":
      return <CarTaxiFront className={cls} aria-hidden="true" />;
    case "cafe":
      return <UtensilsCrossed className={cls} aria-hidden="true" />;
    case "landlord":
      return <Home className={cls} aria-hidden="true" />;
    case "shop":
      return <ShoppingBag className={cls} aria-hidden="true" />;
    case "directions":
      return <Compass className={cls} aria-hidden="true" />;
  }
}

export function ScenarioCard({ id, label, onSelect }: ScenarioCardProps) {
  const shortLabel = SHORT_LABELS[id] ?? label;

  return (
    <button
      type="button"
      onClick={() => onSelect(id)}
      aria-label={`Open ${label} phrases`}
      className="flex min-h-[60px] w-full items-center gap-3 rounded-[var(--radius-md)] bg-[var(--bg-card)] px-4 py-3 text-left transition-all duration-150 hover:bg-[var(--bg-card-2)] active:scale-[0.98] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)]"
    >
      <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-[var(--radius-xs)] bg-[var(--bg-card-2)]">
        <ScenarioIcon id={id} />
      </span>
      <span className="min-w-0 truncate text-sm font-semibold text-[var(--text)]">
        {shortLabel}
      </span>
    </button>
  );
}
