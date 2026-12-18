export type HapticKind = "start" | "stop" | "cancel" | "error";

export interface VibratorLike {
  vibrate?: (pattern: number | number[]) => boolean;
}

interface CapacitorHapticsBridge {
  impact?: (options: { style: "LIGHT" | "MEDIUM" | "HEAVY" }) => Promise<void>;
  notification?: (options: { type: "SUCCESS" | "WARNING" | "ERROR" }) => Promise<void>;
}

const HAPTIC_PATTERNS: Record<HapticKind, number | number[]> = {
  start: 25,
  stop: 15,
  cancel: [18, 25, 18],
  error: [35, 35, 35]
};

function getCapacitorHaptics(): CapacitorHapticsBridge | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as {
    Capacitor?: {
      Plugins?: {
        Haptics?: CapacitorHapticsBridge;
      };
    };
  };
  return win.Capacitor?.Plugins?.Haptics ?? null;
}

/**
 * Triggers tactile feedback via Capacitor Haptics when running in native Android,
 * falling back to the Web Vibration API in browsers.
 */
export function triggerHaptic(
  kind: HapticKind,
  nav: VibratorLike | undefined = typeof navigator !== "undefined"
    ? navigator
    : undefined
): boolean {
  const capHaptics = getCapacitorHaptics();
  if (capHaptics) {
    try {
      if (kind === "start" && typeof capHaptics.impact === "function") {
        void capHaptics.impact({ style: "MEDIUM" }).catch(() => {});
        return true;
      }
      if (kind === "stop" && typeof capHaptics.impact === "function") {
        void capHaptics.impact({ style: "LIGHT" }).catch(() => {});
        return true;
      }
      if (kind === "cancel" && typeof capHaptics.notification === "function") {
        void capHaptics.notification({ type: "WARNING" }).catch(() => {});
        return true;
      }
      if (kind === "error" && typeof capHaptics.notification === "function") {
        void capHaptics.notification({ type: "ERROR" }).catch(() => {});
        return true;
      }
    } catch {
      // fall through to navigator.vibrate
    }
  }

  if (!nav || typeof nav.vibrate !== "function") {
    return false;
  }
  try {
    return Boolean(nav.vibrate(HAPTIC_PATTERNS[kind]));
  } catch {
    return false;
  }
}
