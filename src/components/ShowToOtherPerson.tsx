import { useEffect, useState } from "react";
import { Volume2, VolumeX, X } from "lucide-react";
import { speakSinhala, stopSpeaking } from "../lib/tts";

interface KeepAwakePluginLike {
  keepAwake?: () => Promise<void>;
  allowSleep?: () => Promise<void>;
}

interface ShowToOtherPersonProps {
  sinhalaText: string;
  englishText?: string;
  singlishText?: string;
  onClose: () => void;
}

export function ShowToOtherPerson({
  sinhalaText,
  englishText,
  singlishText,
  onClose
}: ShowToOtherPersonProps) {
  const [speaking, setSpeaking] = useState(false);
  const [ttsNotice, setTtsNotice] = useState<string | null>(null);

  // Keep screen awake via Screen Wake Lock API and optional Capacitor KeepAwake plugin
  useEffect(() => {
    let sentinel: WakeLockSentinel | null = null;
    let active = true;

    const capKeepAwake = (
      window as unknown as {
        Capacitor?: { Plugins?: { KeepAwake?: KeepAwakePluginLike } };
      }
    ).Capacitor?.Plugins?.KeepAwake;

    const acquire = async () => {
      if (!active) return;
      try {
        if (capKeepAwake?.keepAwake) {
          await capKeepAwake.keepAwake();
        }
      } catch {
        // ignore native keepAwake error
      }
      try {
        if ("wakeLock" in navigator && typeof navigator.wakeLock?.request === "function") {
          sentinel = await navigator.wakeLock.request("screen");
        }
      } catch {
        // Wake Lock may be unavailable or denied in background tab
      }
    };

    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void acquire();
      }
    };

    void acquire();
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      active = false;
      document.removeEventListener("visibilitychange", onVisibility);
      stopSpeaking();
      if (sentinel) {
        void sentinel.release().catch(() => {});
        sentinel = null;
      }
      if (capKeepAwake?.allowSleep) {
        void capKeepAwake.allowSleep().catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const handleToggleSpeak = () => {
    if (speaking) {
      stopSpeaking();
      setSpeaking(false);
      return;
    }
    setTtsNotice(null);
    const res = speakSinhala(sinhalaText, {
      onEnd: () => setSpeaking(false),
      onError: () => setSpeaking(false)
    });
    if (res.ok) {
      setSpeaking(true);
    } else {
      setSpeaking(false);
      setTtsNotice(res.message);
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Show Sinhala text to other person"
      className="fixed inset-0 z-50 flex flex-col bg-[var(--bg-deep)] text-[var(--text)]"
      style={{
        paddingTop: "max(16px, env(safe-area-inset-top))",
        paddingBottom: "max(24px, env(safe-area-inset-bottom))",
        paddingLeft: "max(20px, env(safe-area-inset-left))",
        paddingRight: "max(20px, env(safe-area-inset-right))"
      }}
    >
      {/* Top Bar */}
      <div className="flex shrink-0 items-center justify-between gap-4">
        <span className="text-sm font-medium text-[var(--text-sec)]">
          Showing Sinhala
        </span>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close full screen display"
          className="flex h-12 w-12 items-center justify-center rounded-full bg-[var(--bg-card)] text-[var(--text)] transition-colors duration-150 hover:bg-[var(--bg-card-2)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)]"
        >
          <X className="h-6 w-6" />
        </button>
      </div>

      {/* Main High-Contrast Sinhala Display */}
      <div className="flex flex-1 flex-col items-center justify-center overflow-y-auto px-2 py-8 text-center">
        <p
          lang="si"
          className="font-sinhala max-w-2xl whitespace-pre-line font-semibold leading-snug tracking-tight text-[var(--text)]"
          style={{ fontSize: "clamp(2rem, 8.5vw, 3.75rem)" }}
        >
          {sinhalaText}
        </p>

        {singlishText && (
          <p className="mt-6 max-w-xl text-lg italic text-[var(--text-sec)]">
            {singlishText}
          </p>
        )}

        {englishText && (
          <p className="mt-4 max-w-xl text-base text-[var(--text-muted)]">
            {englishText}
          </p>
        )}

        {ttsNotice && (
          <p className="mt-4 max-w-md rounded-[var(--radius-sm)] bg-[var(--bg-card)] px-4 py-2 text-sm text-[var(--text-sec)]">
            {ttsNotice}
          </p>
        )}
      </div>

      {/* Bottom Action Row */}
      <div className="flex shrink-0 items-center justify-center gap-4 pt-2">
        <button
          type="button"
          onClick={handleToggleSpeak}
          aria-label={speaking ? "Stop reading aloud" : "Speak Sinhala aloud"}
          className="inline-flex min-h-12 items-center justify-center gap-2.5 rounded-[var(--radius-pill)] bg-[var(--accent-primary)] px-6 text-base font-semibold text-[var(--accent-on-primary)] transition-colors duration-150 hover:bg-[var(--accent-primary-hover)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--accent-primary)]"
        >
          {speaking ? (
            <>
              <VolumeX className="h-5 w-5" />
              <span>Stop</span>
            </>
          ) : (
            <>
              <Volume2 className="h-5 w-5" />
              <span>Speak Aloud</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
