import type {
  AppSettings,
  Conversation,
  PresetId,
  ReplyRegister
} from "../../shared/types";

const CONVERSATIONS_KEY = "st_conversations_v1";
const ACTIVE_CONV_KEY = "st_active_conversation_v1";
const SETTINGS_KEY = "st_settings_v1";
const CONSENT_DISMISSED_KEY = "st_consent_dismissed_v1";

export const DEFAULT_SETTINGS: AppSettings = {
  sttEngine: "",
  showSinglish: true,
  textSize: "M",
  accessCode: "",
  defaultRegister: "polite",
  vadSensitivity: "balanced",
  apiBaseUrl: "",
  connectivityMode: "auto",
  themeMode: "system",
  liveScenario: "cafeteria"
};

export function createConversation(params?: {
  title?: string;
  note?: string;
  presetId?: PresetId;
  defaultRegister?: ReplyRegister;
}): Conversation {
  const now = new Date().toISOString();
  const id =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `conv_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

  return {
    id,
    title: params?.title?.trim() || "New Conversation",
    startedAt: now,
    updatedAt: now,
    defaultRegister: params?.defaultRegister ?? "polite",
    turns: [],
    note: params?.note?.trim() || undefined,
    presetId: params?.presetId
  };
}

export interface SaveConversationsResult {
  ok: boolean;
  pruned?: boolean;
  error?: string;
}

function isQuotaExceededError(err: unknown): boolean {
  if (!err || typeof err !== "object") return false;
  const maybe = err as { name?: unknown; code?: unknown; message?: unknown };
  if (maybe.name === "QuotaExceededError") return true;
  if (maybe.code === 22 || maybe.code === 1014) return true;
  if (typeof maybe.message === "string" && /quota/i.test(maybe.message)) {
    return true;
  }
  return false;
}

export function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(CONVERSATIONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as Conversation[];
    if (!Array.isArray(parsed)) return [];
    return [...parsed]
      .map((conv) => ({
        ...conv,
        turns: Array.isArray(conv.turns)
          ? conv.turns.map((turn) =>
              turn.status === "transcribing" || turn.status === "translating"
                ? {
                    ...turn,
                    status: "error" as const,
                    errorMessage:
                      turn.errorMessage || "Interrupted before completion"
                  }
                : turn
            )
          : []
      }))
      .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
  } catch {
    return [];
  }
}

export function saveConversations(
  conversations: Conversation[]
): SaveConversationsResult {
  const working = [...conversations]
    .sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))
    .map((conv) => ({
      ...conv,
      turns: [...conv.turns]
    }));

  try {
    localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(working));
    return { ok: true };
  } catch (initialErr) {
    if (!isQuotaExceededError(initialErr)) {
      return {
        ok: false,
        error:
          initialErr instanceof Error
            ? initialErr.message
            : "Could not save conversations to storage."
      };
    }

    while (working.length > 0) {
      if (working.length > 1) {
        const oldest = working[working.length - 1]!;
        if (oldest.turns.length > 0) {
          oldest.turns.shift();
        } else {
          working.pop();
        }
      } else {
        const newest = working[0]!;
        if (newest.turns.length > 1) {
          newest.turns.shift();
        } else {
          break;
        }
      }

      try {
        localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(working));
        return { ok: true, pruned: true };
      } catch (retryErr) {
        if (!isQuotaExceededError(retryErr)) {
          return {
            ok: false,
            error:
              retryErr instanceof Error
                ? retryErr.message
                : "Could not save conversations to storage."
          };
        }
      }
    }

    return {
      ok: false,
      error:
        "Browser storage quota exceeded. Could not save conversation history."
    };
  }
}

export function loadActiveConversationId(): string | null {
  try {
    return localStorage.getItem(ACTIVE_CONV_KEY);
  } catch {
    return null;
  }
}

export function saveActiveConversationId(id: string | null): void {
  try {
    if (id) {
      localStorage.setItem(ACTIVE_CONV_KEY, id);
    } else {
      localStorage.removeItem(ACTIVE_CONV_KEY);
    }
  } catch {
    // ignore
  }
}

export function loadSettings(): AppSettings {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) return { ...DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw) as Partial<AppSettings>;
    const merged: AppSettings = { ...DEFAULT_SETTINGS, ...parsed };
    if (
      merged.liveScenario !== "cafeteria" &&
      merged.liveScenario !== "quiet_1on1" &&
      merged.liveScenario !== "lecture"
    ) {
      merged.liveScenario = DEFAULT_SETTINGS.liveScenario;
    }
    return merged;
  } catch {
    return { ...DEFAULT_SETTINGS };
  }
}

export function saveSettings(settings: AppSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    // ignore
  }
}

export function loadConsentDismissed(): boolean {
  try {
    return localStorage.getItem(CONSENT_DISMISSED_KEY) === "1";
  } catch {
    return false;
  }
}

export function saveConsentDismissed(dismissed: boolean): void {
  try {
    if (dismissed) {
      localStorage.setItem(CONSENT_DISMISSED_KEY, "1");
    } else {
      localStorage.removeItem(CONSENT_DISMISSED_KEY);
    }
  } catch {
    // ignore
  }
}

export function clearAllAppData(): void {
  try {
    localStorage.removeItem(CONVERSATIONS_KEY);
    localStorage.removeItem(ACTIVE_CONV_KEY);
    localStorage.removeItem(SETTINGS_KEY);
    localStorage.removeItem(CONSENT_DISMISSED_KEY);
  } catch {
    // ignore
  }
}
