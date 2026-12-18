import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  BookOpen,
  Clock,
  Info,
  MessageSquare,
  MessageSquarePlus,
  Settings,
  X
} from "lucide-react";
import type {
  AppSettings,
  Conversation,
  HealthResponse,
  HistoryTurn,
  InputMode,
  LiveScenarioId,
  PresetId,
  ReplyRegister,
  SuggestedReply,
  Turn,
  UserSlangEntry,
  VadBackend,
  VadSensitivity
} from "../shared/types";
import { ConversationScreen } from "./components/ConversationScreen";
import { HistoryScreen } from "./components/HistoryScreen";
import { PhrasebookDrawer } from "./components/PhrasebookDrawer";
import { ReplyComposer } from "./components/ReplyComposer";
import { SettingsScreen } from "./components/SettingsScreen";
import { TurnDetailSheet } from "./components/TurnDetailSheet";
import {
  ApiClientError,
  createAbortError,
  fetchHealth,
  warmupStt
} from "./lib/api-client";
import { triggerHaptic } from "./lib/haptics";
import {
  isOfflineSttReady,
  isOfflineTranslateReady,
  resolveEffectiveRoute,
  toSinhalaHybrid,
  transcribeHybrid,
  translateAndSuggestHybrid
} from "./lib/hybrid-client";
import { initOfflineSttProvider } from "./lib/offline-stt";
import {
  initOfflineTranslateProvider,
  offlineTranslateManager
} from "./lib/offline-translate";
import {
  buildFineTunePackZip,
  exportFineTunePack
} from "./lib/finetune-exporter";
import {
  base64WavToBlob,
  isNativeLiveAudioAvailable,
  LiveAudioDiarizer,
  persistClipLatencyTelemetry,
  startNativeLiveSessionWithPreset,
  syncLiveScenarioPreset,
  type UtteranceClip
} from "./lib/native-live-audio";
import { subscribeNetworkStatus } from "./lib/platform";
import {
  startLiveVadSession,
  type LiveVadSession
} from "./lib/live-audio";
import { LiveTurnQueue } from "./lib/live-queue";
import { getPresetById } from "./lib/presets";
import {
  clearAllAppData,
  createConversation,
  DEFAULT_SETTINGS,
  loadActiveConversationId,
  loadConsentDismissed,
  loadConversations,
  loadSettings,
  saveActiveConversationId,
  saveConsentDismissed,
  saveConversations,
  saveSettings
} from "./lib/storage";
import { usePwaInstall } from "./lib/usePwaInstall";

type ActiveScreen = "conversation" | "reply" | "history" | "settings";

export interface AppErrorState {
  message: string;
  isAuthError?: boolean;
}

export interface LiveListenState {
  active: boolean;
  paused: boolean;
  starting: boolean;
  isSpeaking: boolean;
  mutedByTts: boolean;
  level: number;
  activeSpeechMs: number;
  pendingCount: number;
  vadBackend: VadBackend | null;
}

const INITIAL_LIVE_STATE: LiveListenState = {
  active: false,
  paused: false,
  starting: false,
  isSpeaking: false,
  mutedByTts: false,
  level: 0,
  activeSpeechMs: 0,
  pendingCount: 0,
  vadBackend: null
};

function makeTurnId(): string {
  return typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `turn_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
}

function buildHistoryWindow(turns: readonly Turn[], excludeTurnId?: string): HistoryTurn[] {
  return turns
    .filter(
      (t) =>
        t.id !== excludeTurnId &&
        t.status !== "error" &&
        t.status !== "transcribing" &&
        t.status !== "translating" &&
        t.sinhalaText.trim().length > 0 &&
        t.englishText.trim().length > 0
    )
    .slice(-10)
    .map((t) => ({
      speaker: t.speaker,
      ...(t.speakerLabel ? { speakerLabel: t.speakerLabel } : {}),
      sinhalaText: t.sinhalaText,
      englishText: t.englishText
    }));
}

function getStarterRepliesForConversation(conv: Conversation): SuggestedReply[] {
  if (conv.turns.length > 0) return [];
  const preset = getPresetById(conv.presetId);
  return preset ? [...preset.starterReplies] : [];
}

function toErrorState(err: unknown, fallbackMessage: string): AppErrorState {
  if (err instanceof ApiClientError) {
    return {
      message: err.message,
      isAuthError: err.status === 401
    };
  }
  return {
    message: err instanceof Error ? err.message : fallbackMessage
  };
}

export function App() {
  const initialBootstrapRef = useRef<{
    conversations: Conversation[];
    activeId: string;
    suggestedReplies: SuggestedReply[];
  } | null>(null);

  if (initialBootstrapRef.current === null) {
    const loaded = loadConversations();
    const initialConversations = loaded.length > 0 ? loaded : [createConversation()];
    const savedId = loadActiveConversationId();
    const initialActive =
      (savedId ? initialConversations.find((c) => c.id === savedId) : undefined) ??
      initialConversations[0]!;
    initialBootstrapRef.current = {
      conversations: initialConversations,
      activeId: initialActive.id,
      suggestedReplies: getStarterRepliesForConversation(initialActive)
    };
  }

  const [conversations, setConversations] = useState<Conversation[]>(
    () => initialBootstrapRef.current!.conversations
  );

  const [activeId, setActiveId] = useState<string>(
    () => initialBootstrapRef.current!.activeId
  );

  const [settings, setSettings] = useState<AppSettings>(() => {
    const loaded = loadSettings();
    try {
      if (typeof localStorage !== "undefined" && !localStorage.getItem("st_settings_v1")) {
        return { ...loaded, themeMode: "dark" };
      }
    } catch {
      // ignore storage access errors
    }
    return loaded;
  });
  const [consentDismissed, setConsentDismissed] = useState<boolean>(() =>
    loadConsentDismissed()
  );
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [isOnline, setIsOnline] = useState<boolean>(() =>
    typeof navigator !== "undefined" ? navigator.onLine : true
  );

  const [screen, setScreen] = useState<ActiveScreen>("conversation");
  const [selectedTurn, setSelectedTurn] = useState<Turn | null>(null);
  const [showPhrasebook, setShowPhrasebook] = useState(false);
  const [showInfoPopover, setShowInfoPopover] = useState(false);
  const [replyChip, setReplyChip] = useState<SuggestedReply | undefined>(undefined);
  const [suggestedReplies, setSuggestedReplies] = useState<SuggestedReply[]>(
    () => initialBootstrapRef.current!.suggestedReplies
  );
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [errorState, setErrorState] = useState<AppErrorState | null>(null);
  const [storageWarning, setStorageWarning] = useState<string | null>(null);
  const [rerecordTurnId, setRerecordTurnId] = useState<string | null>(null);
  const [inputMode, setInputMode] = useState<InputMode>("ptt");
  const [liveState, setLiveState] = useState<LiveListenState>(INITIAL_LIVE_STATE);
  const [offlineSttAvailable, setOfflineSttAvailable] = useState(false);
  const [offlineTranslateAvailable, setOfflineTranslateAvailable] = useState(false);
  const [userSlangEntries, setUserSlangEntries] = useState<UserSlangEntry[]>([]);
  const lastWarmupRef = useRef(0);
  const activeRequestControllerRef = useRef<AbortController | null>(null);
  const busyTokenRef = useRef(0);
  const liveSessionRef = useRef<LiveVadSession | null>(null);
  const liveQueueRef = useRef<LiveTurnQueue | null>(null);
  const startingLiveRef = useRef(false);
  const liveStartSeqRef = useRef(0);
  const liveStartupPromiseRef = useRef<Promise<void> | null>(null);
  const { canInstall, isInstalled, promptInstall } = usePwaInstall();

  const activeConversation = useMemo(() => {
    return (
      conversations.find((c) => c.id === activeId) ?? conversations[0]!
    );
  }, [conversations, activeId]);

  const effectiveRoute = resolveEffectiveRoute({
    isOnline,
    connectivityMode: settings.connectivityMode
  });

  // Keep refs synchronized so async Live Listen queue callbacks never read stale closures
  const conversationsRef = useRef<Conversation[]>(conversations);
  conversationsRef.current = conversations;
  const activeConversationRef = useRef<Conversation>(activeConversation);
  activeConversationRef.current = activeConversation;
  const settingsRef = useRef<AppSettings>(settings);
  settingsRef.current = settings;
  const healthRef = useRef<HealthResponse | null>(health);
  healthRef.current = health;
  const isOnlineRef = useRef<boolean>(isOnline);
  isOnlineRef.current = isOnline;

  useEffect(() => {
    if (activeConversation.id !== activeId) {
      setActiveId(activeConversation.id);
    }
  }, [activeConversation.id, activeId]);

  useEffect(() => {
    const result = saveConversations(conversations);
    if (!result.ok) {
      setStorageWarning(
        result.error ||
          "Browser storage is full. New conversation turns may not be saved."
      );
    } else if (result.pruned) {
      setStorageWarning(
        "Storage limit reached — older conversation turns were trimmed to save recent history."
      );
    }
  }, [conversations]);

  useEffect(() => {
    saveActiveConversationId(activeConversation.id);
  }, [activeConversation.id]);

  useEffect(() => {
    saveSettings(settings);
  }, [settings]);

  useEffect(() => {
    if (typeof document === "undefined") return;
    const mq =
      typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-color-scheme: dark)")
        : null;

    const applyTheme = () => {
      const dark =
        settings.themeMode === "dark" ||
        (settings.themeMode === "system" && (mq ? mq.matches : true));
      document.documentElement.dataset.theme = dark ? "dark" : "light";
      const metaTheme = document.querySelector('meta[name="theme-color"]:not([media])');
      if (metaTheme) {
        metaTheme.setAttribute("content", dark ? "#0A0B0E" : "#F4F6F8");
      }
    };

    applyTheme();
    if (settings.themeMode !== "system" || !mq) return;

    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", applyTheme);
      return () => mq.removeEventListener("change", applyTheme);
    }
    mq.addListener(applyTheme);
    return () => mq.removeListener(applyTheme);
  }, [settings.themeMode]);

  useEffect(() => {
    return subscribeNetworkStatus(setIsOnline);
  }, []);

  useEffect(() => {
    initOfflineSttProvider();
    initOfflineTranslateProvider();
    let cancelled = false;
    const refreshOfflineCapabilities = async () => {
      const [sttOk, translateOk] = await Promise.all([
        isOfflineSttReady(),
        isOfflineTranslateReady()
      ]);
      if (!cancelled) {
        setOfflineSttAvailable(sttOk);
        setOfflineTranslateAvailable(translateOk);
      }
    };
    void refreshOfflineCapabilities();
    void offlineTranslateManager
      .listUserSlang()
      .then((entries) => {
        if (!cancelled) {
          setUserSlangEntries(entries);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [screen, isOnline, settings.connectivityMode]);

  useEffect(() => {
    if (effectiveRoute === "offline") return;
    const controller =
      typeof AbortController !== "undefined" ? new AbortController() : null;
    void fetchHealth({
      apiBaseUrl: settings.apiBaseUrl,
      signal: controller?.signal
    })
      .then((res) => {
        if (!controller?.signal.aborted) {
          setHealth(res);
        }
      })
      .catch(() => {
        // Offline, aborted, or dev server unavailable
      });
    return () => {
      controller?.abort();
    };
  }, [effectiveRoute, settings.apiBaseUrl]);

  const requestSttWarmup = useCallback(() => {
    if (effectiveRoute === "offline") return;
    if (!health?.availableEngines.includes("sinhaspeech-http")) return;
    if (settings.sttEngine && settings.sttEngine !== "sinhaspeech-http") return;
    const now = Date.now();
    if (now - lastWarmupRef.current <= 120_000) return;
    lastWarmupRef.current = now;
    void warmupStt(settings.accessCode, settings.apiBaseUrl);
  }, [
    effectiveRoute,
    health,
    settings.sttEngine,
    settings.accessCode,
    settings.apiBaseUrl
  ]);

  useEffect(() => {
    requestSttWarmup();
  }, [requestSttWarmup]);

  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState === "visible") {
        requestSttWarmup();
      }
    };
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => document.removeEventListener("visibilitychange", onVisibilityChange);
  }, [requestSttWarmup]);

  const updateConversationById = useCallback(
    (targetId: string, updater: (prev: Conversation) => Conversation) => {
      if (activeConversationRef.current.id === targetId) {
        const nextConv = updater(activeConversationRef.current);
        activeConversationRef.current = nextConv;
        setConversations((prevList) => {
          const nextList = prevList.map((c) => (c.id === targetId ? nextConv : c));
          conversationsRef.current = nextList;
          return nextList;
        });
        return;
      }
      setConversations((prevList) => {
        const nextList = prevList.map((c) => (c.id === targetId ? updater(c) : c));
        conversationsRef.current = nextList;
        return nextList;
      });
    },
    []
  );

  const updateActiveConversation = useCallback(
    (updater: (prev: Conversation) => Conversation) => {
      updateConversationById(activeConversationRef.current.id, updater);
    },
    [updateConversationById]
  );

  const cancelConversationRequests = useCallback(() => {
    const controller = activeRequestControllerRef.current;
    activeRequestControllerRef.current = null;
    if (controller) {
      controller.abort(createAbortError("Conversation request cancelled"));
    }
    busyTokenRef.current += 1;
    setBusyLabel(null);
  }, []);

  const startConversationRequest = useCallback(() => {
    activeRequestControllerRef.current?.abort(
      createAbortError("Superseded by newer request")
    );
    const controller =
      typeof AbortController !== "undefined" ? new AbortController() : null;
    activeRequestControllerRef.current = controller;
    return controller;
  }, []);

  const stopLiveListen = useCallback(
    async (opts?: { flush?: boolean; disposeQueue?: boolean }) => {
      liveStartSeqRef.current += 1;
      startingLiveRef.current = false;
      const session = liveSessionRef.current;
      liveSessionRef.current = null;
      if (session) {
        await session.stop({ flush: opts?.flush ?? true }).catch(() => {});
      }
      if (opts?.disposeQueue && liveQueueRef.current) {
        liveQueueRef.current.dispose();
        liveQueueRef.current = null;
      }
      setLiveState((prev) => ({
        ...INITIAL_LIVE_STATE,
        pendingCount: opts?.disposeQueue ? 0 : (liveQueueRef.current?.getPendingCount() ?? prev.pendingCount)
      }));
    },
    []
  );

  const startLiveListen = useCallback(async () => {
    if (liveSessionRef.current || startingLiveRef.current) return;
    startingLiveRef.current = true;
    const startSeq = ++liveStartSeqRef.current;
    const prevStartup = liveStartupPromiseRef.current;
    setErrorState(null);

    let startupTask: Promise<void> | null = null;
    startupTask = (async () => {
      try {
        if (prevStartup) {
          await prevStartup.catch(() => {});
          if (liveStartSeqRef.current !== startSeq) return;
        }

        const routeNow = resolveEffectiveRoute({
          isOnline: isOnlineRef.current,
          connectivityMode: settingsRef.current.connectivityMode
        });
        const offlineReady = await isOfflineSttReady();
        if (liveStartSeqRef.current !== startSeq) return;
        setOfflineSttAvailable(offlineReady);

        if (routeNow === "offline" && !offlineReady) {
          triggerHaptic("error");
          setErrorState({
            message:
              "You are offline and no on-device Whisper model is loaded yet. Reconnect or load an offline model in Settings."
          });
          return;
        }

        if (
          routeNow === "online" &&
          healthRef.current &&
          !healthRef.current.availableEngines.includes("gemini-flash-audio") &&
          !offlineReady
        ) {
          triggerHaptic("error");
          setErrorState({
            message: "Live Listen requires gemini-flash-audio (GEMINI_API_KEY) on the server."
          });
          return;
        }

        // Live Listen routes directly to gemini-flash-audio when online (does NOT warm up Modal T4)
        // and to on-device Whisper when offline.
        setLiveState((prev) => ({ ...prev, starting: true }));

        const targetConversationId = activeConversationRef.current.id;

        const mutateTargetConversation = (updater: (prev: Conversation) => Conversation) => {
          updateConversationById(targetConversationId, updater);
        };

        const queue = new LiveTurnQueue(
          {
            transcribe: async (segment, signal) => {
              return transcribeHybrid({
                blob: segment.blob,
                mimeType: segment.mimeType,
                mode: "live",
                isOnline: isOnlineRef.current,
                connectivityMode: settingsRef.current.connectivityMode,
                accessCode: settingsRef.current.accessCode,
                apiBaseUrl: settingsRef.current.apiBaseUrl,
                signal
              });
            },
            translateAndSuggest: async ({
              sinhalaText,
              history,
              conversationNote,
              signal
            }) =>
              translateAndSuggestHybrid({
                sinhalaText,
                history,
                conversationNote,
                isOnline: isOnlineRef.current,
                connectivityMode: settingsRef.current.connectivityMode,
                accessCode: settingsRef.current.accessCode,
                apiBaseUrl: settingsRef.current.apiBaseUrl,
                signal
              })
          },
          {
            getHistory: (excludeTurnId) => {
              const targetConv = conversationsRef.current.find(
                (c) => c.id === targetConversationId
              );
              return buildHistoryWindow(targetConv?.turns ?? [], excludeTurnId);
            },
            getConversationNote: () =>
              conversationsRef.current.find((c) => c.id === targetConversationId)?.note,
            createPlaceholderTurn: ({ id, audioMs, clipId, speakerLabel }) => {
              const now = new Date().toISOString();
              const placeholder: Turn = {
                id,
                speaker: "them",
                ...(speakerLabel ? { speakerLabel } : {}),
                ...(clipId ? { clipId } : {}),
                createdAt: now,
                audioMs,
                sinhalaText: "",
                englishText: "",
                status: "transcribing",
                captureMode: "live"
              };
              mutateTargetConversation((conv) => ({
                ...conv,
                updatedAt: now,
                turns: [...conv.turns, placeholder]
              }));
            },
            updateTurnTranscribed: (turnId, stt) => {
              const now = new Date().toISOString();
              mutateTargetConversation((conv) => ({
                ...conv,
                updatedAt: now,
                turns: conv.turns.map((t) =>
                  t.id === turnId
                    ? {
                        ...t,
                        sinhalaText: stt.text,
                        originalSinhalaText: stt.text,
                        sttEngine: stt.engine,
                        sttConfidence: stt.confidence,
                        fallbackFrom: stt.fallbackFrom,
                        fallbackReason: stt.fallbackReason,
                        status: "translating"
                      }
                    : t
                )
              }));
            },
            updateTurnTranslated: (turnId, translated) => {
              const now = new Date().toISOString();
              const translationEngine = (
                translated as { translationEngine?: string }
              ).translationEngine;
              mutateTargetConversation((conv) => ({
                ...conv,
                updatedAt: now,
                turns: conv.turns.map((t) =>
                  t.id === turnId
                    ? {
                        ...t,
                        englishText: translated.englishText,
                        translationEngine,
                        isUncertain: translated.isUncertain,
                        uncertaintyNote: translated.uncertaintyNote,
                        status: "ready"
                      }
                    : t
                )
              }));
              if (activeConversationRef.current.id === targetConversationId) {
                setSuggestedReplies(translated.suggestedReplies);
              }
            },
            removeTurn: (turnId) => {
              mutateTargetConversation((conv) => ({
                ...conv,
                turns: conv.turns.filter((t) => t.id !== turnId)
              }));
            },
            markTurnError: (turnId, message) => {
              mutateTargetConversation((conv) => ({
                ...conv,
                turns: conv.turns.map((t) =>
                  t.id === turnId
                    ? {
                        ...t,
                        status: "error",
                        errorMessage: message
                      }
                    : t
                )
              }));
            },
            onPendingCountChange: (pendingCount) => {
              if (liveQueueRef.current !== queue) return;
              setLiveState((prev) => ({ ...prev, pendingCount }));
            },
            onLatencyTelemetry: (turnId, telemetry, clipId) => {
              mutateTargetConversation((conv) => ({
                ...conv,
                turns: conv.turns.map((t) =>
                  t.id === turnId ? { ...t, latencyTelemetry: telemetry } : t
                )
              }));
              if (clipId) {
                void persistClipLatencyTelemetry(clipId, telemetry).catch(() => {});
              }
            },
            onAuthError: (message) => {
              if (liveQueueRef.current !== queue) return;
              triggerHaptic("error");
              setErrorState({ message, isAuthError: true });
              void stopLiveListen({ flush: false, disposeQueue: true });
            },
            onNonFatalError: (message) => {
              if (liveQueueRef.current !== queue) return;
              setErrorState({ message });
            }
          },
          {
            maxPending: 4,
            maxConcurrentStt: 2,
            serializeSttAndTranslate:
              routeNow === "offline" || isNativeLiveAudioAvailable(),
            makeTurnId,
            isAuthError: (err) => err instanceof ApiClientError && err.status === 401
          }
        );

        liveQueueRef.current = queue;

        try {
          let session: LiveVadSession;
          if (isNativeLiveAudioAvailable()) {
            const segListener = await LiveAudioDiarizer.addListener(
              "liveSegment",
              (ev) => {
                if (liveStartSeqRef.current !== startSeq) return;
                queue.enqueue({
                  blob: base64WavToBlob(ev.audioBase64),
                  mimeType: "audio/wav",
                  durationMs: ev.durationMs,
                  speechMs: ev.durationMs,
                  reason: ev.reason === "max_length" ? "max_length" : "silence",
                  audioEndMs: ev.audioEndMs,
                  clipId: ev.id,
                  speakerLabel: ev.speakerLabel
                });
              }
            );
            const telListener = await LiveAudioDiarizer.addListener(
              "liveTelemetry",
              (ev) => {
                if (liveStartSeqRef.current !== startSeq) return;
                setLiveState((prev) => ({
                  ...prev,
                  level: ev.level,
                  isSpeaking: ev.isSpeaking,
                  mutedByTts: false,
                  activeSpeechMs: ev.activeSpeechMs,
                  vadBackend: "silero"
                }));
              }
            );
            const errListener = await LiveAudioDiarizer.addListener(
              "liveError",
              (ev) => {
                if (liveStartSeqRef.current !== startSeq) return;
                triggerHaptic("error");
                setErrorState({ message: ev.message });
                void stopLiveListen({ flush: false });
              }
            );
            try {
              await startNativeLiveSessionWithPreset({
                scenario: settingsRef.current.liveScenario
              });
            } catch (nativeErr) {
              await segListener.remove().catch(() => {});
              await telListener.remove().catch(() => {});
              await errListener.remove().catch(() => {});
              throw nativeErr;
            }
            session = {
              backend: "silero",
              setSensitivity: () => {},
              setPaused: (paused) => {
                void (paused
                  ? LiveAudioDiarizer.pauseSession()
                  : LiveAudioDiarizer.resumeSession()
                ).catch(() => {});
              },
              flushCurrent: () => {},
              stop: async () => {
                await segListener.remove().catch(() => {});
                await telListener.remove().catch(() => {});
                await errListener.remove().catch(() => {});
                await LiveAudioDiarizer.stopSession().catch(() => {});
              }
            };
          } else {
            session = await startLiveVadSession({
              sensitivity: settingsRef.current.vadSensitivity,
              onSegment: (segment) => {
                if (liveStartSeqRef.current !== startSeq) return;
                queue.enqueue(segment);
              },
              onTelemetry: (telemetry) => {
                if (liveStartSeqRef.current !== startSeq) return;
                setLiveState((prev) => ({
                  ...prev,
                  level: telemetry.level,
                  isSpeaking: telemetry.isSpeaking,
                  mutedByTts: telemetry.mutedByTts,
                  activeSpeechMs: telemetry.activeSpeechMs,
                  vadBackend: telemetry.backend
                }));
              },
              onError: (message) => {
                if (liveStartSeqRef.current !== startSeq) return;
                triggerHaptic("error");
                setErrorState({ message });
                void stopLiveListen({ flush: false });
              }
            });
          }

          if (liveStartSeqRef.current !== startSeq) {
            queue.dispose();
            if (liveQueueRef.current === queue) {
              liveQueueRef.current = null;
            }
            await session.stop({ flush: false }).catch(() => {});
            return;
          }

          liveSessionRef.current = session;
          triggerHaptic("start");
          setLiveState((prev) => ({
            ...prev,
            active: true,
            paused: false,
            starting: false,
            vadBackend: session.backend
          }));
        } catch (err) {
          queue.dispose();
          if (liveQueueRef.current === queue) {
            liveQueueRef.current = null;
          }
          if (liveStartSeqRef.current !== startSeq) {
            return;
          }
          triggerHaptic("error");
          setLiveState(INITIAL_LIVE_STATE);
          setErrorState(toErrorState(err, "Could not start Live Listen."));
        }
      } finally {
        if (liveStartSeqRef.current === startSeq) {
          startingLiveRef.current = false;
        }
        if (liveStartupPromiseRef.current === startupTask) {
          liveStartupPromiseRef.current = null;
        }
      }
    })();

    liveStartupPromiseRef.current = startupTask;
    await startupTask;
  }, [stopLiveListen, updateConversationById]);

  const toggleLivePause = useCallback(() => {
    const session = liveSessionRef.current;
    if (!session) return;
    setLiveState((prev) => {
      const nextPaused = !prev.paused;
      session.setPaused(nextPaused);
      triggerHaptic(nextPaused ? "stop" : "start");
      return {
        ...prev,
        paused: nextPaused,
        isSpeaking: false,
        level: 0,
        activeSpeechMs: 0
      };
    });
  }, []);

  const handleUpdateVadSensitivity = useCallback((vadSensitivity: VadSensitivity) => {
    setSettings((prev) => ({ ...prev, vadSensitivity }));
    liveSessionRef.current?.setSensitivity(vadSensitivity);
  }, []);

  const handleChangeLiveScenario = useCallback((liveScenario: LiveScenarioId) => {
    setSettings((prev) => ({ ...prev, liveScenario }));
    void syncLiveScenarioPreset(liveScenario).catch(() => {});
  }, []);

  const handleCatchLast15s = useCallback(async () => {
    if (!isNativeLiveAudioAvailable()) {
      setErrorState({
        message: "Catch 15s ring buffer is available inside the Android app during Live Listen."
      });
      return;
    }
    try {
      const ev = await LiveAudioDiarizer.catchLast15s({ seconds: 15 });
      if (liveQueueRef.current) {
        liveQueueRef.current.enqueue({
          blob: base64WavToBlob(ev.audioBase64),
          mimeType: "audio/wav",
          durationMs: ev.durationMs,
          speechMs: ev.durationMs,
          reason: "manual_flush",
          audioEndMs: ev.audioEndMs,
          clipId: ev.id,
          speakerLabel: ev.speakerLabel
        });
      }
      triggerHaptic("start");
    } catch (err) {
      triggerHaptic("error");
      setErrorState(toErrorState(err, "Could not capture the last 15 seconds."));
    }
  }, []);

  const handlePlayRawClip = useCallback(async (clipId: string) => {
    if (!isNativeLiveAudioAvailable() || !clipId) return;
    try {
      await LiveAudioDiarizer.playClip({ id: clipId });
    } catch (err) {
      setErrorState(toErrorState(err, "Could not play raw WAV clip."));
    }
  }, []);

  const handleVerifyClip = useCallback(async (turn: Turn) => {
    if (!isNativeLiveAudioAvailable() || !turn.clipId) return;
    try {
      await LiveAudioDiarizer.updateClip({
        id: turn.clipId,
        whisperTranscript: turn.sinhalaText,
        gemmaTranslation: turn.englishText,
        verificationStatus: turn.userEdited ? "edited" : "verified"
      });
    } catch (err) {
      setErrorState(toErrorState(err, "Could not verify utterance clip."));
    }
  }, []);

  const handleAddUserSlang = useCallback(
    async (entry: { sinhala: string; singlish: string; english: string }) => {
      try {
        await offlineTranslateManager.upsertUserSlang({
          sinhala: entry.sinhala,
          singlish: entry.singlish,
          english: entry.english,
          register: "casual"
        });
        const next = await offlineTranslateManager.listUserSlang();
        setUserSlangEntries(next);
      } catch (err) {
        setErrorState(toErrorState(err, "Could not save custom slang entry."));
      }
    },
    []
  );

  const handleDeleteUserSlang = useCallback(async (id: string) => {
    try {
      await offlineTranslateManager.deleteUserSlang(id);
      const next = await offlineTranslateManager.listUserSlang();
      setUserSlangEntries(next);
    } catch (err) {
      setErrorState(toErrorState(err, "Could not delete custom slang entry."));
    }
  }, []);

  const handleExportFineTunePack = useCallback(async () => {
    try {
      if (isNativeLiveAudioAvailable()) {
        await exportFineTunePack({ onlyVerifiedOrEdited: true, share: true });
        return;
      }
      const clips: UtteranceClip[] = activeConversationRef.current.turns
        .filter((t) => t.speaker === "them" && t.sinhalaText.trim().length > 0)
        .map((t) => ({
          id: t.clipId || t.id,
          sessionId: activeConversationRef.current.id,
          speakerLabel: t.speakerLabel || "Speaker 1",
          scenario: settingsRef.current.liveScenario,
          createdAt: Date.parse(t.createdAt) || Date.now(),
          durationMs: t.audioMs ?? 0,
          rawWavPath: "",
          whisperTranscript: t.originalSinhalaText || t.sinhalaText,
          gemmaTranslation: t.englishText,
          correctedTranscript: t.userEdited ? t.sinhalaText : "",
          correctedTranslation: "",
          verificationStatus: t.userEdited ? "edited" : "verified",
          latencyJson: t.latencyTelemetry ? JSON.stringify(t.latencyTelemetry) : ""
        }));
      const pack = buildFineTunePackZip({
        clips,
        onlyVerifiedOrEdited: false
      });
      const blob = new Blob([pack.zipBytes.buffer as ArrayBuffer], {
        type: "application/zip"
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `sinhaline-finetune-pack-${Date.now()}.zip`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    } catch (err) {
      setErrorState(toErrorState(err, "Could not export Fine-Tune Pack."));
    }
  }, []);

  const handleChangeInputMode = useCallback(
    (nextMode: InputMode) => {
      if (nextMode === "live") {
        setRerecordTurnId(null);
      } else if (liveSessionRef.current || startingLiveRef.current) {
        void stopLiveListen({ flush: true });
      }
      setInputMode(nextMode);
    },
    [stopLiveListen]
  );

  // Stop Live Listen when going offline ONLY if no on-device offline STT model is ready
  useEffect(() => {
    if (
      effectiveRoute === "offline" &&
      !offlineSttAvailable &&
      (liveSessionRef.current || startingLiveRef.current)
    ) {
      void stopLiveListen({ flush: false });
    }
  }, [effectiveRoute, offlineSttAvailable, stopLiveListen]);

  useEffect(() => {
    const onVisibility = () => {
      if (
        document.visibilityState === "hidden" &&
        (liveSessionRef.current || startingLiveRef.current)
      ) {
        void stopLiveListen({ flush: true });
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [stopLiveListen]);

  useEffect(() => {
    if (
      screen !== "conversation" &&
      (liveSessionRef.current || startingLiveRef.current)
    ) {
      void stopLiveListen({ flush: true });
    }
  }, [screen, stopLiveListen]);

  useEffect(() => {
    return () => {
      cancelConversationRequests();
      void stopLiveListen({ flush: false, disposeQueue: true });
    };
  }, [cancelConversationRequests, stopLiveListen]);

  const processSinhalaTranscript = async (params: {
    sinhalaText: string;
    audioMs?: number;
    sttEngine?: string;
    sttConfidence?: number;
    fallbackFrom?: string;
    fallbackReason?: string;
    replaceTurnId?: string;
    targetConversationId?: string;
    signal?: AbortSignal;
  }) => {
    const targetConversation =
      (params.targetConversationId
        ? conversationsRef.current.find((c) => c.id === params.targetConversationId)
        : undefined) ?? activeConversationRef.current;
    const targetConversationId =
      params.targetConversationId ?? targetConversation.id;
    setBusyLabel("Translating...");
    const history = buildHistoryWindow(
      targetConversation.turns,
      params.replaceTurnId
    );
    const translated = await translateAndSuggestHybrid({
      sinhalaText: params.sinhalaText,
      history,
      conversationNote: targetConversation.note,
      isOnline: isOnlineRef.current,
      connectivityMode: settingsRef.current.connectivityMode,
      accessCode: settingsRef.current.accessCode,
      apiBaseUrl: settingsRef.current.apiBaseUrl,
      signal: params.signal
    });

    if (params.signal?.aborted) return;

    const now = new Date().toISOString();
    if (params.replaceTurnId) {
      let updatedTurn: Turn | null = null;
      updateConversationById(targetConversationId, (conv) => ({
        ...conv,
        updatedAt: now,
        turns: conv.turns.map((t) => {
          if (t.id !== params.replaceTurnId) return t;
          updatedTurn = {
            ...t,
            audioMs: params.audioMs ?? t.audioMs,
            sinhalaText: params.sinhalaText,
            englishText: translated.englishText,
            sttEngine: params.sttEngine ?? t.sttEngine,
            sttConfidence: params.sttConfidence ?? t.sttConfidence,
            translationEngine: translated.translationEngine,
            fallbackFrom: params.fallbackFrom,
            fallbackReason: params.fallbackReason,
            isUncertain: translated.isUncertain,
            uncertaintyNote: translated.uncertaintyNote,
            status: "ready"
          };
          return updatedTurn;
        })
      }));
      if (activeConversationRef.current.id === targetConversationId) {
        setSelectedTurn(updatedTurn);
      }
    } else {
      const newTurn: Turn = {
        id: makeTurnId(),
        speaker: "them",
        createdAt: now,
        audioMs: params.audioMs,
        sinhalaText: params.sinhalaText,
        originalSinhalaText: params.sinhalaText,
        englishText: translated.englishText,
        sttEngine: params.sttEngine,
        sttConfidence: params.sttConfidence,
        translationEngine: translated.translationEngine,
        fallbackFrom: params.fallbackFrom,
        fallbackReason: params.fallbackReason,
        isUncertain: translated.isUncertain,
        uncertaintyNote: translated.uncertaintyNote,
        status: "ready"
      };
      updateConversationById(targetConversationId, (conv) => ({
        ...conv,
        updatedAt: now,
        turns: [...conv.turns, newTurn]
      }));
    }

    if (activeConversationRef.current.id === targetConversationId) {
      setSuggestedReplies(translated.suggestedReplies);
    }
  };

  const handleRecordedAudio = async (
    blob: Blob,
    mimeType: string,
    durationMs: number
  ) => {
    const controller = startConversationRequest();
    const signal = controller?.signal;
    const token = ++busyTokenRef.current;
    const targetConversationId = activeConversationRef.current.id;
    setErrorState(null);
    const offlineReady = await isOfflineSttReady();
    if (signal?.aborted) return;
    setOfflineSttAvailable(offlineReady);

    const currentSettings = settingsRef.current;
    const currentOnline = isOnlineRef.current;
    const routeNow = resolveEffectiveRoute({
      isOnline: currentOnline,
      connectivityMode: currentSettings.connectivityMode
    });

    if (routeNow === "offline" && !offlineReady) {
      if (activeRequestControllerRef.current === controller) {
        activeRequestControllerRef.current = null;
      }
      triggerHaptic("error");
      setErrorState({
        message:
          "You are offline and no on-device Whisper model is loaded yet. Reconnect or load an offline model in Settings."
      });
      return;
    }

    setBusyLabel(
      routeNow === "offline"
        ? "Transcribing on device..."
        : "Transcribing Sinhala..."
    );
    const usingSinhaSpeech =
      routeNow === "online" &&
      (currentSettings.sttEngine === "sinhaspeech-http" ||
        (!currentSettings.sttEngine && healthRef.current?.defaultEngine === "sinhaspeech-http"));
    const coldStartTimer = usingSinhaSpeech
      ? window.setTimeout(() => {
          if (!signal?.aborted && busyTokenRef.current === token) {
            setBusyLabel("Waking up speech engine (first use can take ~20s)...");
          }
        }, 6000)
      : undefined;

    try {
      const stt = await transcribeHybrid({
        blob,
        mimeType,
        mode: "ptt",
        isOnline: currentOnline,
        connectivityMode: currentSettings.connectivityMode,
        preferredPttEngine: currentSettings.sttEngine || undefined,
        accessCode: currentSettings.accessCode,
        apiBaseUrl: currentSettings.apiBaseUrl,
        signal
      });
      if (coldStartTimer !== undefined) {
        window.clearTimeout(coldStartTimer);
      }
      if (signal?.aborted) return;

      if (!stt.text.trim()) {
        triggerHaptic("error");
        setErrorState({
          message: "No clear speech was detected. Try speaking closer to the phone mic."
        });
        return;
      }

      const targetReplaceId = rerecordTurnId ?? undefined;
      setRerecordTurnId(null);

      await processSinhalaTranscript({
        sinhalaText: stt.text.trim(),
        audioMs: durationMs,
        sttEngine: stt.engine,
        sttConfidence: stt.confidence,
        fallbackFrom: stt.fallbackFrom,
        fallbackReason: stt.fallbackReason,
        replaceTurnId: targetReplaceId,
        targetConversationId,
        signal
      });
    } catch (err) {
      if (signal?.aborted) return;
      triggerHaptic("error");
      setErrorState(toErrorState(err, "Translation failed."));
    } finally {
      if (coldStartTimer !== undefined) {
        window.clearTimeout(coldStartTimer);
      }
      if (activeRequestControllerRef.current === controller) {
        activeRequestControllerRef.current = null;
      }
      if (busyTokenRef.current === token) {
        setBusyLabel(null);
      }
    }
  };

  const handleTypedSinhala = async (sinhalaText: string) => {
    const controller = startConversationRequest();
    const signal = controller?.signal;
    const token = ++busyTokenRef.current;
    const targetConversationId = activeConversationRef.current.id;
    setErrorState(null);
    const offlineTranslateReady = await isOfflineTranslateReady();
    if (signal?.aborted) return;
    setOfflineTranslateAvailable(offlineTranslateReady);
    if (effectiveRoute === "offline" && !offlineTranslateReady) {
      if (activeRequestControllerRef.current === controller) {
        activeRequestControllerRef.current = null;
      }
      setErrorState({
        message: "You are offline. Reconnect to translate new Sinhala text."
      });
      return;
    }
    try {
      await processSinhalaTranscript({
        sinhalaText,
        sttEngine: "manual-input",
        targetConversationId,
        signal
      });
    } catch (err) {
      if (signal?.aborted) return;
      setErrorState(toErrorState(err, "Translation failed."));
    } finally {
      if (activeRequestControllerRef.current === controller) {
        activeRequestControllerRef.current = null;
      }
      if (busyTokenRef.current === token) {
        setBusyLabel(null);
      }
    }
  };

  const handleEditAndRetranslate = async (
    turnId: string,
    editedSinhala: string
  ) => {
    const controller = startConversationRequest();
    const signal = controller?.signal;
    const token = ++busyTokenRef.current;
    const targetConversation = activeConversationRef.current;
    const targetConversationId = targetConversation.id;
    setErrorState(null);
    setBusyLabel("Re-translating...");
    try {
      const history = buildHistoryWindow(targetConversation.turns, turnId);
      const translated = await translateAndSuggestHybrid({
        sinhalaText: editedSinhala,
        history,
        conversationNote: targetConversation.note,
        isOnline: isOnlineRef.current,
        connectivityMode: settingsRef.current.connectivityMode,
        accessCode: settingsRef.current.accessCode,
        apiBaseUrl: settingsRef.current.apiBaseUrl,
        signal
      });
      if (signal?.aborted) return;

      const now = new Date().toISOString();
      updateConversationById(targetConversationId, (conv) => ({
        ...conv,
        updatedAt: now,
        turns: conv.turns.map((t) => {
          if (t.id !== turnId) return t;
          const didEditSinhala = editedSinhala.trim() !== t.sinhalaText.trim();
          return {
            ...t,
            sinhalaText: editedSinhala,
            englishText: translated.englishText,
            translationEngine: translated.translationEngine,
            isUncertain: translated.isUncertain,
            uncertaintyNote: translated.uncertaintyNote,
            userEdited: didEditSinhala ? true : t.userEdited,
            originalSinhalaText: didEditSinhala
              ? (t.originalSinhalaText ?? t.sinhalaText)
              : t.originalSinhalaText,
            status: "ready",
            errorMessage: undefined
          };
        })
      }));
      if (activeConversationRef.current.id === targetConversationId) {
        setSuggestedReplies(translated.suggestedReplies);
      }
      setSelectedTurn(null);
    } catch (err) {
      if (signal?.aborted) return;
      setErrorState(toErrorState(err, "Re-translation failed."));
    } finally {
      if (activeRequestControllerRef.current === controller) {
        activeRequestControllerRef.current = null;
      }
      if (busyTokenRef.current === token) {
        setBusyLabel(null);
      }
    }
  };

  const handleRetryTurn = async (turn: Turn) => {
    if (!turn.sinhalaText.trim()) return;
    const controller = startConversationRequest();
    const signal = controller?.signal;
    const token = ++busyTokenRef.current;
    const targetConversation = activeConversationRef.current;
    const targetConversationId = targetConversation.id;
    setErrorState(null);
    setBusyLabel("Retrying translation...");
    updateConversationById(targetConversationId, (conv) => ({
      ...conv,
      turns: conv.turns.map((t) =>
        t.id === turn.id
          ? { ...t, status: "translating", errorMessage: undefined }
          : t
      )
    }));

    try {
      const history = buildHistoryWindow(targetConversation.turns, turn.id);
      const translated = await translateAndSuggestHybrid({
        sinhalaText: turn.sinhalaText,
        history,
        conversationNote: targetConversation.note,
        isOnline: isOnlineRef.current,
        connectivityMode: settingsRef.current.connectivityMode,
        accessCode: settingsRef.current.accessCode,
        apiBaseUrl: settingsRef.current.apiBaseUrl,
        signal
      });
      if (signal?.aborted) return;

      const now = new Date().toISOString();
      updateConversationById(targetConversationId, (conv) => ({
        ...conv,
        updatedAt: now,
        turns: conv.turns.map((t) =>
          t.id === turn.id
            ? {
                ...t,
                englishText: translated.englishText,
                translationEngine: translated.translationEngine,
                isUncertain: translated.isUncertain,
                uncertaintyNote: translated.uncertaintyNote,
                status: "ready",
                errorMessage: undefined
              }
            : t
        )
      }));
      if (activeConversationRef.current.id === targetConversationId) {
        setSuggestedReplies(translated.suggestedReplies);
      }
    } catch (err) {
      if (signal?.aborted) {
        updateConversationById(targetConversationId, (conv) => ({
          ...conv,
          turns: conv.turns.map((t) =>
            t.id === turn.id && t.status === "translating"
              ? { ...t, status: "error", errorMessage: turn.errorMessage }
              : t
          )
        }));
        return;
      }
      const nextErr = toErrorState(err, "Retry translation failed.");
      updateConversationById(targetConversationId, (conv) => ({
        ...conv,
        turns: conv.turns.map((t) =>
          t.id === turn.id
            ? { ...t, status: "error", errorMessage: nextErr.message }
            : t
        )
      }));
      triggerHaptic("error");
      setErrorState(nextErr);
    } finally {
      if (activeRequestControllerRef.current === controller) {
        activeRequestControllerRef.current = null;
      }
      if (busyTokenRef.current === token) {
        setBusyLabel(null);
      }
    }
  };

  const handleGenerateSinhalaReply = async (
    englishText: string,
    register: ReplyRegister,
    signal?: AbortSignal
  ) => {
    const token = ++busyTokenRef.current;
    setErrorState(null);
    setBusyLabel("Translating reply...");
    try {
      const currentConversation = activeConversationRef.current;
      const currentSettings = settingsRef.current;
      const history = buildHistoryWindow(currentConversation.turns);
      return await toSinhalaHybrid({
        englishText,
        register,
        history,
        conversationNote: currentConversation.note,
        isOnline: isOnlineRef.current,
        connectivityMode: currentSettings.connectivityMode,
        accessCode: currentSettings.accessCode,
        apiBaseUrl: currentSettings.apiBaseUrl,
        signal
      });
    } catch (err) {
      if (signal?.aborted) {
        throw err;
      }
      const nextErr = toErrorState(err, "Could not translate reply.");
      setErrorState(nextErr);
      throw err;
    } finally {
      if (busyTokenRef.current === token) {
        setBusyLabel(null);
      }
    }
  };

  const handleAddMyTurn = (params: {
    englishText: string;
    sinhalaText: string;
    singlishText: string;
    register: ReplyRegister;
  }) => {
    const now = new Date().toISOString();
    const myTurn: Turn = {
      id: makeTurnId(),
      speaker: "me",
      createdAt: now,
      sinhalaText: params.sinhalaText,
      singlishText: params.singlishText,
      englishText: params.englishText,
      register: params.register,
      status: "ready"
    };
    updateActiveConversation((conv) => ({
      ...conv,
      updatedAt: now,
      turns: [...conv.turns, myTurn]
    }));
    setSuggestedReplies([]);
    setReplyChip(undefined);
    setScreen("conversation");
  };

  const handleApplyPreset = (presetId: PresetId) => {
    const preset = getPresetById(presetId);
    if (!preset) return;
    const now = new Date().toISOString();
    updateActiveConversation((conv) => ({
      ...conv,
      title:
        conv.turns.length === 0 &&
        (conv.title === "New Conversation" || Boolean(conv.presetId))
          ? preset.title
          : conv.title,
      note: preset.note,
      presetId: preset.id,
      updatedAt: now
    }));
    setSuggestedReplies([...preset.starterReplies]);
  };

  const handleCreateConversation = (
    title: string,
    note: string,
    presetId?: PresetId
  ) => {
    cancelConversationRequests();
    void stopLiveListen({ flush: false, disposeQueue: true });
    const created = createConversation({
      title,
      note,
      presetId,
      defaultRegister: settings.defaultRegister
    });
    setConversations((prev) => [created, ...prev]);
    setActiveId(created.id);
    setSuggestedReplies(getStarterRepliesForConversation(created));
    setScreen("conversation");
  };

  const handleDeleteConversation = (id: string) => {
    if (activeId === id) {
      cancelConversationRequests();
      void stopLiveListen({ flush: false, disposeQueue: true });
    }
    setConversations((prev) => {
      const remaining = prev.filter((c) => c.id !== id);
      if (remaining.length === 0) {
        const fresh = createConversation({
          defaultRegister: settings.defaultRegister
        });
        setActiveId(fresh.id);
        setSuggestedReplies([]);
        return [fresh];
      }
      if (activeId === id) {
        const nextActive = remaining[0]!;
        setActiveId(nextActive.id);
        setSuggestedReplies(getStarterRepliesForConversation(nextActive));
      }
      return remaining;
    });
  };

  const handleDismissErrorTurn = (turnId: string) => {
    updateActiveConversation((conv) => ({
      ...conv,
      turns: conv.turns.filter((t) => t.id !== turnId)
    }));
  };

  const handleClearAll = () => {
    cancelConversationRequests();
    void stopLiveListen({ flush: false, disposeQueue: true });
    clearAllAppData();
    const fresh = createConversation();
    setConversations([fresh]);
    setActiveId(fresh.id);
    setSettings({ ...DEFAULT_SETTINGS });
    setConsentDismissed(false);
    setSuggestedReplies([]);
    setSelectedTurn(null);
    setShowPhrasebook(false);
    setErrorState(null);
    setStorageWarning(null);
    setInputMode("ptt");
    setScreen("conversation");
  };

  const handleSelectSuggestedReply = (chip: SuggestedReply) => {
    setShowPhrasebook(false);
    setErrorState(null);
    setReplyChip(chip);
    setScreen("reply");
  };

  const liveGeminiAvailable =
    health === null || health.availableEngines.includes("gemini-flash-audio");

  const screenLabel =
    screen === "conversation"
      ? "Translate"
      : screen === "reply"
        ? "Reply Composer"
        : screen === "history"
          ? "History"
          : "Settings";

  return (
    <div className="app-shell">
      <aside className="sidebar-nav" aria-label="Primary navigation">
        <div className="flex items-center gap-2.5 px-2 py-1.5">
          <span className="brand-mark">
            <svg width="20" height="20" viewBox="0 0 512 512" fill="none" aria-hidden="true">
              <rect width="512" height="512" rx="116" fill="var(--accent-primary)" />
              <path
                d="M116 172C116 141.072 141.072 116 172 116H340C370.928 116 396 141.072 396 172V296C396 326.928 370.928 352 340 352H228L152 406C145.373 410.733 136 405.997 136 397.858V352H172C141.072 352 116 326.928 116 296V172Z"
                fill="#ffffff"
              />
              <circle cx="378" cy="134" r="24" fill="var(--accent-score)" />
            </svg>
          </span>
          <div className="min-w-0">
            <div className="truncate text-sm font-bold text-[var(--text)]">Sinhaline</div>
            <div className="truncate font-mono text-[10px] text-[var(--text-muted)]">SI ↔ EN</div>
          </div>
        </div>
        <div className="nav-section-label">Workspace</div>
        <button
          type="button"
          onClick={() => setScreen("conversation")}
          aria-current={screen === "conversation" ? "page" : undefined}
          className="nav-item"
        >
          <MessageSquare className="h-4 w-4 shrink-0" />
          <span>Translate</span>
        </button>
        <button
          type="button"
          onClick={() => {
            setErrorState(null);
            setScreen("reply");
          }}
          aria-current={screen === "reply" ? "page" : undefined}
          className="nav-item"
        >
          <MessageSquarePlus className="h-4 w-4 shrink-0" />
          <span>Reply</span>
        </button>
        <button
          type="button"
          onClick={() => setScreen("history")}
          aria-current={screen === "history" ? "page" : undefined}
          className="nav-item"
        >
          <Clock className="h-4 w-4 shrink-0" />
          <span>History</span>
        </button>
        <button
          type="button"
          onClick={() => setShowPhrasebook(true)}
          aria-current={showPhrasebook ? "page" : undefined}
          className="nav-item"
        >
          <BookOpen className="h-4 w-4 shrink-0" />
          <span>Phrasebook</span>
        </button>
        <div className="nav-section-label">System</div>
        <button
          type="button"
          onClick={() => setScreen("settings")}
          aria-current={screen === "settings" ? "page" : undefined}
          className="nav-item"
        >
          <Settings className="h-4 w-4 shrink-0" />
          <span>Settings</span>
        </button>
      </aside>

      <header className="topbar relative">
        <div className="flex min-w-0 items-center gap-2.5">
          <h1 className="truncate text-lg font-semibold tracking-tight text-[var(--text)]">
            {screen === "conversation"
              ? activeConversation.title === "New Conversation"
                ? "Sinhaline"
                : activeConversation.title
              : screenLabel}
          </h1>
          {(effectiveRoute === "offline" || !isOnline) && (
            <span
              className="inline-flex shrink-0 items-center gap-1.5 rounded-[var(--radius-pill)] bg-[var(--bg-card)] px-2.5 py-1 text-xs font-semibold text-[var(--accent-score)]"
              role="status"
            >
              <span
                className="h-2 w-2 rounded-full bg-[var(--accent-score)]"
                aria-hidden="true"
              />
              <span>Offline</span>
            </span>
          )}
        </div>

        <div className="topbar-actions">
          <button
            type="button"
            onClick={() => setShowInfoPopover((prev) => !prev)}
            aria-label="Translation disclaimer and privacy info"
            aria-expanded={showInfoPopover}
            className="icon-btn"
          >
            <Info className="h-5 w-5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setShowInfoPopover(false);
              setScreen(screen === "settings" ? "conversation" : "settings");
            }}
            aria-label="Open settings"
            className="icon-btn"
          >
            <Settings className="h-5 w-5" />
          </button>
        </div>

        {showInfoPopover && (
          <div
            role="dialog"
            aria-label="About translations and privacy"
            className="absolute right-4 top-full z-30 mt-1 w-80 max-w-[calc(100vw-2rem)] rounded-[var(--radius-md)] bg-[var(--bg-card-2)] p-4 text-sm text-[var(--text-sec)] shadow-xl"
          >
            <div className="flex items-start justify-between gap-2">
              <p className="font-semibold text-[var(--text)]">
                Accuracy &amp; Privacy
              </p>
              <button
                type="button"
                onClick={() => setShowInfoPopover(false)}
                aria-label="Close info"
                className="-mr-1.5 -mt-1.5 flex h-9 w-9 items-center justify-center rounded-full text-[var(--text-muted)] hover:bg-[var(--bg-card)] hover:text-[var(--text)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="mt-1.5 text-xs leading-relaxed">
              AI translations may contain errors — always verify prices, times, and important details.
            </p>
            <p className="mt-2 text-xs leading-relaxed text-[var(--text-muted)]">
              Audio is captured only while recording or listening live and discarded after transcription.
            </p>
          </div>
        )}
      </header>

      {storageWarning && (
        <div
          role="status"
          className="flex shrink-0 items-start justify-between gap-2 border-b border-[var(--border)] bg-[var(--bg-card-2)] px-3 py-2 text-xs text-[var(--accent-score)]"
        >
          <p className="leading-snug">{storageWarning}</p>
          <button
            type="button"
            onClick={() => setStorageWarning(null)}
            aria-label="Dismiss storage warning"
            className="shrink-0 rounded-[var(--radius-xs)] px-1.5 py-0.5 font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)]"
          >
            Dismiss
          </button>
        </div>
      )}
      <div className="main-content">
      {screen === "conversation" && (
        <ConversationScreen
          conversation={activeConversation}
          settings={settings}
          isOnline={isOnline}
          effectiveRoute={effectiveRoute}
          offlineSttAvailable={offlineSttAvailable}
          offlineTranslateAvailable={offlineTranslateAvailable}
          consentDismissed={consentDismissed}
          onDismissConsent={() => {
            setConsentDismissed(true);
            saveConsentDismissed(true);
          }}
          suggestedReplies={suggestedReplies}
          busyLabel={busyLabel}
          errorState={errorState}
          onClearError={() => setErrorState(null)}
          onOpenHistory={() => setScreen("history")}
          onOpenSettings={() => setScreen("settings")}
          onApplyPreset={handleApplyPreset}
          onOpenScenarioPhrasebook={(presetId) => {
            handleApplyPreset(presetId);
            setShowPhrasebook(true);
          }}
          onSelectTurn={(t) => {
            if (t.status === "transcribing" || t.status === "translating") return;
            setSelectedTurn(t);
          }}
          onRetryTurn={(t) => void handleRetryTurn(t)}
          onDismissTurn={handleDismissErrorTurn}
          onSelectSuggestedReply={handleSelectSuggestedReply}
          onOpenCustomReply={() => {
            setErrorState(null);
            setReplyChip(undefined);
            setScreen("reply");
          }}
          onOpenPhrasebook={() => setShowPhrasebook(true)}
          onRecordedAudio={handleRecordedAudio}
          onRecordStart={requestSttWarmup}
          onSubmitTypedSinhala={handleTypedSinhala}
          rerecordTurnId={rerecordTurnId}
          onCancelRerecord={() => setRerecordTurnId(null)}
          inputMode={inputMode}
          onChangeInputMode={handleChangeInputMode}
          liveState={liveState}
          liveGeminiAvailable={liveGeminiAvailable}
          onStartLiveListen={() => void startLiveListen()}
          onStopLiveListen={() => void stopLiveListen({ flush: true })}
          onToggleLivePause={toggleLivePause}
          onChangeVadSensitivity={handleUpdateVadSensitivity}
          onChangeLiveScenario={handleChangeLiveScenario}
          onCatchLast15s={handleCatchLast15s}
          onExportFineTunePack={handleExportFineTunePack}
        />
      )}

      {screen === "reply" && (
        <ReplyComposer
          initialChip={replyChip}
          defaultRegister={settings.defaultRegister}
          showSinglish={settings.showSinglish}
          busy={Boolean(busyLabel)}
          errorMessage={errorState?.message ?? null}
          onGenerateSinhala={handleGenerateSinhalaReply}
          onAddToConversation={handleAddMyTurn}
          onBack={() => {
            setErrorState(null);
            setScreen("conversation");
          }}
        />
      )}

      {screen === "history" && (
        <HistoryScreen
          conversations={conversations}
          activeId={activeConversation.id}
          onSelectConversation={(id) => {
            if (id !== activeConversation.id) {
              cancelConversationRequests();
              void stopLiveListen({ flush: false, disposeQueue: true });
            }
            setActiveId(id);
            const selected = conversations.find((c) => c.id === id);
            setSuggestedReplies(
              selected ? getStarterRepliesForConversation(selected) : []
            );
            setScreen("conversation");
          }}
          onCreateConversation={handleCreateConversation}
          onDeleteConversation={handleDeleteConversation}
          onBack={() => setScreen("conversation")}
        />
      )}

      {screen === "settings" && (
        <SettingsScreen
          settings={settings}
          health={health}
          canInstall={canInstall}
          isInstalled={isInstalled}
          onPromptInstall={promptInstall}
          onUpdateSettings={setSettings}
          onClearAllData={handleClearAll}
          onBack={() => setScreen("conversation")}
        />
      )}

      {showPhrasebook && (
        <PhrasebookDrawer
          initialCategory={activeConversation.presetId ?? "all"}
          showSinglish={settings.showSinglish}
          onClose={() => setShowPhrasebook(false)}
          onSelectPhrase={handleSelectSuggestedReply}
          userSlangEntries={userSlangEntries}
          onAddUserSlang={handleAddUserSlang}
          onDeleteUserSlang={handleDeleteUserSlang}
        />
      )}

      {selectedTurn && (
        <TurnDetailSheet
          turn={selectedTurn}
          busy={Boolean(busyLabel)}
          errorMessage={errorState?.message ?? null}
          onClose={() => {
            setSelectedTurn(null);
            setErrorState(null);
          }}
          onSaveAndRetranslate={handleEditAndRetranslate}
          onStartRerecord={(turnId) => {
            setSelectedTurn(null);
            setErrorState(null);
            if (liveSessionRef.current || startingLiveRef.current) {
              void stopLiveListen({ flush: false });
            }
            setInputMode("ptt");
            setRerecordTurnId(turnId);
          }}
          onPlayRawClip={handlePlayRawClip}
          onVerifyClip={handleVerifyClip}
          onSaveAsUserSlang={handleAddUserSlang}
        />
      )}
      </div>

      <nav className="bottom-nav" aria-label="Bottom navigation">
        <button
          type="button"
          onClick={() => {
            setShowPhrasebook(false);
            setScreen("conversation");
          }}
          aria-current={!showPhrasebook && screen === "conversation" ? "page" : undefined}
          className="bottom-nav-btn"
        >
          <span className="nav-icon-wrap">
            <MessageSquare
              className="h-5 w-5"
              fill={!showPhrasebook && screen === "conversation" ? "currentColor" : "none"}
            />
          </span>
          <span>Translate</span>
        </button>
        <button
          type="button"
          onClick={() => {
            setShowPhrasebook(false);
            setErrorState(null);
            setScreen("reply");
          }}
          aria-current={!showPhrasebook && screen === "reply" ? "page" : undefined}
          className="bottom-nav-btn"
        >
          <span className="nav-icon-wrap">
            <MessageSquarePlus
              className="h-5 w-5"
              fill={!showPhrasebook && screen === "reply" ? "currentColor" : "none"}
            />
          </span>
          <span>Reply</span>
        </button>
        <button
          type="button"
          onClick={() => {
            setShowPhrasebook(false);
            setScreen("history");
          }}
          aria-current={!showPhrasebook && screen === "history" ? "page" : undefined}
          className="bottom-nav-btn"
        >
          <span className="nav-icon-wrap">
            <Clock
              className="h-5 w-5"
              fill={!showPhrasebook && screen === "history" ? "currentColor" : "none"}
            />
          </span>
          <span>History</span>
        </button>
        <button
          type="button"
          onClick={() => setShowPhrasebook(true)}
          aria-current={showPhrasebook ? "page" : undefined}
          className="bottom-nav-btn"
        >
          <span className="nav-icon-wrap">
            <BookOpen
              className="h-5 w-5"
              fill={showPhrasebook ? "currentColor" : "none"}
            />
          </span>
          <span>Phrasebook</span>
        </button>
      </nav>
    </div>
  );
}

export default App;
