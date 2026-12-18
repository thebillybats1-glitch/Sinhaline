import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  AudioLines,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  Globe,
  Lock,
  Trash2,
  Volume2
} from "lucide-react";
import {
  DEFAULT_NLLB_ONNX_TRANSLATE_MODEL,
  isComingSoonTranslateRuntime,
  resolveDefaultTranslateModel,
  TRANSLATE_RUNTIME_LABELS,
  type OfflineTranslateOverview
} from "../../lib/llm/offline/model-translator";
import {
  DEFAULT_SINHASPEECH_STT_MODEL,
  type OfflineModelEntry
} from "../../lib/stt/offline-manifest";
import type { OfflineSttOverview } from "../../lib/stt/native-whisper";
import type {
  AppSettings,
  ConnectivityMode,
  HealthResponse,
  ReplyRegister,
  TextSize,
  ThemeMode,
  VadSensitivity
} from "../../shared/types";
import { offlineSttManager } from "../lib/offline-stt";
import { offlineTranslateManager } from "../lib/offline-translate";
import { resolveApiBaseUrl } from "../lib/platform";
import { getSinhalaTtsStatus, subscribeVoicesChanged } from "../lib/tts";
import { VAD_SENSITIVITY_PRESETS } from "../lib/vad";
import { SinhalineLogo } from "./SinhalineLogo";

interface SettingsScreenProps {
  settings: AppSettings;
  health: HealthResponse | null;
  canInstall: boolean;
  isInstalled: boolean;
  onPromptInstall: () => Promise<boolean>;
  onUpdateSettings: React.Dispatch<React.SetStateAction<AppSettings>>;
  onClearAllData: () => void;
  onBack: () => void;
}

const TEXT_SIZES: readonly TextSize[] = ["S", "M", "L"];
const REGISTERS: readonly ReplyRegister[] = ["casual", "polite", "formal"];
const VAD_SENSITIVITIES: readonly VadSensitivity[] = ["quiet", "balanced", "noisy"];
const CONNECTIVITY_MODES: readonly { id: ConnectivityMode; label: string }[] = [
  { id: "auto", label: "Auto" },
  { id: "online", label: "Online" },
  { id: "offline", label: "Offline" }
];
const THEME_MODES: readonly { id: ThemeMode; label: string }[] = [
  { id: "dark", label: "Dark" },
  { id: "light", label: "Light" },
  { id: "system", label: "System" }
];

export function SettingsScreen({
  settings,
  health,
  canInstall,
  isInstalled,
  onPromptInstall,
  onUpdateSettings,
  onClearAllData,
  onBack
}: SettingsScreenProps) {
  const [confirmClear, setConfirmClear] = useState(false);
  const [ttsStatus, setTtsStatus] = useState(() => getSinhalaTtsStatus());
  const [offlineOverview, setOfflineOverview] = useState<OfflineSttOverview | null>(
    null
  );
  const [translateOverview, setTranslateOverview] =
    useState<OfflineTranslateOverview | null>(null);
  const [modelUrl, setModelUrl] = useState("");
  const [translateModelUrl, setTranslateModelUrl] = useState("");
  const [sttModelBusy, setSttModelBusy] = useState<string | null>(null);
  const [sttModelError, setSttModelError] = useState<string | null>(null);
  const [sttDownloadPercent, setSttDownloadPercent] = useState<number | null>(null);
  const [sttDownloading, setSttDownloading] = useState(false);
  const [translateModelBusy, setTranslateModelBusy] = useState<string | null>(null);
  const [translateModelError, setTranslateModelError] = useState<string | null>(null);
  const [translateDownloadPercent, setTranslateDownloadPercent] = useState<number | null>(null);
  const [translateDownloading, setTranslateDownloading] = useState(false);
  const mountedRef = useRef(true);

  const refreshOfflineOverview = async () => {
    try {
      const [sttNext, translateNext] = await Promise.all([
        offlineSttManager.getOverview(),
        offlineTranslateManager.getOverview()
      ]);
      if (!mountedRef.current) return;
      setOfflineOverview(sttNext);
      setTranslateOverview(translateNext);
    } catch (err) {
      if (!mountedRef.current) return;
      const message =
        err instanceof Error ? err.message : "Could not inspect offline model storage.";
      setSttModelError((prev) => prev ?? message);
      setTranslateModelError((prev) => prev ?? message);
    }
  };

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    const sync = () => setTtsStatus(getSinhalaTtsStatus());
    sync();
    return subscribeVoicesChanged(sync);
  }, []);

  useEffect(() => {
    void refreshOfflineOverview();
  }, []);

  const formatMb = (bytes?: number) => {
    if (!bytes || bytes <= 0) return "";
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  const handleImportModel = async () => {
    setSttModelError(null);
    setSttModelBusy("Importing model into app storage...");
    try {
      const res = await offlineSttManager.importSttModel({ setActive: true });
      if (!res.cancelled && mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setSttModelError(err instanceof Error ? err.message : "Could not import model file.");
      }
    } finally {
      if (mountedRef.current) {
        setSttModelBusy(null);
      }
    }
  };

  const handleDownloadModel = async () => {
    const trimmedUrl = modelUrl.trim();
    if (!trimmedUrl) return;
    setSttModelError(null);
    setSttDownloadPercent(0);
    setSttDownloading(true);
    setSttModelBusy("Downloading model...");
    try {
      const targetEntry: OfflineModelEntry =
        offlineOverview?.activeModel ?? DEFAULT_SINHASPEECH_STT_MODEL;
      await offlineSttManager.downloadSttModel({
        url: trimmedUrl,
        entry: targetEntry,
        setActive: true,
        onProgress: (ev) => {
          if (mountedRef.current) {
            setSttDownloadPercent(ev.percent);
          }
        }
      });
      if (!mountedRef.current) return;
      setModelUrl("");
      await refreshOfflineOverview();
    } catch (err) {
      if (mountedRef.current) {
        setSttModelError(err instanceof Error ? err.message : "Model download failed.");
      }
    } finally {
      if (mountedRef.current) {
        setSttDownloading(false);
        setSttModelBusy(null);
        setSttDownloadPercent(null);
      }
    }
  };

  const handleCancelDownloadModel = async () => {
    try {
      await offlineSttManager.cancelDownload();
    } catch (err) {
      if (mountedRef.current) {
        setSttModelError(
          err instanceof Error ? err.message : "Could not cancel model download."
        );
      }
    }
  };

  const handleLoadOrUnloadModel = async () => {
    setSttModelError(null);
    try {
      if (offlineOverview?.loadedFilename) {
        setSttModelBusy("Unloading model...");
        await offlineSttManager.unloadModel();
      } else {
        setSttModelBusy("Loading Whisper model into RAM...");
        await offlineSttManager.loadActiveModel();
      }
      if (mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setSttModelError(err instanceof Error ? err.message : "Failed to change model state.");
      }
    } finally {
      if (mountedRef.current) {
        setSttModelBusy(null);
      }
    }
  };

  const handleDeleteModel = async (model: OfflineModelEntry) => {
    setSttModelError(null);
    setSttModelBusy(`Removing ${model.filename}...`);
    try {
      await offlineSttManager.deleteSttModel(model);
      if (mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setSttModelError(err instanceof Error ? err.message : "Could not delete model.");
      }
    } finally {
      if (mountedRef.current) {
        setSttModelBusy(null);
      }
    }
  };

  const handleSelectActiveSttModel = async (model: OfflineModelEntry) => {
    if (offlineOverview?.activeModel?.id === model.id) return;
    setSttModelError(null);
    setSttModelBusy(`Switching active STT model to ${model.name}...`);
    try {
      await offlineSttManager.setActiveSttModel(model.id);
      if (mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setSttModelError(
          err instanceof Error ? err.message : "Could not switch active STT model."
        );
      }
    } finally {
      if (mountedRef.current) {
        setSttModelBusy(null);
      }
    }
  };

  const handleImportTranslateModel = async () => {
    setTranslateModelError(null);
    setTranslateModelBusy("Importing translation model...");
    try {
      const res = await offlineTranslateManager.importTranslateModel({
        setActive: true
      });
      if (!res.cancelled && mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setTranslateModelError(
          err instanceof Error ? err.message : "Could not import translation model."
        );
      }
    } finally {
      if (mountedRef.current) {
        setTranslateModelBusy(null);
      }
    }
  };

  const handleDownloadTranslateModel = async () => {
    const trimmed = translateModelUrl.trim();
    if (!trimmed) return;
    setTranslateModelError(null);
    setTranslateDownloadPercent(0);
    setTranslateDownloading(true);
    setTranslateModelBusy("Downloading translation model...");
    try {
      const entry =
        translateOverview?.activeModel ??
        translateOverview?.defaultModel ??
        resolveDefaultTranslateModel(translateOverview?.supportedRuntimes ?? []);
      await offlineTranslateManager.downloadTranslateModel({
        url: trimmed,
        entry,
        setActive: true,
        onProgress: (ev) => {
          if (mountedRef.current) {
            setTranslateDownloadPercent(ev.percent);
          }
        }
      });
      if (!mountedRef.current) return;
      setTranslateModelUrl("");
      await refreshOfflineOverview();
    } catch (err) {
      if (mountedRef.current) {
        setTranslateModelError(
          err instanceof Error ? err.message : "Translation model download failed."
        );
      }
    } finally {
      if (mountedRef.current) {
        setTranslateDownloading(false);
        setTranslateModelBusy(null);
        setTranslateDownloadPercent(null);
      }
    }
  };

  const handleCancelDownloadTranslateModel = async () => {
    try {
      await offlineTranslateManager.cancelDownload();
    } catch (err) {
      if (mountedRef.current) {
        setTranslateModelError(
          err instanceof Error
            ? err.message
            : "Could not cancel translation model download."
        );
      }
    }
  };

  const handleLoadOrUnloadTranslateModel = async () => {
    setTranslateModelError(null);
    try {
      if (translateOverview?.loadedFilename) {
        setTranslateModelBusy("Unloading translation model...");
        await offlineTranslateManager.unloadModel();
      } else {
        setTranslateModelBusy("Loading translation model into RAM...");
        await offlineTranslateManager.loadActiveModel();
      }
      if (mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setTranslateModelError(
          err instanceof Error
            ? err.message
            : "Failed to change translation model state."
        );
      }
    } finally {
      if (mountedRef.current) {
        setTranslateModelBusy(null);
      }
    }
  };

  const handleDeleteTranslateModel = async (model: OfflineModelEntry) => {
    setTranslateModelError(null);
    setTranslateModelBusy(`Removing ${model.filename}...`);
    try {
      await offlineTranslateManager.deleteTranslateModel(model);
      if (mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setTranslateModelError(
          err instanceof Error ? err.message : "Could not delete translation model."
        );
      }
    } finally {
      if (mountedRef.current) {
        setTranslateModelBusy(null);
      }
    }
  };

  const handleSelectActiveTranslateModel = async (model: OfflineModelEntry) => {
    if (translateOverview?.activeModel?.id === model.id) return;
    setTranslateModelError(null);
    setTranslateModelBusy(`Switching active translation model to ${model.name}...`);
    try {
      await offlineTranslateManager.setActiveTranslateModel(model.id);
      if (mountedRef.current) {
        await refreshOfflineOverview();
      }
    } catch (err) {
      if (mountedRef.current) {
        setTranslateModelError(
          err instanceof Error
            ? err.message
            : "Could not switch active translation model."
        );
      }
    } finally {
      if (mountedRef.current) {
        setTranslateModelBusy(null);
      }
    }
  };

  const update = (patch: Partial<AppSettings>) => {
    onUpdateSettings((prev) => ({ ...prev, ...patch }));
  };

  const engines = health?.availableEngines ?? [];
  const effectiveApiBase = resolveApiBaseUrl({ override: settings.apiBaseUrl });
  const sttManifestModels = (offlineOverview?.manifest.models ?? []).filter(
    (m) => m.kind === "stt"
  );
  const translateManifestModels = (translateOverview?.manifest.models ?? []).filter(
    (m) => m.kind === "translate"
  );
  const effectiveDefaultTranslateModel =
    translateOverview?.defaultModel ??
    resolveDefaultTranslateModel(translateOverview?.supportedRuntimes ?? []);
  const displayTranslateModel =
    translateOverview?.activeModel ?? effectiveDefaultTranslateModel;
  const displayTranslateComingSoon =
    translateOverview?.activeRuntimeComingSoon ??
    isComingSoonTranslateRuntime(
      displayTranslateModel.runtime,
      translateOverview?.supportedRuntimes ?? []
    );
  const layer2State = translateOverview?.layer2State ?? "phrasebook-active";
  const layer2BadgeLabel =
    layer2State === "loaded"
      ? "Loaded"
      : layer2State === "ready"
        ? "Ready"
        : layer2State === "incompatible"
          ? "Incompatible Model"
          : layer2State === "coming-soon"
            ? "Runtime coming soon"
            : "Phrasebook Active";
  const layer2BadgeColorClass =
    layer2State === "incompatible"
      ? "text-[var(--accent-alert)]"
      : layer2State === "coming-soon"
        ? "text-[var(--text-sec)]"
        : "text-[var(--green)]";
  const showComingSoonNllbOnnxSlot = Boolean(
    translateOverview &&
      isComingSoonTranslateRuntime("nllb-onnx", translateOverview.supportedRuntimes) &&
      !translateManifestModels.some((m) => m.runtime === "nllb-onnx")
  );
  const getInstalledFileSize = (
    files: readonly { filename: string; sizeBytes: number }[] | undefined,
    filename: string
  ): number | undefined => {
    const match = files?.find((f) => f.filename === filename && f.sizeBytes > 0);
    return match?.sizeBytes;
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
        <h2 className="text-base font-semibold text-[var(--text)]">Settings</h2>
        <div className="w-12" />
      </header>

      <main className="feed-scroll min-h-0 flex-1">
        <div className="mx-auto w-full max-w-2xl space-y-4 px-4 py-3 pb-8">
        {/* App Brand & Install */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-3">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <SinhalineLogo className="h-10 w-10 shrink-0" />
              <div>
                <p className="text-sm font-semibold text-[var(--text)]">Sinhaline</p>
                <p className="text-xs text-[var(--text-sec)]">
                  Sinhala & Singlish live translator
                </p>
              </div>
            </div>
            {isInstalled && (
              <span className="rounded-full bg-[var(--bg-card-2)] px-2.5 py-1 text-[11px] font-semibold text-[var(--accent-soft-text)]">
                Installed
              </span>
            )}
          </div>

          {canInstall && (
            <button
              type="button"
              onClick={() => void onPromptInstall().catch(() => {})}
              className="flex min-h-11 w-full items-center justify-center gap-2 rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-4 text-sm font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)]"
            >
              <Download className="h-4 w-4" />
              <span>Install Sinhaline App</span>
            </button>
          )}
        </section>

        {/* Appearance / Theme */}
        <section className="rounded-[var(--radius-md)] bg-[var(--bg-card)] p-4 space-y-2.5">
          <p className="text-base font-semibold text-[var(--text)]">Appearance</p>
          <p className="text-sm text-[var(--text-sec)]">
            Choose dark or light theme, or match your device setting.
          </p>
          <div className="grid grid-cols-3 gap-2 pt-1" role="radiogroup" aria-label="App theme">
            {THEME_MODES.map((tm) => {
              const selected = settings.themeMode === tm.id;
              return (
                <button
                  key={tm.id}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  onClick={() => update({ themeMode: tm.id })}
                  className={`min-h-12 rounded-[var(--radius-pill)] text-sm font-semibold transition-colors duration-150 ${
                    selected
                      ? "bg-[var(--accent-primary)] text-[var(--accent-on-primary)]"
                      : "bg-[var(--bg-card-2)] text-[var(--text-sec)] hover:text-[var(--text)]"
                  }`}
                >
                  {tm.label}
                </button>
              );
            })}
          </div>
        </section>

        {/* Backend Status */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text)]">
            <CheckCircle2
              className={`h-4 w-4 ${health?.ok ? "text-[var(--green)]" : "text-[var(--accent-score)]"}`}
            />
            <span>Backend Status</span>
          </div>
          {health ? (
            <div className="space-y-1 text-xs text-[var(--text-sec)]">
              <p>
                Speech engines:{" "}
                <span className="font-medium text-[var(--text)]">
                  {engines.length > 0 ? engines.join(", ") : "None configured"}
                </span>
              </p>
              <p>
                Translator LLM:{" "}
                <span className="font-medium text-[var(--text)]">
                  {health.llmProvider
                    ? `${health.llmProvider} (${health.llmModel})`
                    : "None configured"}
                </span>
              </p>
            </div>
          ) : (
            <p className="text-xs text-[var(--text-muted)]">Checking /api/health...</p>
          )}
        </section>

        {/* Sinhala Voice Read-Aloud Status */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-1.5">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text)]">
            <Volume2 className="h-4 w-4 text-[var(--accent-primary)]" />
            <span>Sinhala Read-Aloud Voice</span>
          </div>
          <p className="text-xs text-[var(--text-sec)]">
            {ttsStatus.hasSinhalaVoice
              ? `Ready: ${ttsStatus.voiceName} (${ttsStatus.voice?.lang})`
              : ttsStatus.supported
                ? "No Sinhala voice on this device. Install Sinhala in Android Speech Services to enable read-aloud, or use the Singlish guide."
                : "Speech synthesis is not supported in this browser."}
          </p>
        </section>

        {/* Speech Engine */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-2">
          <label
            htmlFor="stt-engine-select"
            className="block text-sm font-semibold text-[var(--text)]"
          >
            Speech-to-Text Engine
          </label>
          <select
            id="stt-engine-select"
            value={settings.sttEngine}
            onChange={(e) => update({ sttEngine: e.target.value })}
            className="min-h-11 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
          >
            <option value="">
              Auto ({health?.defaultEngine ?? "server default"})
            </option>
            {engines.map((eng) => (
              <option key={eng} value={eng}>
                {eng}
              </option>
            ))}
          </select>
        </section>

        {/* Live Listen (Hands-Free VAD) */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-4">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text)]">
            <AudioLines className="h-4 w-4 text-[var(--accent-primary)]" />
            <span>Live Listen (Hands-Free)</span>
          </div>

          <div className="space-y-1.5">
            <p className="text-xs font-semibold text-[var(--text-sec)]">
              Voice Detection Sensitivity
            </p>
            <div className="grid grid-cols-3 gap-2">
              {VAD_SENSITIVITIES.map((sens) => (
                <button
                  key={sens}
                  type="button"
                  onClick={() => update({ vadSensitivity: sens })}
                  className={`min-h-11 rounded-[var(--radius-pill)] text-xs font-semibold ${
                    settings.vadSensitivity === sens
                      ? "bg-[var(--cta-bg)] text-[var(--cta-text)]"
                      : "border border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)]"
                  }`}
                >
                  {VAD_SENSITIVITY_PRESETS[sens].shortLabel}
                </button>
              ))}
            </div>
            <p className="text-xs text-[var(--text-muted)]">
              {VAD_SENSITIVITY_PRESETS[settings.vadSensitivity].description}
            </p>
          </div>

          <div className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card-2)] p-3 text-xs leading-relaxed text-[var(--accent-focus)]">
            <p className="font-semibold">Engine Routing (Silero ONNX VAD)</p>
            <p className="mt-0.5 text-[var(--text-sec)]">
              When online, Hold-to-Record uses <span className="font-medium text-[var(--text)]">sinhaspeech-http</span> (Modal) while Live Listen routes locally detected Silero VAD chunks to <span className="font-medium text-[var(--text)]">gemini-flash-audio</span> to separate overlapping EN &amp; SI speech and save Modal credits. When offline, both route to on-device Whisper.
            </p>
          </div>
        </section>

        {/* Connectivity & Backend URL */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text)]">
            <Globe className="h-4 w-4 text-[var(--accent-primary)]" />
            <span>Connectivity &amp; Backend URL</span>
          </div>

          <div className="space-y-1.5">
            <p className="text-xs font-semibold text-[var(--text-sec)]">Routing Mode</p>
            <div className="grid grid-cols-3 gap-2">
              {CONNECTIVITY_MODES.map((mode) => (
                <button
                  key={mode.id}
                  type="button"
                  onClick={() => update({ connectivityMode: mode.id })}
                  className={`min-h-11 rounded-[var(--radius-pill)] text-xs font-semibold ${
                    settings.connectivityMode === mode.id
                      ? "bg-[var(--cta-bg)] text-[var(--cta-text)]"
                      : "border border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)]"
                  }`}
                >
                  {mode.label}
                </button>
              ))}
            </div>
            <p className="text-xs text-[var(--text-muted)]">
              Auto uses online engines when connected and falls back to on-device offline models when unreachable.
            </p>
          </div>

          <div className="space-y-1.5">
            <label
              htmlFor="api-base-url"
              className="block text-xs font-semibold text-[var(--text-sec)]"
            >
              API Base URL Override (Optional)
            </label>
            <input
              id="api-base-url"
              type="url"
              value={settings.apiBaseUrl}
              onChange={(e) => update({ apiBaseUrl: e.target.value })}
              placeholder={
                effectiveApiBase || "Same origin (/api/...) or https://sinhaline.vercel.app"
              }
              className="min-h-11 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
            />
            <p className="text-[11px] text-[var(--text-muted)]">
              Active endpoint:{" "}
              <span className="font-mono text-[var(--text-sec)]">
                {effectiveApiBase ? `${effectiveApiBase}/api/*` : "/api/* (same origin)"}
              </span>
            </p>
          </div>
        </section>

        {/* On-Device Offline Speech Model (Android filesDir/models) */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text)]">
              <Cpu className="h-4 w-4 text-[var(--accent-primary)]" />
              <span>Offline Speech Model (Whisper)</span>
            </div>
            <span
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                offlineOverview?.supported && !offlineOverview.activeModelValid
                  ? "bg-[var(--bg-card-2)] text-[var(--accent-alert)]"
                  : offlineOverview?.activeModelInstalled && offlineOverview.activeModelBackendReady
                    ? "bg-[var(--bg-card-2)] text-[var(--green)]"
                    : offlineOverview?.supported
                      ? "bg-[var(--bg-card-2)] text-[var(--accent-score)]"
                      : "bg-[var(--bg-card-2)] text-[var(--text-sec)]"
              }`}
            >
              {offlineOverview?.supported && !offlineOverview.activeModelValid
                ? "Invalid Format"
                : offlineOverview?.activeModelInstalled && offlineOverview.activeModelBackendReady
                  ? offlineOverview.loadedFilename
                    ? "Loaded"
                    : "Installed"
                  : offlineOverview?.supported
                    ? "Not Installed"
                    : "Android APK"}
            </span>
          </div>

          {!offlineOverview?.supported ? (
            <p className="text-xs leading-relaxed text-[var(--text-sec)]">
              On-device <span className="font-mono">whisper.cpp</span> runs in the Sinhaline Android app and loads quantized SinhaSpeech GGML/GGUF models from internal <span className="font-mono">filesDir/models/manifest.json</span>.
            </p>
          ) : (
            <div className="space-y-3">
              {offlineOverview.activeModel && (
                <div className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card-2)] p-3 text-xs space-y-1">
                  <p className="font-semibold text-[var(--text)]">
                    {offlineOverview.activeModel.name}
                  </p>
                  <p className="font-mono text-[11px] text-[var(--text-sec)]">
                    {offlineOverview.activeModel.filename}
                    {offlineOverview.activeModel.sizeBytes
                      ? ` · ${formatMb(offlineOverview.activeModel.sizeBytes)}`
                      : ""}
                  </p>
                  <p className="text-[11px] text-[var(--text-muted)]">
                    Status:{" "}
                    {!offlineOverview.activeModelValid
                      ? "Invalid file format — remove and import a valid GGML/GGUF model"
                      : offlineOverview.activeModelInstalled
                        ? offlineOverview.loadedFilename === offlineOverview.activeModel.filename
                          ? "Loaded in memory"
                          : "Installed on device"
                        : "File missing — import or download once"}
                  </p>
                </div>
              )}

              {sttManifestModels.length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                    Manifest STT Models ({sttManifestModels.length})
                  </p>
                  <div className="space-y-1.5">
                    {sttManifestModels.map((model) => {
                      const isActive = offlineOverview.activeModel?.id === model.id;
                      const matchedFile = offlineOverview.installedFiles.find(
                        (f) => f.filename === model.filename && f.sizeBytes > 0
                      );
                      const diskSize = matchedFile?.sizeBytes;
                      const isInstalledFile = Boolean(diskSize);
                      const isValidFile = matchedFile ? matchedFile.valid !== false : true;
                      const sizeLabel = formatMb(diskSize ?? model.sizeBytes);
                      return (
                        <div
                          key={model.id}
                          className={`flex items-center justify-between gap-2 rounded-[var(--radius-sm)] border p-2.5 text-xs ${
                            isActive
                              ? "border-[var(--accent-primary)] bg-[var(--bg-card-2)]"
                              : "border-[var(--border)] bg-[var(--bg-card)]"
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <p className="truncate font-semibold text-[var(--text)]">
                                {model.name}
                              </p>
                              {isActive && (
                                <span className="rounded-full bg-[var(--cta-bg)] px-2 py-0.5 text-[10px] font-semibold text-[var(--cta-text)]">
                                  Active
                                </span>
                              )}
                              <span
                                className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                                  isInstalledFile && !isValidFile
                                    ? "bg-[var(--bg-card-2)] text-[var(--accent-alert)]"
                                    : isInstalledFile
                                      ? "bg-[var(--bg-card-2)] text-[var(--green)]"
                                      : "bg-[var(--bg-card-2)] text-[var(--text-muted)]"
                                }`}
                              >
                                {isInstalledFile
                                  ? isValidFile
                                    ? "Installed"
                                    : "Invalid format"
                                  : "Not installed"}
                              </span>
                            </div>
                            <p className="mt-0.5 truncate font-mono text-[11px] text-[var(--text-muted)]">
                              {model.filename}
                              {sizeLabel ? ` · ${sizeLabel}` : ""}
                            </p>
                          </div>
                          {!isActive && isInstalledFile && isValidFile && (
                            <button
                              type="button"
                              disabled={Boolean(sttModelBusy)}
                              onClick={() => void handleSelectActiveSttModel(model)}
                              className="min-h-8 shrink-0 rounded-[var(--radius-xs)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2.5 text-[11px] font-semibold text-[var(--accent-primary)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                            >
                              Set active
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {!offlineOverview.activeModelValid && offlineOverview.activeModelInvalidReason && (
                <p className="rounded-[var(--radius-sm)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] p-2.5 text-xs text-[var(--accent-alert)]">
                  {offlineOverview.activeModelInvalidReason}
                </p>
              )}

              {!offlineOverview.activeModelBackendReady && offlineOverview.backendNote && (
                <p className="rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] p-2.5 text-xs text-[var(--accent-score)]">
                  {offlineOverview.backendNote}
                </p>
              )}

              {sttModelError && (
                <p className="rounded-[var(--radius-sm)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] p-2.5 text-xs text-[var(--accent-alert)]">
                  {sttModelError}
                </p>
              )}

              {sttModelBusy && (
                <div className="space-y-1 text-xs text-[var(--accent-primary)]">
                  <div className="flex items-center justify-between gap-2">
                    <p className="font-medium">
                      {sttModelBusy}
                      {sttDownloadPercent !== null ? ` (${sttDownloadPercent}%)` : ""}
                    </p>
                    {sttDownloading && (
                      <button
                        type="button"
                        onClick={() => void handleCancelDownloadModel()}
                        className="shrink-0 rounded-[var(--radius-xs)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2.5 py-1 text-[11px] font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)]"
                      >
                        Cancel
                      </button>
                    )}
                  </div>
                  {sttDownloadPercent !== null && (
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-card-2)]">
                      <div
                        className="h-full rounded-full bg-[var(--accent-primary)] transition-[width]"
                        style={{ width: `${Math.min(100, Math.max(0, sttDownloadPercent))}%` }}
                      />
                    </div>
                  )}
                </div>
              )}

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={Boolean(sttModelBusy)}
                  onClick={() => void handleImportModel()}
                  className="inline-flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-xs font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                >
                  <FolderOpen className="h-4 w-4" />
                  <span>Import .bin / .gguf</span>
                </button>

                {offlineOverview.activeModelInstalled && offlineOverview.activeModelBackendReady && (
                  <button
                    type="button"
                    disabled={Boolean(sttModelBusy)}
                    onClick={() => void handleLoadOrUnloadModel()}
                    className="inline-flex min-h-10 items-center justify-center rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-3 text-xs font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)] disabled:opacity-50"
                  >
                    {offlineOverview.loadedFilename ? "Unload RAM" : "Preload"}
                  </button>
                )}

                {offlineOverview.activeModel &&
                  Boolean(
                    getInstalledFileSize(
                      offlineOverview.installedFiles,
                      offlineOverview.activeModel.filename
                    )
                  ) && (
                  <button
                    type="button"
                    disabled={Boolean(sttModelBusy)}
                    onClick={() => void handleDeleteModel(offlineOverview.activeModel!)}
                    className="inline-flex min-h-10 items-center justify-center rounded-[var(--radius-pill)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] px-3 text-xs font-semibold text-[var(--accent-alert)] hover:bg-[var(--bg-card-2)] disabled:opacity-50"
                  >
                    Remove
                  </button>
                )}
              </div>

              <div className="flex gap-2">
                <input
                  type="url"
                  value={modelUrl}
                  onChange={(e) => setModelUrl(e.target.value)}
                  placeholder="https://.../ggml-sinhaspeech-small-q5_1.bin"
                  className="min-h-10 flex-1 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-xs text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
                />
                <button
                  type="button"
                  disabled={!modelUrl.trim() || Boolean(sttModelBusy)}
                  onClick={() => void handleDownloadModel()}
                  className="min-h-10 rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-3 text-xs font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)] disabled:opacity-50"
                >
                  Download
                </button>
              </div>
            </div>
          )}
        </section>

        {/* On-Device Offline Translation (Phrasebook + Pluggable NLLB / GGUF) */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-3">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-sm font-semibold text-[var(--text)]">
              <Cpu className="h-4 w-4 text-[var(--accent-primary)]" />
              <span>Offline Translation</span>
            </div>
            <span
              className={`rounded-full bg-[var(--bg-card-2)] px-2.5 py-0.5 text-[11px] font-semibold ${layer2BadgeColorClass}`}
            >
              {layer2BadgeLabel}
            </span>
          </div>

          <div className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card-2)] p-3 text-xs space-y-1">
            <p className="font-semibold text-[var(--text)]">
              Layer 1: Sinhala → Singlish + Sri Lanka Phrasebook
            </p>
            <p className="text-[11px] text-[var(--text-sec)]">
              Always ready offline for instant transliteration, preset phrases, prices, tuk-tuk &amp; directions.
            </p>
          </div>

          {!translateOverview?.supported ? (
            <p className="text-xs leading-relaxed text-[var(--text-sec)]">
              Layer 2 pluggable local models (<span className="font-mono">NLLB-200-distilled-600M</span> ONNX, fine-tuned <span className="font-mono">GGUF</span>, or <span className="font-mono">Experimental (LiteRT-LM)</span>) load from <span className="font-mono">filesDir/models/manifest.json</span> inside the Android APK.
            </p>
          ) : (
            <div className="space-y-2.5">
              <div className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-[var(--bg-card-2)] p-3 text-xs space-y-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <p className="font-semibold text-[var(--text)]">
                    Layer 2: {displayTranslateModel.name}
                  </p>
                  {layer2State === "coming-soon" && (
                    <span className="rounded-full border border-[var(--border-strong)] bg-[var(--bg-card)] px-2 py-0.5 text-[10px] font-semibold text-[var(--text-sec)]">
                      Runtime coming soon
                    </span>
                  )}
                  {layer2State === "incompatible" && (
                    <span className="rounded-full border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-alert)]">
                      Incompatible Model
                    </span>
                  )}
                </div>
                <p className="font-mono text-[11px] text-[var(--text-sec)]">
                  {displayTranslateModel.filename}
                  {displayTranslateModel.runtime
                    ? ` · ${(TRANSLATE_RUNTIME_LABELS as Record<string, string>)[displayTranslateModel.runtime] ?? displayTranslateModel.runtime}`
                    : ""}
                </p>
                <p className="text-[11px] text-[var(--text-muted)]">
                  Status:{" "}
                  {layer2State === "incompatible"
                    ? translateOverview.activeModelIncompatibleReason ??
                      `Runtime '${translateOverview.activeModel?.runtime}' is not supported in this build. Your file is kept on disk.`
                    : layer2State === "coming-soon"
                      ? "Runtime coming soon — NLLB-200 ONNX backend is not linked yet. Layer 1 phrasebook remains active."
                      : layer2State === "loaded"
                        ? "Loaded in memory"
                        : layer2State === "ready"
                          ? "Ready — installed in filesDir/models"
                          : "Not installed — Layer 1 phrasebook is active. Import a model file when ready."}
                </p>
              </div>

              {showComingSoonNllbOnnxSlot && (
                <div className="flex items-center justify-between gap-2 rounded-[var(--radius-sm)] border border-dashed border-[var(--border-strong)] bg-[var(--bg-card)] p-2.5 text-xs">
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <p className="truncate font-semibold text-[var(--text)]">
                        {DEFAULT_NLLB_ONNX_TRANSLATE_MODEL.name}
                      </p>
                      <span className="rounded-full bg-[var(--bg-card-2)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-score)]">
                        Coming soon
                      </span>
                    </div>
                    <p className="mt-0.5 truncate font-mono text-[11px] text-[var(--text-muted)]">
                      {DEFAULT_NLLB_ONNX_TRANSLATE_MODEL.filename} · {TRANSLATE_RUNTIME_LABELS["nllb-onnx"]}
                    </p>
                  </div>
                </div>
              )}

              {translateManifestModels.length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
                    Manifest Translation Models ({translateManifestModels.length})
                  </p>
                  <div className="space-y-1.5">
                    {translateManifestModels.map((model) => {
                      const isActive = translateOverview.activeModel?.id === model.id;
                      const diskSize = getInstalledFileSize(
                        translateOverview.installedFiles,
                        model.filename
                      );
                      const isInstalledFile = Boolean(diskSize);
                      const isComingSoon = isComingSoonTranslateRuntime(
                        model.runtime,
                        translateOverview.supportedRuntimes
                      );
                      const isIncompatible = model.compatibilityStatus === "incompatible";
                      const isRuntimeLinked = translateOverview.supportedRuntimes.includes(
                        model.runtime as never
                      );
                      const showActiveBadge = isActive && isInstalledFile && isRuntimeLinked && !isIncompatible;
                      const sizeLabel = formatMb(diskSize ?? model.sizeBytes);
                      return (
                        <div
                          key={model.id}
                          className={`flex items-center justify-between gap-2 rounded-[var(--radius-sm)] border p-2.5 text-xs ${
                            isActive
                              ? "border-[var(--accent-primary)] bg-[var(--bg-card-2)]"
                              : "border-[var(--border)] bg-[var(--bg-card)]"
                          }`}
                        >
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <p className="truncate font-semibold text-[var(--text)]">
                                {model.name}
                              </p>
                              {showActiveBadge && (
                                <span className="rounded-full bg-[var(--cta-bg)] px-2 py-0.5 text-[10px] font-semibold text-[var(--cta-text)]">
                                  Active
                                </span>
                              )}
                              {isIncompatible && (
                                <span className="rounded-full bg-[var(--bg-card-2)] px-2 py-0.5 text-[10px] font-semibold text-[var(--accent-alert)]">
                                  Incompatible Model
                                </span>
                              )}
                              {isComingSoon && (
                                <span className="rounded-full bg-[var(--bg-card-2)] px-2 py-0.5 text-[10px] font-semibold text-[var(--text-sec)]">
                                  Runtime coming soon
                                </span>
                              )}
                              <span
                                className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                                  isInstalledFile
                                    ? "bg-[var(--bg-card-2)] text-[var(--green)]"
                                    : "bg-[var(--bg-card-2)] text-[var(--text-muted)]"
                                }`}
                              >
                                {isInstalledFile ? "Installed" : "Not installed"}
                              </span>
                            </div>
                            <p className="mt-0.5 truncate font-mono text-[11px] text-[var(--text-muted)]">
                              {model.filename} · {(TRANSLATE_RUNTIME_LABELS as Record<string, string>)[model.runtime] ?? model.runtime}
                              {sizeLabel ? ` · ${sizeLabel}` : ""}
                            </p>
                          </div>
                          {!isActive && isInstalledFile && isRuntimeLinked && !isIncompatible && (
                            <button
                              type="button"
                              disabled={Boolean(translateModelBusy)}
                              onClick={() => void handleSelectActiveTranslateModel(model)}
                              className="min-h-8 shrink-0 rounded-[var(--radius-xs)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2.5 text-[11px] font-semibold text-[var(--accent-primary)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                            >
                              Set active
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {!translateOverview.nativeBackendReady &&
                translateOverview.backendNote &&
                layer2State !== "coming-soon" &&
                layer2State !== "incompatible" && (
                <p className="rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] p-2.5 text-xs text-[var(--text-sec)]">
                  {translateOverview.backendNote}
                </p>
              )}

              {translateModelError && (
                <p className="rounded-[var(--radius-sm)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] p-2.5 text-xs text-[var(--accent-alert)]">
                  {translateModelError}
                </p>
              )}

              {translateModelBusy && (
                <div className="space-y-1 text-xs text-[var(--accent-primary)]">
                  <div className="flex items-center justify-between gap-2">
                    <p className="font-medium">
                      {translateModelBusy}
                      {translateDownloadPercent !== null
                        ? ` (${translateDownloadPercent}%)`
                        : ""}
                    </p>
                    {translateDownloading && (
                      <button
                        type="button"
                        onClick={() => void handleCancelDownloadTranslateModel()}
                        className="shrink-0 rounded-[var(--radius-xs)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-2.5 py-1 text-[11px] font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)]"
                      >
                        Cancel
                      </button>
                    )}
                  </div>
                  {translateDownloadPercent !== null && (
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-card-2)]">
                      <div
                        className="h-full rounded-full bg-[var(--accent-primary)] transition-[width]"
                        style={{
                          width: `${Math.min(100, Math.max(0, translateDownloadPercent))}%`
                        }}
                      />
                    </div>
                  )}
                </div>
              )}

              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={Boolean(translateModelBusy)}
                  onClick={() => void handleImportTranslateModel()}
                  className="inline-flex min-h-10 flex-1 items-center justify-center gap-1.5 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-xs font-semibold text-[var(--text)] hover:bg-[var(--nav-active-bg)] disabled:opacity-50"
                >
                  <FolderOpen className="h-4 w-4" />
                  <span>Import NLLB / Experimental (.litertlm)</span>
                </button>

                {translateOverview.activeModelInstalled &&
                  translateOverview.activeRuntimeSupported && (
                    <button
                      type="button"
                      disabled={Boolean(translateModelBusy)}
                      onClick={() => void handleLoadOrUnloadTranslateModel()}
                      className="inline-flex min-h-10 items-center justify-center rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-3 text-xs font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)] disabled:opacity-50"
                    >
                      {translateOverview.loadedFilename ? "Unload RAM" : "Preload"}
                    </button>
                  )}

                {translateOverview.activeModel && translateOverview.activeModelInstalled && (
                  <button
                    type="button"
                    disabled={Boolean(translateModelBusy)}
                    onClick={() =>
                      void handleDeleteTranslateModel(translateOverview.activeModel!)
                    }
                    className="inline-flex min-h-10 items-center justify-center rounded-[var(--radius-pill)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] px-3 text-xs font-semibold text-[var(--accent-alert)] hover:bg-[var(--bg-card-2)] disabled:opacity-50"
                  >
                    Remove
                  </button>
                )}
              </div>

              <div className="flex gap-2">
                <input
                  type="url"
                  value={translateModelUrl}
                  onChange={(e) => setTranslateModelUrl(e.target.value)}
                  placeholder={`https://.../${displayTranslateModel.filename}`}
                  className="min-h-10 flex-1 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-xs text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
                />
                <button
                  type="button"
                  disabled={!translateModelUrl.trim() || Boolean(translateModelBusy)}
                  onClick={() => void handleDownloadTranslateModel()}
                  className="min-h-10 rounded-[var(--radius-pill)] bg-[var(--cta-bg)] px-3 text-xs font-semibold text-[var(--cta-text)] hover:bg-[var(--cta-hover)] disabled:opacity-50"
                >
                  Download
                </button>
              </div>
            </div>
          )}
        </section>

        {/* Display Preferences */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-4">
          <div className="flex items-center justify-between gap-3">
            <div>
              <p className="text-sm font-semibold text-[var(--text)]">
                Show Singlish Guide
              </p>
              <p className="text-xs text-[var(--text-sec)]">
                Show Latin phonetic guide under Sinhala replies so you can read them aloud
              </p>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={settings.showSinglish}
              onClick={() => update({ showSinglish: !settings.showSinglish })}
              className={`relative h-8 w-14 shrink-0 rounded-full transition ${
                settings.showSinglish ? "bg-[var(--accent-primary)]" : "bg-[var(--bg-card-2)] border border-[var(--border-strong)]"
              }`}
            >
              <span
                className={`block h-6 w-6 translate-y-1 rounded-full bg-white shadow-xs transition ${
                  settings.showSinglish ? "translate-x-7" : "translate-x-1"
                }`}
              />
            </button>
          </div>

          <div className="space-y-1.5">
            <p className="text-sm font-semibold text-[var(--text)]">Text Size</p>
            <div className="grid grid-cols-3 gap-2">
              {TEXT_SIZES.map((sz) => (
                <button
                  key={sz}
                  type="button"
                  onClick={() => update({ textSize: sz })}
                  className={`min-h-11 rounded-[var(--radius-pill)] text-sm font-semibold ${
                    settings.textSize === sz
                      ? "bg-[var(--cta-bg)] text-[var(--cta-text)]"
                      : "border border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)]"
                  }`}
                >
                  {sz}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-1.5">
            <p className="text-sm font-semibold text-[var(--text)]">
              Default Reply Tone
            </p>
            <div className="grid grid-cols-3 gap-2">
              {REGISTERS.map((reg) => (
                <button
                  key={reg}
                  type="button"
                  onClick={() => update({ defaultRegister: reg })}
                  className={`min-h-11 rounded-[var(--radius-pill)] text-xs font-semibold capitalize ${
                    settings.defaultRegister === reg
                      ? "bg-[var(--cta-bg)] text-[var(--cta-text)]"
                      : "border border-[var(--border)] bg-[var(--bg-card-2)] text-[var(--text-sec)]"
                  }`}
                >
                  {reg}
                </button>
              ))}
            </div>
          </div>
        </section>

        {/* Access Code */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-2">
          <div className="flex items-center gap-2">
            <Lock className="h-4 w-4 text-[var(--text-sec)]" />
            <label
              htmlFor="app-access-code"
              className="text-sm font-semibold text-[var(--text)]"
            >
              App Access Code {health?.accessCodeRequired ? "(Required)" : "(Optional)"}
            </label>
          </div>
          <input
            id="app-access-code"
            type="password"
            value={settings.accessCode}
            onChange={(e) => update({ accessCode: e.target.value })}
            placeholder="Enter code if server sets APP_ACCESS_CODE"
            className="min-h-11 w-full rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-3 text-sm text-[var(--text)] focus:border-[var(--accent-primary)] focus:outline-none"
          />
        </section>

        {/* Privacy & Clear Data */}
        <section className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--bg-card)] p-4 shadow-xs space-y-3">
          <p className="text-sm font-semibold text-[var(--text)]">
            On-Device Privacy
          </p>
          <p className="text-xs leading-relaxed text-[var(--text-sec)]">
            Conversations are saved only in this browser&apos;s localStorage. Audio clips are never stored on the server or on your phone.
          </p>

          {confirmClear ? (
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => {
                  setConfirmClear(false);
                  onClearAllData();
                }}
                className="min-h-12 flex-1 rounded-[var(--radius-pill)] bg-[var(--accent-alert)] text-sm font-semibold text-white"
              >
                Confirm Clear All Data
              </button>
              <button
                type="button"
                onClick={() => setConfirmClear(false)}
                className="min-h-12 rounded-[var(--radius-pill)] border border-[var(--border-strong)] bg-[var(--bg-card-2)] px-4 text-sm font-medium text-[var(--text-sec)]"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setConfirmClear(true)}
              className="flex min-h-12 w-full items-center justify-center gap-2 rounded-[var(--radius-pill)] border border-[var(--accent-alert)]/40 bg-[var(--bg-card)] text-sm font-semibold text-[var(--accent-alert)] hover:bg-[var(--bg-card-2)]"
            >
              <Trash2 className="h-4 w-4" />
              <span>Clear All Data</span>
            </button>
          )}
        </section>
        </div>
      </main>
    </div>
  );
}
