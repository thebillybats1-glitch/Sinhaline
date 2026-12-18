import {
  createDefaultManifest,
  getActiveModel,
  isSafeModelFilename,
  parseOfflineManifest,
  removeManifestModel,
  serializeOfflineManifest,
  upsertManifestModel,
  type OfflineModelEntry,
  type OfflineModelManifest
} from "./offline-manifest.js";
import {
  SinhalineOfflineStt,
  type DownloadModelResult,
  type ImportModelResult,
  type InstalledModelFile,
  type ModelDownloadProgressEvent,
  type OfflineSttStatusResult,
  type SinhalineOfflineSttPlugin
} from "./offline-plugin.js";
import {
  type SpeechToText,
  SttError,
  type TranscribeOptions,
  type TranscribeResult
} from "./types.js";

/**
 * Browser-safe Uint8Array -> base64 encoder (no Node `Buffer` dependency).
 */
export function uint8ArrayToBase64(bytes: Uint8Array): string {
  if (bytes.byteLength === 0) return "";
  const chunkSize = 0x8000;
  const parts: string[] = [];
  for (let i = 0; i < bytes.byteLength; i += chunkSize) {
    const slice = bytes.subarray(i, Math.min(i + chunkSize, bytes.byteLength));
    parts.push(String.fromCharCode(...slice));
  }
  const binary = parts.join("");
  if (typeof btoa === "function") {
    return btoa(binary);
  }
  // Fallback for Node environments without global btoa
  return Buffer.from(bytes).toString("base64");
}

export interface OfflineSttOverview {
  supported: boolean;
  nativeBackendReady: boolean;
  whisperCppReady: boolean;
  sherpaOnnxReady: boolean;
  activeModelBackendReady: boolean;
  activeModelValid: boolean;
  activeModelInvalidReason?: string;
  modelsDir: string;
  manifest: OfflineModelManifest;
  activeModel: OfflineModelEntry | null;
  activeModelInstalled: boolean;
  installedFiles: InstalledModelFile[];
  loadedModelId: string | null;
  loadedFilename: string | null;
  backendNote?: string;
}

export interface NativeWhisperAdapterConfig {
  plugin?: SinhalineOfflineSttPlugin;
  name?: string;
  /** Number of CPU threads for whisper.cpp (default: let native plugin choose optimal big-core count) */
  threads?: number;
  /** Default ISO-639-1 language code passed to whisper.cpp (default `"si"`) */
  defaultLanguage?: string;
}

/**
 * Swappable on-device STT engine implementing `SpeechToText` (`id: "whisper-native"`).
 * Backed by the `SinhalineOfflineStt` Capacitor Android plugin running `whisper.cpp`
 * against a quantized GGML/GGUF model loaded from Android `filesDir/models/`.
 */
export class NativeWhisperAdapter implements SpeechToText {
  readonly id = "whisper-native" as const;
  readonly name: string;
  private readonly plugin: SinhalineOfflineSttPlugin;
  private readonly threads?: number;
  private readonly defaultLanguage: string;
  private loadPromise: Promise<void> | null = null;

  constructor(config: NativeWhisperAdapterConfig = {}) {
    this.plugin = config.plugin ?? SinhalineOfflineStt;
    this.name = config.name ?? "On-Device Whisper (SinhaSpeech)";
    this.threads = config.threads;
    this.defaultLanguage = config.defaultLanguage ?? "si";
  }

  async getOverview(): Promise<OfflineSttOverview> {
    let status: OfflineSttStatusResult;
    try {
      status = await this.plugin.getStatus();
    } catch {
      return {
        supported: false,
        nativeBackendReady: false,
        whisperCppReady: false,
        sherpaOnnxReady: false,
        activeModelBackendReady: false,
        activeModelValid: false,
        modelsDir: "",
        manifest: createDefaultManifest(),
        activeModel: getActiveModel(createDefaultManifest(), "stt"),
        activeModelInstalled: false,
        installedFiles: [],
        loadedModelId: null,
        loadedFilename: null
      };
    }

    let manifest: OfflineModelManifest;
    try {
      manifest = status.manifestJson
        ? parseOfflineManifest(status.manifestJson)
        : createDefaultManifest();
    } catch {
      manifest = createDefaultManifest();
    }

    const activeModel = getActiveModel(manifest, "stt");
    const activeInstalledFile = activeModel
      ? status.installedFiles.find(
          (f) => f.filename === activeModel.filename && f.sizeBytes > 0
        )
      : undefined;
    const activeModelValid = activeInstalledFile
      ? activeInstalledFile.valid !== false
      : true;
    const activeModelInstalled = Boolean(activeInstalledFile && activeModelValid);

    const whisperCppReady = status.whisperCppReady ?? status.nativeBackendReady;
    const sherpaOnnxReady = status.sherpaOnnxReady ?? false;
    const activeModelBackendReady =
      activeModel?.runtime === "whisper-ggml"
        ? whisperCppReady
        : status.nativeBackendReady;

    return {
      supported: status.supported,
      nativeBackendReady: status.nativeBackendReady,
      whisperCppReady,
      sherpaOnnxReady,
      activeModelBackendReady,
      activeModelValid,
      activeModelInvalidReason: activeInstalledFile?.invalidReason,
      modelsDir: status.modelsDir,
      manifest,
      activeModel,
      activeModelInstalled,
      installedFiles: status.installedFiles,
      loadedModelId: status.loadedModelId,
      loadedFilename: status.loadedFilename,
      backendNote: status.backendNote
    };
  }

  async isReady(): Promise<boolean> {
    const overview = await this.getOverview();
    return (
      overview.supported &&
      overview.activeModelBackendReady &&
      overview.activeModelInstalled &&
      overview.activeModelValid
    );
  }

  async ensureModelLoaded(): Promise<void> {
    if (this.loadPromise) {
      return this.loadPromise;
    }
    const task = this.ensureModelLoadedInternal().finally(() => {
      if (this.loadPromise === task) {
        this.loadPromise = null;
      }
    });
    this.loadPromise = task;
    return task;
  }

  private async ensureModelLoadedInternal(): Promise<void> {
    const overview = await this.getOverview();
    if (!overview.supported) {
      throw new SttError(
        "On-device Whisper STT is only available inside the Android app.",
        { code: "SERVER_ERROR", engineId: this.id }
      );
    }
    if (!overview.activeModelBackendReady) {
      throw new SttError(
        overview.backendNote ||
          "Native whisper.cpp library is not built into this APK yet.",
        { code: "SERVER_ERROR", engineId: this.id }
      );
    }
    if (!overview.activeModelValid) {
      throw new SttError(
        overview.activeModelInvalidReason ||
          "Active Whisper model file has an invalid binary format. Remove it and import a valid GGML/GGUF model.",
        { code: "BAD_REQUEST", engineId: this.id }
      );
    }
    if (!overview.activeModel || !overview.activeModelInstalled) {
      throw new SttError(
        "No offline Whisper model is installed in app storage yet. Download or import one in Settings.",
        { code: "BAD_REQUEST", engineId: this.id }
      );
    }
    if (
      overview.loadedFilename === overview.activeModel.filename &&
      overview.loadedModelId === overview.activeModel.id
    ) {
      return;
    }

    await this.plugin.loadModel({
      modelId: overview.activeModel.id,
      filename: overview.activeModel.filename,
      threads: this.threads
    });
  }

  async transcribe(
    audio: Uint8Array,
    mimeType: string,
    opts?: TranscribeOptions
  ): Promise<TranscribeResult> {
    if (audio.byteLength === 0) {
      throw new SttError("Empty audio buffer passed to NativeWhisperAdapter.", {
        code: "BAD_REQUEST",
        engineId: this.id
      });
    }

    const cleanMime = mimeType.toLowerCase().split(";")[0]?.trim() ?? "";
    if (
      cleanMime &&
      cleanMime !== "audio/wav" &&
      cleanMime !== "audio/wave" &&
      cleanMime !== "audio/x-wav"
    ) {
      throw new SttError(
        `NativeWhisperAdapter expects 16 kHz mono audio/wav, got "${mimeType}".`,
        { code: "UNSUPPORTED_FORMAT", engineId: this.id }
      );
    }

    const startedAt = performance.now();
    try {
      await this.ensureModelLoaded();
      const audioBase64 = uint8ArrayToBase64(audio);
      const language = this.defaultLanguage;

      const res = await this.plugin.transcribeWav({
        audioBase64,
        language,
        threads: this.threads
      });

      return {
        text: (res.text ?? "").trim(),
        latencyMs:
          typeof res.latencyMs === "number" && res.latencyMs >= 0
            ? Math.round(res.latencyMs)
            : Math.round(performance.now() - startedAt),
        durationSec: res.durationSec
      };
    } catch (err) {
      if (err instanceof SttError) throw err;
      throw new SttError(
        `On-device Whisper failed: ${err instanceof Error ? err.message : String(err)}`,
        {
          code: "SERVER_ERROR",
          engineId: this.id,
          cause: err
        }
      );
    }
  }
}

/**
 * Manages model manifest entries and `filesDir/models/` lifecycle
 * (download, sideload import, activate/swap, load/unload, delete).
 */
export class OfflineSttModelManager {
  private readonly plugin: SinhalineOfflineSttPlugin;
  private readonly adapter: NativeWhisperAdapter;

  constructor(plugin: SinhalineOfflineSttPlugin = SinhalineOfflineStt) {
    this.plugin = plugin;
    this.adapter = new NativeWhisperAdapter({ plugin });
  }

  getAdapter(): NativeWhisperAdapter {
    return this.adapter;
  }

  async getOverview(): Promise<OfflineSttOverview> {
    return this.adapter.getOverview();
  }

  async saveManifest(manifest: OfflineModelManifest): Promise<void> {
    await this.plugin.saveManifest({
      manifestJson: serializeOfflineManifest(manifest)
    });
  }

  async setActiveSttModel(modelId: string): Promise<OfflineModelManifest> {
    const overview = await this.getOverview();
    const exists = overview.manifest.models.some(
      (m) => m.id === modelId && m.kind === "stt"
    );
    if (!exists) {
      throw new Error(`Model "${modelId}" was not found in manifest.`);
    }
    const next: OfflineModelManifest = {
      ...overview.manifest,
      activeSttModelId: modelId
    };
    await this.saveManifest(next);
    await this.plugin.unloadModel().catch(() => {});
    return next;
  }

  async downloadSttModel(params: {
    url: string;
    entry: OfflineModelEntry;
    setActive?: boolean;
    onProgress?: (event: ModelDownloadProgressEvent) => void;
  }): Promise<DownloadModelResult> {
    if (!isSafeModelFilename(params.entry.filename)) {
      throw new Error(`Unsafe model filename: ${params.entry.filename}`);
    }
    const listener = params.onProgress
      ? await this.plugin.addListener("downloadProgress", params.onProgress)
      : null;

    try {
      const result = await this.plugin.downloadModel({
        url: params.url.trim(),
        filename: params.entry.filename,
        expectedSha256: params.entry.sha256,
        modelEntryJson: JSON.stringify(params.entry),
        setActive: params.setActive ?? true
      });

      const overview = await this.getOverview();
      const updatedEntry: OfflineModelEntry = {
        ...params.entry,
        downloadUrl: params.url.trim(),
        sizeBytes: result.sizeBytes,
        sha256: result.sha256 || params.entry.sha256,
        installedAt: new Date().toISOString()
      };
      const nextManifest = upsertManifestModel(overview.manifest, updatedEntry, {
        setActive: params.setActive ?? true
      });
      await this.saveManifest(nextManifest);
      return result;
    } finally {
      await listener?.remove().catch(() => {});
    }
  }

  async importSttModel(params?: {
    entry?: Partial<OfflineModelEntry>;
    setActive?: boolean;
  }): Promise<ImportModelResult> {
    const res = await this.plugin.importModel({
      filename: params?.entry?.filename,
      modelEntryJson: params?.entry ? JSON.stringify(params.entry) : undefined,
      setActive: params?.setActive ?? true
    });

    if (res.cancelled || !res.filename) {
      return res;
    }

    const overview = await this.getOverview();
    const baseName = res.filename.replace(/\.(bin|gguf)$/i, "");
    const entry: OfflineModelEntry = {
      id: params?.entry?.id ?? `custom-${baseName.toLowerCase().replace(/[^a-z0-9_-]+/g, "-")}`,
      kind: "stt",
      runtime: "whisper-ggml",
      name: params?.entry?.name ?? res.filename,
      filename: res.filename,
      version: params?.entry?.version ?? "sideloaded",
      quantization: params?.entry?.quantization ?? inferQuantizationFromFilename(res.filename),
      language: params?.entry?.language ?? "si",
      sizeBytes: res.sizeBytes,
      sha256: res.sha256,
      sourceRepo: params?.entry?.sourceRepo,
      installedAt: new Date().toISOString()
    };

    const nextManifest = upsertManifestModel(overview.manifest, entry, {
      setActive: params?.setActive ?? true
    });
    await this.saveManifest(nextManifest);
    return res;
  }

  async deleteSttModel(model: OfflineModelEntry): Promise<void> {
    await this.plugin.deleteModel({
      filename: model.filename,
      modelId: model.id
    });
    const overview = await this.getOverview();
    const nextManifest = removeManifestModel(overview.manifest, model.id);
    await this.saveManifest(nextManifest);
  }

  async loadActiveModel(threads?: number): Promise<void> {
    const overview = await this.getOverview();
    if (!overview.activeModel) {
      throw new Error("No active STT model in manifest.");
    }
    await this.plugin.loadModel({
      modelId: overview.activeModel.id,
      filename: overview.activeModel.filename,
      threads
    });
  }

  async unloadModel(): Promise<void> {
    await this.plugin.unloadModel();
  }

  async cancelDownload(): Promise<void> {
    if (typeof this.plugin.cancelDownload === "function") {
      await this.plugin.cancelDownload();
    }
  }
}

export function inferQuantizationFromFilename(filename: string): string {
  const match = filename.toLowerCase().match(/(q4_0|q4_1|q4_k_m|q5_0|q5_1|q8_0|f16|fp16)/);
  return match ? match[1]! : "custom";
}
