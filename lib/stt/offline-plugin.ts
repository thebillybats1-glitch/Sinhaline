import { registerPlugin, type PluginListenerHandle } from "@capacitor/core";

export interface InstalledModelFile {
  filename: string;
  sizeBytes: number;
  lastModifiedMs?: number;
  /** False when native magic-byte / header validation fails (e.g. raw PyTorch checkpoint) */
  valid?: boolean;
  /** Human-readable reason when `valid === false` */
  invalidReason?: string;
}

export interface OfflineSttStatusResult {
  /** True only when running inside the Capacitor Android app with the native plugin registered */
  supported: boolean;
  /** True when at least one native STT backend (`whisper.cpp` or `sherpa-onnx`) is linked */
  nativeBackendReady: boolean;
  /** True when `libsinhaline_whisper.so` (`whisper.cpp`) is compiled and linked */
  whisperCppReady?: boolean;
  /** True when `sherpa-onnx` AAR is linked */
  sherpaOnnxReady?: boolean;
  /** Supported STT runtime IDs linked in this APK (e.g. `["whisper-ggml"]`, `["sherpa-onnx"]`) */
  supportedRuntimes?: string[];
  /** Active/preferred native STT backend label */
  sttBackend?: string;
  /** Absolute path to Android `filesDir/models` */
  modelsDir: string;
  /** Raw JSON string read from `filesDir/models/manifest.json` (empty if not created yet) */
  manifestJson: string;
  /** Model binaries currently present inside `filesDir/models` */
  installedFiles: InstalledModelFile[];
  /** Currently loaded model ID in native memory, if any */
  loadedModelId: string | null;
  /** Currently loaded model filename in native memory, if any */
  loadedFilename: string | null;
  /** Optional diagnostic note (e.g. if whisper.cpp native stub is active) */
  backendNote?: string;
}

export interface SaveManifestOptions {
  manifestJson: string;
}

export interface DownloadModelOptions {
  url: string;
  filename: string;
  expectedSha256?: string;
  modelEntryJson?: string;
  setActive?: boolean;
}

export interface DownloadModelResult {
  filename: string;
  sizeBytes: number;
  sha256: string;
  path: string;
}

export interface ImportModelOptions {
  /** Optional target filename inside `filesDir/models/`; defaults to picked file's name */
  filename?: string;
  modelEntryJson?: string;
  setActive?: boolean;
}

export interface ImportModelResult {
  cancelled: boolean;
  filename?: string;
  sizeBytes?: number;
  sha256?: string;
  path?: string;
}

export interface DeleteModelOptions {
  filename: string;
  modelId?: string;
}

export interface LoadModelOptions {
  filename?: string;
  modelId?: string;
  threads?: number;
}

export interface LoadModelResult {
  loaded: boolean;
  modelId: string | null;
  filename: string;
  loadTimeMs: number;
}

export interface TranscribeWavOptions {
  /** Base64-encoded 16 kHz mono 16-bit PCM RIFF/WAVE audio */
  audioBase64: string;
  language?: string;
  threads?: number;
}

export interface TranscribeWavResult {
  text: string;
  latencyMs: number;
  sttDoneMs?: number;
  durationSec?: number;
  modelId?: string;
}

export interface ModelDownloadProgressEvent {
  filename: string;
  bytesDownloaded: number;
  totalBytes: number;
  percent: number;
}

export interface SinhalineOfflineSttPlugin {
  getStatus(): Promise<OfflineSttStatusResult>;
  saveManifest(options: SaveManifestOptions): Promise<{ ok: boolean }>;
  downloadModel(options: DownloadModelOptions): Promise<DownloadModelResult>;
  cancelDownload?(): Promise<{ cancelled?: boolean }>;
  importModel(options?: ImportModelOptions): Promise<ImportModelResult>;
  deleteModel(options: DeleteModelOptions): Promise<{ deleted: boolean }>;
  loadModel(options?: LoadModelOptions): Promise<LoadModelResult>;
  unloadModel(): Promise<{ unloaded: boolean }>;
  transcribeWav(options: TranscribeWavOptions): Promise<TranscribeWavResult>;
  addListener(
    eventName: "downloadProgress",
    listenerFunc: (event: ModelDownloadProgressEvent) => void
  ): Promise<PluginListenerHandle>;
}

const WEB_UNSUPPORTED_ERROR =
  "On-device whisper.cpp STT is only available inside the Sinhaline Capacitor Android app.";

const webFallbackPlugin: SinhalineOfflineSttPlugin = {
  async getStatus(): Promise<OfflineSttStatusResult> {
    return {
      supported: false,
      nativeBackendReady: false,
      modelsDir: "",
      manifestJson: "",
      installedFiles: [],
      loadedModelId: null,
      loadedFilename: null,
      backendNote: WEB_UNSUPPORTED_ERROR
    };
  },
  async saveManifest() {
    throw new Error(WEB_UNSUPPORTED_ERROR);
  },
  async downloadModel() {
    throw new Error(WEB_UNSUPPORTED_ERROR);
  },
  async cancelDownload() {
    return { cancelled: false };
  },
  async importModel() {
    throw new Error(WEB_UNSUPPORTED_ERROR);
  },
  async deleteModel() {
    throw new Error(WEB_UNSUPPORTED_ERROR);
  },
  async loadModel() {
    throw new Error(WEB_UNSUPPORTED_ERROR);
  },
  async unloadModel() {
    return { unloaded: false };
  },
  async transcribeWav() {
    throw new Error(WEB_UNSUPPORTED_ERROR);
  },
  async addListener() {
    return {
      remove: async () => {}
    };
  }
};

export const SinhalineOfflineStt = registerPlugin<SinhalineOfflineSttPlugin>(
  "SinhalineOfflineStt",
  {
    web: () => Promise.resolve(webFallbackPlugin)
  }
);
