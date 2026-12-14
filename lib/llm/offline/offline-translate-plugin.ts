import { registerPlugin, type PluginListenerHandle } from "@capacitor/core";
import type { OfflineModelRuntime } from "../../stt/offline-manifest.js";
import type {
  DeleteModelOptions,
  DownloadModelOptions,
  DownloadModelResult,
  ImportModelOptions,
  ImportModelResult,
  InstalledModelFile,
  LoadModelOptions,
  LoadModelResult,
  ModelDownloadProgressEvent,
  SaveManifestOptions
} from "../../stt/offline-plugin.js";

export type OfflineTranslateRuntime = Exclude<OfflineModelRuntime, "whisper-ggml">;

export interface OfflineTranslateStatusResult {
  supported: boolean;
  nativeBackendReady: boolean;
  supportedRuntimes: OfflineTranslateRuntime[];
  modelsDir: string;
  manifestJson: string;
  installedFiles: InstalledModelFile[];
  loadedModelId: string | null;
  loadedFilename: string | null;
  loadedRuntime: OfflineTranslateRuntime | null;
  backendNote?: string;
}

export interface NativeTranslateOptions {
  text: string;
  /** e.g. "sin_Sinh" / "eng_Latn" for NLLB, or "si" / "en" for GGUF */
  sourceLang: string;
  targetLang: string;
  register?: "casual" | "polite" | "formal";
  contextPrompt?: string;
}

export interface NativeTranslateResult {
  translatedText: string;
  latencyMs: number;
  modelId?: string;
  runtime?: OfflineTranslateRuntime;
}

export interface SinhalineOfflineTranslatePlugin {
  getStatus(): Promise<OfflineTranslateStatusResult>;
  saveManifest(options: SaveManifestOptions): Promise<{ ok: boolean }>;
  downloadModel(options: DownloadModelOptions): Promise<DownloadModelResult>;
  cancelDownload?(): Promise<{ cancelled?: boolean }>;
  importModel(options?: ImportModelOptions): Promise<ImportModelResult>;
  deleteModel(options: DeleteModelOptions): Promise<{ deleted: boolean }>;
  loadModel(options?: LoadModelOptions & { runtime?: OfflineTranslateRuntime }): Promise<LoadModelResult>;
  unloadModel(): Promise<{ unloaded: boolean }>;
  translate(options: NativeTranslateOptions): Promise<NativeTranslateResult>;
  addListener(
    eventName: "downloadProgress",
    listenerFunc: (event: ModelDownloadProgressEvent) => void
  ): Promise<PluginListenerHandle>;
}

const WEB_UNSUPPORTED_ERROR =
  "On-device neural translation models (NLLB-200 / GGUF / LiteRT-LM) run inside the Sinhaline Capacitor Android app. Rule-based Singlish & phrasebook fallback remains active on web.";

const webFallbackPlugin: SinhalineOfflineTranslatePlugin = {
  async getStatus(): Promise<OfflineTranslateStatusResult> {
    return {
      supported: false,
      nativeBackendReady: false,
      supportedRuntimes: [],
      modelsDir: "",
      manifestJson: "",
      installedFiles: [],
      loadedModelId: null,
      loadedFilename: null,
      loadedRuntime: null,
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
  async translate() {
    throw new Error(WEB_UNSUPPORTED_ERROR);
  },
  async addListener() {
    return {
      remove: async () => {}
    };
  }
};

export const SinhalineOfflineTranslate =
  registerPlugin<SinhalineOfflineTranslatePlugin>("SinhalineOfflineTranslate", {
    web: () => Promise.resolve(webFallbackPlugin)
  });
