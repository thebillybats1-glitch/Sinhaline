import { registerPlugin, type PluginListenerHandle } from "@capacitor/core";
import type { ReplyRegister, UserSlangEntry } from "../../../shared/types.js";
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
  translateDoneMs?: number;
  modelId?: string;
  runtime?: OfflineTranslateRuntime;
}

export interface UpsertUserSlangOptions {
  id?: string;
  sinhala?: string;
  singlish?: string;
  variants?: string;
  english: string;
  register?: ReplyRegister;
  context?: string;
}

export interface SearchUserSlangOptions {
  query: string;
  limit?: number;
  includeBuiltIn?: boolean;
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
  upsertUserSlang?(options: UpsertUserSlangOptions): Promise<{ entry: UserSlangEntry }>;
  searchUserSlang?(options: SearchUserSlangOptions): Promise<{ entries: UserSlangEntry[] }>;
  listUserSlang?(options?: { limit?: number }): Promise<{ entries: UserSlangEntry[] }>;
  deleteUserSlang?(options: { id: string }): Promise<{ deleted: boolean }>;
  addListener(
    eventName: "downloadProgress",
    listenerFunc: (event: ModelDownloadProgressEvent) => void
  ): Promise<PluginListenerHandle>;
}

const WEB_UNSUPPORTED_ERROR =
  "On-device neural translation models (NLLB-200 / GGUF / LiteRT-LM) run inside the Sinhaline Capacitor Android app. Rule-based Singlish & phrasebook fallback remains active on web.";

const webUserSlangStore = new Map<string, UserSlangEntry>();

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
  async upsertUserSlang(options: UpsertUserSlangOptions) {
    const id = options.id?.trim() || `usr_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    const entry: UserSlangEntry = {
      id,
      sinhala: (options.sinhala ?? "").trim(),
      singlish: (options.singlish ?? "").trim(),
      variants: (options.variants ?? "").trim(),
      english: options.english.trim(),
      register: options.register ?? "casual",
      context: (options.context ?? "").trim(),
      source: "user-slang",
      score: 1.5,
      updatedAt: Date.now()
    };
    webUserSlangStore.set(id, entry);
    return { entry };
  },
  async searchUserSlang(options: SearchUserSlangOptions) {
    const q = options.query.trim().toLowerCase();
    const limit = Math.max(1, options.limit ?? 10);
    const all = Array.from(webUserSlangStore.values()).sort(
      (a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0)
    );
    if (!q) {
      return { entries: all.slice(0, limit) };
    }
    const tokens = q.split(/\s+/).filter(Boolean);
    const hits = all.filter((entry) => {
      const hay = `${entry.sinhala} ${entry.singlish} ${entry.variants} ${entry.english} ${entry.context}`.toLowerCase();
      return tokens.some((tok) => hay.includes(tok));
    });
    return { entries: hits.slice(0, limit) };
  },
  async listUserSlang(options?: { limit?: number }) {
    const limit = Math.max(1, options?.limit ?? 200);
    const all = Array.from(webUserSlangStore.values()).sort(
      (a, b) => (b.updatedAt ?? 0) - (a.updatedAt ?? 0)
    );
    return { entries: all.slice(0, limit) };
  },
  async deleteUserSlang(options: { id: string }) {
    return { deleted: webUserSlangStore.delete(options.id.trim()) };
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
