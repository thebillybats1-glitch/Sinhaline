import type {
  HistoryTurn,
  ReplyRegister,
  UserSlangEntry
} from "../../../shared/types.js";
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
} from "../../stt/offline-manifest.js";
import type {
  DownloadModelResult,
  ImportModelResult,
  InstalledModelFile,
  ModelDownloadProgressEvent
} from "../../stt/offline-plugin.js";
import {
  SinhalineOfflineTranslate,
  type OfflineTranslateRuntime,
  type OfflineTranslateStatusResult,
  type SearchUserSlangOptions,
  type SinhalineOfflineTranslatePlugin,
  type UpsertUserSlangOptions
} from "./offline-translate-plugin.js";
import {
  deleteUserSlangEntry,
  formatCombinedSlangHintsForPrompt,
  formatSpeakerContextPrompt,
  hydrateUserSlangEntries,
  listUserSlangEntries,
  searchCombinedSlang,
  searchUserSlangEntries,
  upsertUserSlangEntry
} from "./colombo-slang.js";

/**
 * Default pre-trained NLLB-200-distilled-600M quantized model slot in `filesDir/models/manifest.json`.
 * Swappable later with a fine-tuned Singlish/Sinhala GGUF or ONNX model via `manifest.json`
 * with zero TypeScript code changes.
 */
export const DEFAULT_NLLB_TRANSLATE_MODEL: OfflineModelEntry = {
  id: "nllb-200-distilled-600m-int8",
  kind: "translate",
  runtime: "nllb-ct2",
  name: "NLLB-200 Distilled 600M (INT8, SI↔EN)",
  filename: "nllb-200-distilled-600m-int8.ct2",
  version: "pretrained-int8",
  quantization: "int8",
  language: "si-en",
  sourceRepo: "facebook/nllb-200-distilled-600M"
};

export const DEFAULT_GGUF_TRANSLATE_MODEL: OfflineModelEntry = {
  id: "sinhaline-singlish-q4_k_m",
  kind: "translate",
  runtime: "gguf-llm",
  name: "Sinhaline Fine-Tuned Singlish Translator (GGUF Q4_K_M)",
  filename: "sinhaline-singlish-q4_k_m.gguf",
  version: "custom-q4_k_m",
  quantization: "q4_k_m",
  language: "si-en"
};

export const DEFAULT_LITERT_LM_TRANSLATE_MODEL: OfflineModelEntry = {
  id: "gemma-4-e2b-it-litertlm",
  kind: "translate",
  runtime: "litert-lm",
  name: "Gemma 4 E2B IT (LiteRT-LM CPU, SI↔EN)",
  filename: "gemma-4-E2B-it.litertlm",
  version: "gemma-4-e2b-it-cpu",
  quantization: "int4",
  language: "si-en"
};

export const TRANSLATE_RUNTIME_LABELS: Record<OfflineTranslateRuntime, string> = {
  "nllb-ct2": "NLLB-200 CTranslate2",
  "nllb-onnx": "NLLB-200 ONNX",
  "gguf-llm": "llama.cpp GGUF",
  "litert-lm": "LiteRT-LM"
};

export interface OfflineModelTranslator {
  readonly id: string;
  isReady(): Promise<boolean>;
  translateSiToEn(
    text: string,
    opts?: {
      conversationNote?: string;
      history?: HistoryTurn[];
      slangHints?: string;
    }
  ): Promise<{
    englishText: string;
    latencyMs: number;
    translateDoneMs?: number;
    modelId?: string;
  }>;
  translateEnToSi(
    text: string,
    register: ReplyRegister,
    opts?: {
      conversationNote?: string;
      history?: HistoryTurn[];
      slangHints?: string;
    }
  ): Promise<{
    sinhalaText: string;
    latencyMs: number;
    translateDoneMs?: number;
    modelId?: string;
  }>;
}

export interface OfflineTranslateOverview {
  supported: boolean;
  nativeBackendReady: boolean;
  supportedRuntimes: OfflineTranslateRuntime[];
  modelsDir: string;
  manifest: OfflineModelManifest;
  activeModel: OfflineModelEntry | null;
  activeModelInstalled: boolean;
  installedFiles: InstalledModelFile[];
  loadedModelId: string | null;
  loadedFilename: string | null;
  loadedRuntime: OfflineTranslateRuntime | null;
  backendNote?: string;
}

export function inferTranslateRuntimeFromFilename(
  filename: string
): OfflineTranslateRuntime {
  const lower = filename.toLowerCase();
  if (
    lower.endsWith(".litertlm") ||
    lower.includes("litertlm") ||
    lower.includes("litert-lm") ||
    lower.includes("litert_lm")
  ) {
    return "litert-lm";
  }
  if (lower.endsWith(".gguf")) return "gguf-llm";
  if (lower.endsWith(".onnx") || lower.includes("onnx")) return "nllb-onnx";
  return "nllb-ct2";
}

export function isTranslateRuntime(
  runtime: string
): runtime is OfflineTranslateRuntime {
  return (
    runtime === "nllb-onnx" ||
    runtime === "nllb-ct2" ||
    runtime === "gguf-llm" ||
    runtime === "litert-lm"
  );
}

export class CapacitorOfflineModelTranslator implements OfflineModelTranslator {
  readonly id = "offline-model" as const;
  private readonly plugin: SinhalineOfflineTranslatePlugin;
  private loadPromise: Promise<{
    model: OfflineModelEntry;
    runtime: OfflineTranslateRuntime;
  }> | null = null;

  constructor(
    plugin: SinhalineOfflineTranslatePlugin = SinhalineOfflineTranslate
  ) {
    this.plugin = plugin;
  }

  async getOverview(): Promise<OfflineTranslateOverview> {
    let status: OfflineTranslateStatusResult;
    try {
      status = await this.plugin.getStatus();
    } catch {
      const manifest = createDefaultManifest();
      return {
        supported: false,
        nativeBackendReady: false,
        supportedRuntimes: [],
        modelsDir: "",
        manifest,
        activeModel: getActiveModel(manifest, "translate"),
        activeModelInstalled: false,
        installedFiles: [],
        loadedModelId: null,
        loadedFilename: null,
        loadedRuntime: null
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

    const activeModel = getActiveModel(manifest, "translate");
    const activeModelInstalled = Boolean(
      activeModel &&
        status.installedFiles.some(
          (f) => f.filename === activeModel.filename && f.sizeBytes > 0
        )
    );

    return {
      supported: status.supported,
      nativeBackendReady: status.nativeBackendReady,
      supportedRuntimes: status.supportedRuntimes ?? [],
      modelsDir: status.modelsDir,
      manifest,
      activeModel,
      activeModelInstalled,
      installedFiles: status.installedFiles,
      loadedModelId: status.loadedModelId,
      loadedFilename: status.loadedFilename,
      loadedRuntime: status.loadedRuntime,
      backendNote: status.backendNote
    };
  }

  async isReady(): Promise<boolean> {
    const overview = await this.getOverview();
    if (!overview.supported || !overview.nativeBackendReady) return false;
    if (!overview.activeModel || !overview.activeModelInstalled) return false;
    if (!isTranslateRuntime(overview.activeModel.runtime)) return false;
    if (
      overview.supportedRuntimes.length > 0 &&
      !overview.supportedRuntimes.includes(overview.activeModel.runtime)
    ) {
      return false;
    }
    return true;
  }

  async ensureLoaded(): Promise<{
    model: OfflineModelEntry;
    runtime: OfflineTranslateRuntime;
  }> {
    if (this.loadPromise) {
      return this.loadPromise;
    }
    const task = this.ensureLoadedInternal().finally(() => {
      if (this.loadPromise === task) {
        this.loadPromise = null;
      }
    });
    this.loadPromise = task;
    return task;
  }

  private async ensureLoadedInternal(): Promise<{
    model: OfflineModelEntry;
    runtime: OfflineTranslateRuntime;
  }> {
    const overview = await this.getOverview();
    if (!overview.supported || !overview.nativeBackendReady) {
      throw new Error(
        overview.backendNote || "Native offline translation runtime is not ready."
      );
    }
    if (!overview.activeModel || !overview.activeModelInstalled) {
      throw new Error("No offline translation model is installed in filesDir/models.");
    }
    const runtime: OfflineTranslateRuntime = isTranslateRuntime(
      overview.activeModel.runtime
    )
      ? overview.activeModel.runtime
      : "nllb-ct2";

    if (
      overview.loadedFilename !== overview.activeModel.filename ||
      overview.loadedModelId !== overview.activeModel.id
    ) {
      await this.plugin.loadModel({
        modelId: overview.activeModel.id,
        filename: overview.activeModel.filename,
        runtime
      });
    }

    return { model: overview.activeModel, runtime };
  }

  private async buildContextPrompt(
    text: string,
    opts?: {
      conversationNote?: string;
      history?: HistoryTurn[];
      slangHints?: string;
    }
  ): Promise<string | undefined> {
    const parts: string[] = [];
    const note = opts?.conversationNote?.trim();
    if (note) {
      parts.push(`Conversation Note: ${note}`);
    }
    const speakerCtx = formatSpeakerContextPrompt(opts?.history, 2);
    if (speakerCtx) {
      parts.push(speakerCtx);
    }
    const slangHints =
      opts?.slangHints?.trim() ||
      (await formatCombinedSlangHintsForPrompt(text, 4).catch(() => ""));
    if (slangHints) {
      parts.push(slangHints);
    }
    return parts.length > 0 ? parts.join("\n\n") : undefined;
  }

  async translateSiToEn(
    text: string,
    opts?: {
      conversationNote?: string;
      history?: HistoryTurn[];
      slangHints?: string;
    }
  ): Promise<{
    englishText: string;
    latencyMs: number;
    translateDoneMs?: number;
    modelId?: string;
  }> {
    const { model, runtime } = await this.ensureLoaded();
    const isNllb = runtime === "nllb-ct2" || runtime === "nllb-onnx";
    const contextPrompt = await this.buildContextPrompt(text, opts);
    const res = await this.plugin.translate({
      text,
      sourceLang: isNllb ? "sin_Sinh" : "si",
      targetLang: isNllb ? "eng_Latn" : "en",
      contextPrompt
    });
    const englishText = (res.translatedText ?? "").trim();
    if (!englishText) {
      throw new Error("Offline translation model returned empty English text.");
    }
    return {
      englishText,
      latencyMs: res.latencyMs,
      translateDoneMs: res.translateDoneMs ?? Date.now(),
      modelId: res.modelId ?? model.id
    };
  }

  async translateEnToSi(
    text: string,
    register: ReplyRegister,
    opts?: {
      conversationNote?: string;
      history?: HistoryTurn[];
      slangHints?: string;
    }
  ): Promise<{
    sinhalaText: string;
    latencyMs: number;
    translateDoneMs?: number;
    modelId?: string;
  }> {
    const { model, runtime } = await this.ensureLoaded();
    const isNllb = runtime === "nllb-ct2" || runtime === "nllb-onnx";
    const contextPrompt = await this.buildContextPrompt(text, opts);
    const res = await this.plugin.translate({
      text,
      sourceLang: isNllb ? "eng_Latn" : "en",
      targetLang: isNllb ? "sin_Sinh" : "si",
      register,
      contextPrompt
    });
    const sinhalaText = (res.translatedText ?? "").trim();
    if (!sinhalaText) {
      throw new Error("Offline translation model returned empty Sinhala text.");
    }
    return {
      sinhalaText,
      latencyMs: res.latencyMs,
      translateDoneMs: res.translateDoneMs ?? Date.now(),
      modelId: res.modelId ?? model.id
    };
  }
}

export class OfflineTranslateModelManager {
  private readonly plugin: SinhalineOfflineTranslatePlugin;
  private readonly translator: CapacitorOfflineModelTranslator;

  constructor(
    plugin: SinhalineOfflineTranslatePlugin = SinhalineOfflineTranslate
  ) {
    this.plugin = plugin;
    this.translator = new CapacitorOfflineModelTranslator(plugin);
  }

  getTranslator(): CapacitorOfflineModelTranslator {
    return this.translator;
  }

  async getOverview(): Promise<OfflineTranslateOverview> {
    return this.translator.getOverview();
  }

  async saveManifest(manifest: OfflineModelManifest): Promise<void> {
    await this.plugin.saveManifest({
      manifestJson: serializeOfflineManifest(manifest)
    });
  }

  async setActiveTranslateModel(modelId: string): Promise<OfflineModelManifest> {
    const overview = await this.getOverview();
    const exists = overview.manifest.models.some(
      (m) => m.id === modelId && m.kind === "translate"
    );
    if (!exists) {
      throw new Error(`Translation model "${modelId}" was not found in manifest.`);
    }
    const next: OfflineModelManifest = {
      ...overview.manifest,
      activeTranslateModelId: modelId
    };
    await this.saveManifest(next);
    await this.plugin.unloadModel().catch(() => {});
    return next;
  }

  async downloadTranslateModel(params: {
    url: string;
    entry?: OfflineModelEntry;
    setActive?: boolean;
    onProgress?: (event: ModelDownloadProgressEvent) => void;
  }): Promise<DownloadModelResult> {
    const targetEntry = params.entry ?? DEFAULT_NLLB_TRANSLATE_MODEL;
    if (!isSafeModelFilename(targetEntry.filename)) {
      throw new Error(`Unsafe model filename: ${targetEntry.filename}`);
    }
    const listener = params.onProgress
      ? await this.plugin.addListener("downloadProgress", params.onProgress)
      : null;

    try {
      const result = await this.plugin.downloadModel({
        url: params.url.trim(),
        filename: targetEntry.filename,
        expectedSha256: targetEntry.sha256,
        modelEntryJson: JSON.stringify(targetEntry),
        setActive: params.setActive ?? true
      });

      const overview = await this.getOverview();
      const updated: OfflineModelEntry = {
        ...targetEntry,
        downloadUrl: params.url.trim(),
        sizeBytes: result.sizeBytes,
        sha256: result.sha256 || targetEntry.sha256,
        installedAt: new Date().toISOString()
      };
      const nextManifest = upsertManifestModel(overview.manifest, updated, {
        setActive: params.setActive ?? true
      });
      await this.saveManifest(nextManifest);
      return result;
    } finally {
      await listener?.remove().catch(() => {});
    }
  }

  async importTranslateModel(params?: {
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
    const runtime =
      params?.entry?.runtime && isTranslateRuntime(params.entry.runtime)
        ? params.entry.runtime
        : inferTranslateRuntimeFromFilename(res.filename);
    const baseName = res.filename.replace(/\.(litertlm|gguf|onnx|ct2|bin|zip)$/i, "");
    const defaultQuantization =
      runtime === "gguf-llm" ? "q4_k_m" : runtime === "litert-lm" ? "int4" : "int8";
    const entry: OfflineModelEntry = {
      id:
        params?.entry?.id ??
        `translate-${baseName.toLowerCase().replace(/[^a-z0-9_-]+/g, "-")}`,
      kind: "translate",
      runtime,
      name: params?.entry?.name ?? res.filename,
      filename: res.filename,
      version: params?.entry?.version ?? "sideloaded",
      quantization: params?.entry?.quantization ?? defaultQuantization,
      language: "si-en",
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

  async deleteTranslateModel(model: OfflineModelEntry): Promise<void> {
    await this.plugin.deleteModel({
      filename: model.filename,
      modelId: model.id
    });
    const overview = await this.getOverview();
    const nextManifest = removeManifestModel(overview.manifest, model.id);
    await this.saveManifest(nextManifest);
  }

  async loadActiveModel(): Promise<void> {
    await this.translator.ensureLoaded();
  }

  async unloadModel(): Promise<void> {
    await this.plugin.unloadModel();
  }

  async cancelDownload(): Promise<void> {
    if (typeof this.plugin.cancelDownload === "function") {
      await this.plugin.cancelDownload();
    }
  }

  async upsertUserSlang(options: UpsertUserSlangOptions): Promise<UserSlangEntry> {
    if (typeof this.plugin.upsertUserSlang === "function") {
      const res = await this.plugin.upsertUserSlang(options);
      upsertUserSlangEntry({
        id: res.entry.id,
        sinhala: res.entry.sinhala,
        singlish: res.entry.singlish,
        variants: res.entry.variants,
        english: res.entry.english,
        register: res.entry.register,
        context: res.entry.context,
        updatedAt: res.entry.updatedAt
      });
      return res.entry;
    }
    return upsertUserSlangEntry({
      id: options.id,
      sinhala: options.sinhala ?? "",
      singlish: options.singlish ?? "",
      variants: options.variants ?? "",
      english: options.english,
      register: options.register ?? "casual",
      context: options.context ?? ""
    });
  }

  async searchUserSlang(options: SearchUserSlangOptions): Promise<UserSlangEntry[]> {
    if (typeof this.plugin.searchUserSlang === "function") {
      const res = await this.plugin.searchUserSlang(options);
      return res.entries;
    }
    if (options.includeBuiltIn) {
      const combined = await searchCombinedSlang(options.query, {
        limit: options.limit ?? 10
      });
      return combined.map((hit) => ({
        id: hit.entry.id,
        sinhala: hit.entry.sinhala,
        singlish: hit.entry.singlish,
        variants: hit.entry.singlishVariants.join(" "),
        english: hit.entry.english,
        register: hit.entry.register,
        context: hit.entry.context,
        source: hit.source,
        score: hit.score
      }));
    }
    const hits = await searchUserSlangEntries(options.query, {
      limit: options.limit ?? 10
    });
    return hits.map((hit) => ({
      id: hit.entry.id,
      sinhala: hit.entry.sinhala,
      singlish: hit.entry.singlish,
      variants: hit.entry.singlishVariants.join(" "),
      english: hit.entry.english,
      register: hit.entry.register,
      context: hit.entry.context,
      source: "user-slang",
      score: hit.score
    }));
  }

  async listUserSlang(limit = 200): Promise<UserSlangEntry[]> {
    if (typeof this.plugin.listUserSlang === "function") {
      const res = await this.plugin.listUserSlang({ limit });
      hydrateUserSlangEntries(res.entries);
      return res.entries;
    }
    return listUserSlangEntries(limit);
  }

  async deleteUserSlang(id: string): Promise<boolean> {
    deleteUserSlangEntry(id);
    if (typeof this.plugin.deleteUserSlang === "function") {
      const res = await this.plugin.deleteUserSlang({ id });
      return res.deleted;
    }
    return true;
  }
}
