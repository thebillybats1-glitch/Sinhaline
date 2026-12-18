import type {
  HistoryTurn,
  ReplyRegister,
  UserSlangEntry
} from "../../../shared/types.js";
import {
  createDefaultManifest,
  DEFAULT_NLLB_ONNX_TRANSLATE_MODEL,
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

export { DEFAULT_NLLB_ONNX_TRANSLATE_MODEL };

/**
 * Optional experimental LiteRT-LM model (Gemma 4 E2B IT).
 * Kept linked and available for manual import, but never seeded or recommended as default.
 */
export const DEFAULT_LITERT_LM_TRANSLATE_MODEL: OfflineModelEntry = {
  id: "gemma-4-e2b-it-litertlm",
  kind: "translate",
  runtime: "litert-lm",
  name: "Gemma 4 E2B IT — Experimental (LiteRT-LM)",
  filename: "gemma-4-E2B-it.litertlm",
  version: "gemma-4-e2b-it-cpu",
  quantization: "int4",
  language: "si-en"
};

export const COMING_SOON_TRANSLATE_RUNTIMES: readonly OfflineTranslateRuntime[] = [
  "nllb-onnx"
];

export const TRANSLATE_RUNTIME_LABELS: Record<OfflineTranslateRuntime, string> = {
  "nllb-ct2": "NLLB-200 CTranslate2",
  "nllb-onnx": "NLLB-200 ONNX",
  "gguf-llm": "llama.cpp GGUF",
  "litert-lm": "Experimental (LiteRT-LM)"
};

export type Layer2TranslateState =
  | "loaded"
  | "ready"
  | "incompatible"
  | "coming-soon"
  | "phrasebook-active";

export function isComingSoonTranslateRuntime(
  runtime: string,
  supportedRuntimes: readonly OfflineTranslateRuntime[] = []
): boolean {
  if (!isTranslateRuntime(runtime)) return false;
  return (
    COMING_SOON_TRANSLATE_RUNTIMES.includes(runtime) &&
    !supportedRuntimes.includes(runtime)
  );
}

/**
 * Selects the default Layer 2 translation model based on linked runtimes,
 * keeping NLLB-200 ONNX as the primary default and never steering users toward
 * Gemma / LiteRT-LM (which remains optional & experimental).
 */
export function resolveDefaultTranslateModel(
  supportedRuntimes: readonly OfflineTranslateRuntime[] = []
): OfflineModelEntry {
  const priorityOrder: readonly OfflineTranslateRuntime[] = [
    "nllb-onnx",
    "nllb-ct2",
    "gguf-llm"
  ];
  for (const rt of priorityOrder) {
    if (supportedRuntimes.includes(rt)) {
      switch (rt) {
        case "nllb-onnx":
          return DEFAULT_NLLB_ONNX_TRANSLATE_MODEL;
        case "nllb-ct2":
          return DEFAULT_NLLB_TRANSLATE_MODEL;
        case "gguf-llm":
          return DEFAULT_GGUF_TRANSLATE_MODEL;
      }
    }
  }
  return DEFAULT_NLLB_ONNX_TRANSLATE_MODEL;
}

/**
 * Manifest migration on startup:
 * - If the stored manifest has an active translate model whose runtime is not
 *   currently supported (and not a planned coming-soon runtime like `nllb-onnx`),
 *   marks that entry `compatibilityStatus: "incompatible"` with a one-line
 *   explanation while preserving the entry and any file on disk.
 * - If a previously incompatible model's runtime is now supported, clears the
 *   incompatible flag.
 * - Never crashes or silently deletes user files.
 */
export function migrateLegacyTranslateManifest(
  manifest: OfflineModelManifest,
  opts?: {
    supportedRuntimes?: readonly OfflineTranslateRuntime[];
    installedFiles?: readonly InstalledModelFile[];
  }
): { manifest: OfflineModelManifest; migrated: boolean } {
  const supported = opts?.supportedRuntimes ?? [];
  const activeTranslate = getActiveModel(manifest, "translate");
  if (!activeTranslate) {
    return { manifest, migrated: false };
  }

  let migrated = false;
  const nextModels = manifest.models.map((entry) => {
    if (entry.kind !== "translate") return entry;

    const isSupported =
      isTranslateRuntime(entry.runtime) && supported.includes(entry.runtime);
    const isComingSoon = isComingSoonTranslateRuntime(entry.runtime, supported);

    if (entry.id === activeTranslate.id && !isSupported && !isComingSoon) {
      const reason = `Runtime '${entry.runtime}' is not supported in this build. Your file is kept on disk; import an NLLB ONNX model or remove it.`;
      if (
        entry.compatibilityStatus !== "incompatible" ||
        entry.incompatibleReason !== reason
      ) {
        migrated = true;
        return {
          ...entry,
          compatibilityStatus: "incompatible" as const,
          incompatibleReason: reason
        };
      }
      return entry;
    }

    if (
      (isSupported || isComingSoon) &&
      (entry.compatibilityStatus === "incompatible" || entry.incompatibleReason)
    ) {
      migrated = true;
      const {
        compatibilityStatus: _status,
        incompatibleReason: _reason,
        ...rest
      } = entry;
      return rest;
    }

    return entry;
  });

  if (!migrated) {
    return { manifest, migrated: false };
  }

  return {
    manifest: {
      ...manifest,
      models: nextModels
    },
    migrated: true
  };
}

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
  activeRuntimeSupported: boolean;
  activeRuntimeComingSoon: boolean;
  activeModelIncompatible: boolean;
  activeModelIncompatibleReason?: string;
  layer2State: Layer2TranslateState;
  defaultModel: OfflineModelEntry;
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
  if (lower.endsWith(".ct2")) return "nllb-ct2";
  return "nllb-onnx";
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
      const activeModel = getActiveModel(manifest, "translate");
      return {
        supported: false,
        nativeBackendReady: false,
        supportedRuntimes: [],
        activeRuntimeSupported: false,
        activeRuntimeComingSoon: Boolean(
          activeModel && isComingSoonTranslateRuntime(activeModel.runtime, [])
        ),
        activeModelIncompatible: false,
        layer2State: "phrasebook-active",
        defaultModel: resolveDefaultTranslateModel([]),
        modelsDir: "",
        manifest,
        activeModel,
        activeModelInstalled: false,
        installedFiles: [],
        loadedModelId: null,
        loadedFilename: null,
        loadedRuntime: null
      };
    }

    const supportedRuntimes = status.supportedRuntimes ?? [];

    let manifest: OfflineModelManifest;
    try {
      manifest = status.manifestJson
        ? parseOfflineManifest(status.manifestJson)
        : createDefaultManifest();
    } catch {
      manifest = createDefaultManifest();
    }

    const migration = migrateLegacyTranslateManifest(manifest, {
      supportedRuntimes,
      installedFiles: status.installedFiles
    });
    manifest = migration.manifest;
    if (migration.migrated && status.manifestJson) {
      await this.plugin
        .saveManifest({ manifestJson: serializeOfflineManifest(manifest) })
        .catch(() => {});
    }

    const activeModel = getActiveModel(manifest, "translate");
    const activeModelInstalled = Boolean(
      activeModel &&
        status.installedFiles.some(
          (f) => f.filename === activeModel.filename && f.sizeBytes > 0
        )
    );
    const activeRuntimeSupported = Boolean(
      status.nativeBackendReady &&
        activeModel &&
        isTranslateRuntime(activeModel.runtime) &&
        supportedRuntimes.includes(activeModel.runtime)
    );
    const activeRuntimeComingSoon = Boolean(
      activeModel &&
        !activeRuntimeSupported &&
        isComingSoonTranslateRuntime(activeModel.runtime, supportedRuntimes)
    );
    const activeModelIncompatible = Boolean(
      activeModel &&
        !activeRuntimeSupported &&
        !activeRuntimeComingSoon &&
        (activeModel.compatibilityStatus === "incompatible" || activeModelInstalled)
    );
    const activeModelIncompatibleReason = activeModelIncompatible
      ? activeModel?.incompatibleReason ??
        `Runtime '${activeModel?.runtime}' is not supported in this build. Your file is kept on disk.`
      : undefined;

    let layer2State: Layer2TranslateState;
    if (activeModelIncompatible) {
      layer2State = "incompatible";
    } else if (activeRuntimeComingSoon) {
      layer2State = "coming-soon";
    } else if (activeModelInstalled && activeRuntimeSupported) {
      layer2State =
        status.loadedFilename && status.loadedFilename === activeModel?.filename
          ? "loaded"
          : "ready";
    } else {
      layer2State = "phrasebook-active";
    }

    return {
      supported: status.supported,
      nativeBackendReady: status.nativeBackendReady,
      supportedRuntimes,
      activeRuntimeSupported,
      activeRuntimeComingSoon,
      activeModelIncompatible,
      activeModelIncompatibleReason,
      layer2State,
      defaultModel: resolveDefaultTranslateModel(supportedRuntimes),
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
    if (!overview.activeRuntimeSupported) return false;
    if (overview.activeModelIncompatible || overview.activeRuntimeComingSoon) return false;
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
    if (!isTranslateRuntime(overview.activeModel.runtime)) {
      throw new Error(
        `Unsupported offline translation runtime: ${overview.activeModel.runtime}`
      );
    }
    const runtime: OfflineTranslateRuntime = overview.activeModel.runtime;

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
    const initialOverview = await this.getOverview();
    const targetEntry = params.entry ?? initialOverview.defaultModel;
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
