import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  CapacitorOfflineModelTranslator,
  containsSinhalaScript,
  DEFAULT_GGUF_TRANSLATE_MODEL,
  DEFAULT_LITERT_LM_TRANSLATE_MODEL,
  DEFAULT_NLLB_ONNX_TRANSLATE_MODEL,
  DEFAULT_NLLB_TRANSLATE_MODEL,
  extractGlossaryHints,
  isComingSoonTranslateRuntime,
  LlmError,
  matchEnglishPhrase,
  matchSinhalaPhrase,
  migrateLegacyTranslateManifest,
  OfflineTranslateModelManager,
  OfflineTranslationPipeline,
  resolveDefaultTranslateModel,
  translateAndSuggestWithFallback,
  transliterateSinhalaToSinglish,
  type LlmClient,
  type OfflineTranslateStatusResult,
  type SinhalineOfflineTranslatePlugin
} from "../lib/llm/index.js";
import {
  createDefaultManifest,
  serializeOfflineManifest,
  upsertManifestModel
} from "../lib/stt/offline-manifest.js";
import {
  ToSinhalaResponseSchema,
  TranslateAndSuggestResponseSchema
} from "../shared/schemas.js";
import {
  toSinhalaHybrid,
  translateAndSuggestHybrid
} from "../src/lib/hybrid-client.js";
import { createOfflineTranslateProvider } from "../src/lib/offline-translate.js";

function createMockTranslatePlugin(
  overrides: Partial<OfflineTranslateStatusResult> = {}
): {
  plugin: SinhalineOfflineTranslatePlugin;
  state: OfflineTranslateStatusResult;
} {
  const manifestWithNllb = upsertManifestModel(
    createDefaultManifest(),
    DEFAULT_NLLB_TRANSLATE_MODEL,
    { setActive: true }
  );

  const state: OfflineTranslateStatusResult = {
    supported: true,
    nativeBackendReady: true,
    supportedRuntimes: ["nllb-ct2", "nllb-onnx", "gguf-llm"],
    modelsDir: "/data/user/0/lk.sinhaline.app/files/models",
    manifestJson: serializeOfflineManifest(manifestWithNllb),
    installedFiles: [
      {
        filename: DEFAULT_NLLB_TRANSLATE_MODEL.filename,
        sizeBytes: 615_000_000
      }
    ],
    loadedModelId: null,
    loadedFilename: null,
    loadedRuntime: null,
    ...overrides
  };

  const plugin: SinhalineOfflineTranslatePlugin = {
    getStatus: vi.fn(async () => ({ ...state, installedFiles: [...state.installedFiles] })),
    saveManifest: vi.fn(async ({ manifestJson }) => {
      state.manifestJson = manifestJson;
      return { ok: true };
    }),
    downloadModel: vi.fn(async ({ filename }) => {
      state.installedFiles = [
        ...state.installedFiles.filter((f) => f.filename !== filename),
        { filename, sizeBytes: 615_000_000 }
      ];
      return {
        filename,
        sizeBytes: 615_000_000,
        sha256: "c".repeat(64),
        path: `${state.modelsDir}/${filename}`
      };
    }),
    importModel: vi.fn(async ({ filename }) => {
      const target = filename ?? "sinhaline-singlish-v2-q4_k_m.gguf";
      state.installedFiles = [
        ...state.installedFiles.filter((f) => f.filename !== target),
        { filename: target, sizeBytes: 980_000_000 }
      ];
      return {
        cancelled: false,
        filename: target,
        sizeBytes: 980_000_000,
        sha256: "d".repeat(64),
        path: `${state.modelsDir}/${target}`
      };
    }),
    deleteModel: vi.fn(async ({ filename }) => {
      state.installedFiles = state.installedFiles.filter((f) => f.filename !== filename);
      if (state.loadedFilename === filename) {
        state.loadedFilename = null;
        state.loadedModelId = null;
        state.loadedRuntime = null;
      }
      return { deleted: true };
    }),
    loadModel: vi.fn(async (opts) => {
      const filename = opts?.filename ?? DEFAULT_NLLB_TRANSLATE_MODEL.filename;
      const modelId = opts?.modelId ?? DEFAULT_NLLB_TRANSLATE_MODEL.id;
      state.loadedFilename = filename;
      state.loadedModelId = modelId;
      state.loadedRuntime = opts?.runtime ?? "nllb-ct2";
      return {
        loaded: true,
        modelId,
        filename,
        loadTimeMs: 510
      };
    }),
    unloadModel: vi.fn(async () => {
      state.loadedFilename = null;
      state.loadedModelId = null;
      state.loadedRuntime = null;
      return { unloaded: true };
    }),
    translate: vi.fn(async ({ sourceLang, targetLang }) => ({
      translatedText:
        targetLang === "eng_Latn" || targetLang === "en"
          ? "It is five hundred rupees to Colombo Fort."
          : "කොළඹ කොටුවට රුපියල් පන්සීයයි.",
      latencyMs: 240,
      modelId: state.loadedModelId ?? DEFAULT_NLLB_TRANSLATE_MODEL.id,
      runtime: state.loadedRuntime ?? (sourceLang === "sin_Sinh" ? "nllb-ct2" : "gguf-llm")
    })),
    addListener: vi.fn(async () => ({ remove: async () => {} }))
  };

  return { plugin, state };
}

describe("Rule-based Sinhala -> Singlish transliteration", () => {
  it("transliterates vowels, consonants, pillam, hal kirima, sanyaka, anusvara, and rakaransaya", () => {
    expect(containsSinhalaScript("මේක කීයද?")).toBe(true);
    expect(containsSinhalaScript("Hello 123")).toBe(false);

    expect(transliterateSinhalaToSinglish("මේක කීයද?")).toBe("meeka keeyada?");
    expect(transliterateSinhalaToSinglish("හරි, යමු.")).toBe("hari, yamu.");
    expect(transliterateSinhalaToSinglish("සිංහල")).toBe("sinhala");
    expect(transliterateSinhalaToSinglish("හොඳයි")).toBe("hondayi");
    expect(transliterateSinhalaToSinglish("කොළඹ")).toBe("kolamba");
    expect(transliterateSinhalaToSinglish("ප්‍රධාන")).toBe("pradhaana");
    expect(transliterateSinhalaToSinglish("මීටරේට යන්න")).toBe("meetareeta yanna");
  });

  it("maps long vowel signs (ේ, ෝ) and rephaya (ර + ් + ZWJ + consonant) accurately", () => {
    expect(transliterateSinhalaToSinglish("තේ")).toBe("thee");
    expect(transliterateSinhalaToSinglish("කෝපි")).toBe("koopi");
    expect(transliterateSinhalaToSinglish("රෝහල")).toBe("roohala");
    expect(transliterateSinhalaToSinglish("කර\u0DCA\u200Dම")).toBe("karma");
    expect(transliterateSinhalaToSinglish("ධර\u0DCA\u200Dමය")).toBe("dharmaya");
    expect(transliterateSinhalaToSinglish("කාර\u0DCA\u200Dයාලය")).toBe("kaaryaalaya");
    expect(transliterateSinhalaToSinglish("සූර\u0DCA\u200Dය")).toBe("soorya");
  });

  it("preserves English loanwords and digits inside Singlish sentences", () => {
    expect(transliterateSinhalaToSinglish("මේ bus එක 500 ක් වෙනවද?")).toBe(
      "mee bus eka 500 k wenawada?"
    );
  });
});

describe("Offline Sri Lanka phrasebook & glossary", () => {
  it("matches exact and colloquial Sinhala phrases across presets", () => {
    const meter = matchSinhalaPhrase("මීටරේට යන්න පුළුවන්ද?");
    expect(meter?.exact).toBe(true);
    expect(meter?.entry.english).toBe("Can we go by the meter?");
    expect(meter?.entry.category).toBe("tuktuk");

    const price = matchSinhalaPhrase("මේක කීයද");
    expect(price?.entry.english).toBe("How much is this?");

    const spice = matchSinhalaPhrase("මිරිස් අඩුවෙන්");
    expect(spice?.entry.category).toBe("cafe");
  });

  it("matches fuzzy Singlish token input against phrasebook Singlish entries", () => {
    const fuzzyStop = matchSinhalaPhrase("methanin nawaththanna karunaakaralaa");
    expect(fuzzyStop).not.toBeNull();
    expect(fuzzyStop?.exact).toBe(false);
    expect(fuzzyStop?.entry.id).toBe("tt_stop_here");

    const fuzzyWater = matchSinhalaPhrase("wathura bothalayak denna");
    expect(fuzzyWater).not.toBeNull();
    expect(fuzzyWater?.entry.id).toBe("cafe_water");
  });

  it("matches bi-directional English phrases for offline replies", () => {
    const stop = matchEnglishPhrase("stop here");
    expect(stop?.entry.sinhala).toBe("කරුණාකරලා මෙතනින් නවත්තන්න.");

    const bill = matchEnglishPhrase("bill please");
    expect(bill?.entry.sinhala).toBe("බිල ගේන්න පුළුවන්ද?");
  });

  it("extracts Sri Lankan number and currency glossary terms", () => {
    const hints = extractGlossaryHints("කොටුවට රුපියල් පන්සීයයි");
    const englishTerms = hints.matches.map((m) => m.english);
    expect(englishTerms).toContain("rupees");
    expect(englishTerms).toContain("500");
    expect(englishTerms).toContain("to Fort");
  });
});

describe("Two-layer OfflineTranslationPipeline & pluggable local model swap", () => {
  it("returns Zod-valid phrasebook and Singlish fallback responses with zero model", async () => {
    const pipeline = new OfflineTranslationPipeline();

    // Known phrasebook utterance
    const known = await pipeline.translateAndSuggest({
      sinhalaText: "මීටරේට යන්න පුළුවන්ද?",
      history: []
    });
    expect(TranslateAndSuggestResponseSchema.safeParse(known).success).toBe(true);
    expect(known.translationEngine).toBe("offline-rules");
    expect(known.englishText).toBe("Can we go by the meter?");
    expect(known.suggestedReplies.length).toBeGreaterThanOrEqual(2);

    // Unseen Sinhala sentence with price + location keywords
    const unseen = await pipeline.translateAndSuggest({
      sinhalaText: "ගාල්ලට යන්න රුපියල් දෙදාහයි",
      history: [],
      conversationNote: "Tuk-tuk ride"
    });
    expect(TranslateAndSuggestResponseSchema.safeParse(unseen).success).toBe(true);
    expect(unseen.isUncertain).toBe(true);
    expect(unseen.englishText).toContain("Singlish:");
    expect(unseen.englishText).toContain("2,000");

    // Live Listen bilingual [SI] + [EN] tags
    const bilingual = await pipeline.translateAndSuggest({
      sinhalaText: "[SI] මේක කීයද?\n[EN] Wait one second",
      history: []
    });
    expect(bilingual.englishText).toContain("Sinhala: How much is this?");
    expect(bilingual.englishText).toContain("English: Wait one second");

    // Offline reply generation via phrasebook
    const reply = await pipeline.toSinhala({
      englishText: "Please stop here",
      register: "polite",
      history: []
    });
    expect(ToSinhalaResponseSchema.safeParse(reply).success).toBe(true);
    expect(reply.sinhalaText).toBe("කරුණාකරලා මෙතනින් නවත්තන්න.");
  });

  it("uses pre-trained NLLB-200 model when installed and swaps to fine-tuned GGUF with zero code changes", async () => {
    const { plugin } = createMockTranslatePlugin();
    const manager = new OfflineTranslateModelManager(plugin);
    const translator = manager.getTranslator();
    const pipeline = new OfflineTranslationPipeline({ modelTranslator: translator });

    // 1. Pre-trained NLLB-200-distilled-600M (uses sin_Sinh -> eng_Latn)
    const nllbOut = await pipeline.translateAndSuggest({
      sinhalaText: "කොළඹ කොටුවට රුපියල් පන්සීයයි",
      history: []
    });
    expect(nllbOut.translationEngine).toBe("offline-model");
    expect(nllbOut.englishText).toBe("It is five hundred rupees to Colombo Fort.");
    expect(plugin.translate).toHaveBeenLastCalledWith(
      expect.objectContaining({
        sourceLang: "sin_Sinh",
        targetLang: "eng_Latn"
      })
    );

    // 2. Sideload a fine-tuned GGUF Singlish model via manifest — zero code changes
    await manager.importTranslateModel({ setActive: true });
    const overview = await manager.getOverview();
    expect(overview.activeModel?.runtime).toBe("gguf-llm");
    expect(overview.activeModel?.filename).toBe("sinhaline-singlish-v2-q4_k_m.gguf");

    const ggufOut = await pipeline.translateAndSuggest({
      sinhalaText: "කොළඹ කොටුවට රුපියල් පන්සීයයි",
      history: []
    });
    expect(ggufOut.translationEngine).toBe("offline-model");
    expect(plugin.translate).toHaveBeenLastCalledWith(
      expect.objectContaining({
        sourceLang: "si",
        targetLang: "en"
      })
    );

    // 3. Offline En -> Si through local model auto-generates Singlish guide
    const enToSi = await pipeline.toSinhala({
      englishText: "Five hundred rupees to Fort",
      register: "polite",
      history: []
    });
    expect(enToSi.translationEngine).toBe("offline-model");
    expect(enToSi.sinhalaText).toBe("කොළඹ කොටුවට රුපියල් පන්සීයයි.");
    expect(enToSi.singlishText).toContain("kolamba");
  });

  it("falls back automatically from online LLM / API to offline pipeline when unreachable", async () => {
    const failingClient: LlmClient = {
      provider: "gemini",
      model: "gemini-3.5-flash-lite",
      generateJson: vi.fn(async () => {
        throw new LlmError("Network down", {
          code: "NETWORK_ERROR",
          provider: "gemini"
        });
      })
    };

    const serverFallback = await translateAndSuggestWithFallback(failingClient, {
      sinhalaText: "කොහෙද යන්නේ?",
      history: []
    });
    expect(serverFallback.translationEngine).toBe("offline-rules");
    expect(serverFallback.englishText).toBe("Where are you going?");

    // Client-side hybrid router automatically falls back to offline pipeline on fetch error
    const provider = createOfflineTranslateProvider(new OfflineTranslationPipeline());
    const hybridFallback = await translateAndSuggestHybrid({
      sinhalaText: "බිල ගේන්න පුළුවන්ද?",
      history: [],
      isOnline: true,
      connectivityMode: "auto",
      onlineTranslateFn: async () => {
        throw new TypeError("Failed to fetch");
      },
      offlineTranslateProvider: provider
    });
    expect(hybridFallback.translationEngine).toBe("offline-rules");
    expect(hybridFallback.englishText).toBe("Could I get the bill, please?");

    const hybridReply = await toSinhalaHybrid({
      englishText: "Thank you",
      register: "polite",
      history: [],
      isOnline: false,
      connectivityMode: "auto",
      offlineTranslateProvider: provider
    });
    expect(hybridReply.sinhalaText).toBe("බොහොම ස්තූතියි.");
  });

  it("includes Android offline translate plugin and registers both native plugins in MainActivity", () => {
    const pluginPath = path.resolve(
      "android/app/src/main/java/lk/sinhaline/app/translate/SinhalineOfflineTranslatePlugin.kt"
    );
    expect(fs.existsSync(pluginPath)).toBe(true);

    const mainActivity = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/MainActivity.java"),
      "utf8"
    );
    expect(mainActivity).toContain("SinhalineOfflineSttPlugin.class");
    expect(mainActivity).toContain("SinhalineOfflineTranslatePlugin.class");

    const translatePlugin = fs.readFileSync(pluginPath, "utf8");
    expect(translatePlugin).toContain("synchronized(SinhalineOfflineSttPlugin.MANIFEST_LOCK)");
    expect(translatePlugin).toContain("UUID.randomUUID()");
    expect(translatePlugin).toContain("loadedFilename == filename && loadedRuntime == runtime");
    expect(translatePlugin).toContain("unloadIfFilenameLoaded");
    expect(translatePlugin).toContain("resolveActiveModelRuntimeFromManifest");
    expect(translatePlugin).not.toContain("backends.keys.sorted().firstOrNull()");

    const appGradle = fs.readFileSync(path.resolve("android/app/build.gradle"), "utf8");
    expect(appGradle).toContain("JavaVersion.VERSION_21");
    expect(appGradle).toContain("targetSdk = rootProject.ext.targetSdkVersion");
  });
});

// Keep CapacitorOfflineModelTranslator imported/tested directly for web fallback safety
describe("CapacitorOfflineModelTranslator web fallback", () => {
  it("reports isReady() === false cleanly when native backend is not linked", async () => {
    const { plugin } = createMockTranslatePlugin({ nativeBackendReady: false });
    const translator = new CapacitorOfflineModelTranslator(plugin);
    expect(await translator.isReady()).toBe(false);
  });

  it("reports activeRuntimeSupported === false when active model runtime is not in supportedRuntimes", async () => {
    const { plugin } = createMockTranslatePlugin({
      nativeBackendReady: true,
      supportedRuntimes: ["litert-lm"]
    });
    const translator = new CapacitorOfflineModelTranslator(plugin);
    const overview = await translator.getOverview();
    expect(overview.activeModel?.runtime).toBe("nllb-ct2");
    expect(overview.activeModelInstalled).toBe(true);
    expect(overview.activeRuntimeSupported).toBe(false);
    expect(await translator.isReady()).toBe(false);
  });

  it("seeds NLLB-200 ONNX as default Layer 2 model and never steers toward Gemma", () => {
    const freshManifest = createDefaultManifest();
    expect(freshManifest.activeTranslateModelId).toBe("nllb-200-distilled-600m");
    const seededTranslate = freshManifest.models.find((m) => m.kind === "translate");
    expect(seededTranslate?.id).toBe("nllb-200-distilled-600m");
    expect(seededTranslate?.runtime).toBe("nllb-onnx");

    expect(DEFAULT_LITERT_LM_TRANSLATE_MODEL.name).toContain("Experimental (LiteRT-LM)");

    expect(resolveDefaultTranslateModel([]).id).toBe(DEFAULT_NLLB_ONNX_TRANSLATE_MODEL.id);
    expect(resolveDefaultTranslateModel(["nllb-onnx", "litert-lm"]).id).toBe(
      DEFAULT_NLLB_ONNX_TRANSLATE_MODEL.id
    );
    expect(resolveDefaultTranslateModel(["nllb-ct2", "litert-lm"]).id).toBe(
      DEFAULT_NLLB_TRANSLATE_MODEL.id
    );
    expect(resolveDefaultTranslateModel(["gguf-llm", "litert-lm"]).id).toBe(
      DEFAULT_GGUF_TRANSLATE_MODEL.id
    );
    // Even when only litert-lm is linked, default stays NLLB ONNX (never Gemma)
    expect(resolveDefaultTranslateModel(["litert-lm"]).id).toBe(
      DEFAULT_NLLB_ONNX_TRANSLATE_MODEL.id
    );
    expect(isComingSoonTranslateRuntime("nllb-onnx", ["litert-lm"])).toBe(true);
    expect(isComingSoonTranslateRuntime("nllb-onnx", ["nllb-onnx", "litert-lm"])).toBe(false);
    expect(isComingSoonTranslateRuntime("litert-lm", ["litert-lm"])).toBe(false);
  });

  it("marks legacy unsupported nllb-ct2 manifest active model as incompatible without deleting files", async () => {
    const legacyManifest = upsertManifestModel(
      createDefaultManifest(),
      DEFAULT_NLLB_TRANSLATE_MODEL,
      { setActive: true }
    );

    const direct = migrateLegacyTranslateManifest(legacyManifest, {
      supportedRuntimes: ["litert-lm"],
      installedFiles: [
        { filename: DEFAULT_NLLB_TRANSLATE_MODEL.filename, sizeBytes: 615_000_000 }
      ]
    });
    expect(direct.migrated).toBe(true);
    expect(direct.manifest.activeTranslateModelId).toBe(DEFAULT_NLLB_TRANSLATE_MODEL.id);
    const migratedEntry = direct.manifest.models.find(
      (m) => m.id === DEFAULT_NLLB_TRANSLATE_MODEL.id
    );
    expect(migratedEntry?.compatibilityStatus).toBe("incompatible");
    expect(migratedEntry?.incompatibleReason).toContain("nllb-ct2");
    expect(migratedEntry?.incompatibleReason).toContain("kept on disk");

    const { plugin } = createMockTranslatePlugin({
      supportedRuntimes: ["litert-lm"]
    });
    const translator = new CapacitorOfflineModelTranslator(plugin);
    const overview = await translator.getOverview();
    expect(overview.activeModel?.id).toBe(DEFAULT_NLLB_TRANSLATE_MODEL.id);
    expect(overview.activeModelIncompatible).toBe(true);
    expect(overview.activeModelIncompatibleReason).toContain("nllb-ct2");
    expect(overview.layer2State).toBe("incompatible");
    expect(await translator.isReady()).toBe(false);
    expect(plugin.saveManifest).toHaveBeenCalledTimes(1);
    expect(plugin.deleteModel).not.toHaveBeenCalled();

    const nllbBackendPath = path.resolve(
      "android/app/src/main/java/lk/sinhaline/app/translate/NllbOnnxTranslateBackend.kt"
    );
    const nllbTokBridgePath = path.resolve(
      "android/app/src/main/java/lk/sinhaline/app/translate/NllbTokenizerBridge.kt"
    );
    const nllbPackValidatorPath = path.resolve(
      "android/app/src/main/java/lk/sinhaline/app/translate/NllbPackValidator.kt"
    );
    const nllbJniPath = path.resolve("android/app/src/main/cpp/nllb_tokenizer_jni.cpp");
    expect(fs.existsSync(nllbBackendPath)).toBe(true);
    expect(fs.existsSync(nllbTokBridgePath)).toBe(true);
    expect(fs.existsSync(nllbPackValidatorPath)).toBe(true);
    expect(fs.existsSync(nllbJniPath)).toBe(true);

    const nllbBackendSrc = fs.readFileSync(nllbBackendPath, "utf8");
    expect(nllbBackendSrc).toContain("NllbTokenizerBridge.isNativeLinked()");
    expect(nllbBackendSrc).toContain("use_cache_branch");
    expect(nllbBackendSrc).toContain("NllbPackValidator.validateDirectory");
  });

  it("reports 'coming-soon' on fresh install when nllb-onnx is unlinked, and clears automatically when linked", async () => {
    const { plugin: unlinkedPlugin } = createMockTranslatePlugin({
      supportedRuntimes: ["litert-lm"],
      manifestJson: "",
      installedFiles: []
    });
    const unlinkedTranslator = new CapacitorOfflineModelTranslator(unlinkedPlugin);
    const comingSoonOverview = await unlinkedTranslator.getOverview();
    expect(comingSoonOverview.activeModel?.id).toBe("nllb-200-distilled-600m");
    expect(comingSoonOverview.activeRuntimeComingSoon).toBe(true);
    expect(comingSoonOverview.activeModelIncompatible).toBe(false);
    expect(comingSoonOverview.layer2State).toBe("coming-soon");
    expect(await unlinkedTranslator.isReady()).toBe(false);

    // Once nllb-onnx is linked (Phase C), coming-soon clears automatically
    const { plugin: linkedPlugin } = createMockTranslatePlugin({
      supportedRuntimes: ["nllb-onnx", "litert-lm"],
      manifestJson: "",
      installedFiles: []
    });
    const linkedTranslator = new CapacitorOfflineModelTranslator(linkedPlugin);
    const phrasebookOverview = await linkedTranslator.getOverview();
    expect(phrasebookOverview.activeRuntimeComingSoon).toBe(false);
    expect(phrasebookOverview.layer2State).toBe("phrasebook-active");

    // When the NLLB file is installed and runtime is linked, state becomes ready -> loaded
    const { plugin: readyPlugin } = createMockTranslatePlugin({
      supportedRuntimes: ["nllb-onnx", "litert-lm"],
      manifestJson: "",
      installedFiles: [
        { filename: DEFAULT_NLLB_ONNX_TRANSLATE_MODEL.filename, sizeBytes: 500_000_000 }
      ]
    });
    const readyTranslator = new CapacitorOfflineModelTranslator(readyPlugin);
    const readyOverview = await readyTranslator.getOverview();
    expect(readyOverview.layer2State).toBe("ready");
    expect(await readyTranslator.isReady()).toBe(true);

    await readyTranslator.ensureLoaded();
    const loadedOverview = await readyTranslator.getOverview();
    expect(loadedOverview.layer2State).toBe("loaded");
  });

  it("deduplicates concurrent ensureLoaded() calls and supports loadActiveModel()", async () => {
    const { plugin, state } = createMockTranslatePlugin();
    let resolveLoad!: (val: {
      loaded: boolean;
      modelId: string;
      filename: string;
      loadTimeMs: number;
    }) => void;
    plugin.loadModel = vi.fn(
      (opts) =>
        new Promise<{
          loaded: boolean;
          modelId: string;
          filename: string;
          loadTimeMs: number;
        }>((resolve) => {
          resolveLoad = (val) => {
            state.loadedModelId = opts?.modelId ?? val.modelId;
            state.loadedFilename = opts?.filename ?? val.filename;
            state.loadedRuntime = opts?.runtime ?? "nllb-ct2";
            resolve(val);
          };
        })
    );

    const manager = new OfflineTranslateModelManager(plugin);
    const translator = manager.getTranslator();

    const p1 = translator.translateSiToEn("මේක කීයද?");
    const p2 = translator.translateEnToSi("Thank you", "polite");

    await vi.waitFor(() => {
      expect(plugin.loadModel).toHaveBeenCalledTimes(1);
    });

    resolveLoad({
      loaded: true,
      modelId: DEFAULT_NLLB_TRANSLATE_MODEL.id,
      filename: DEFAULT_NLLB_TRANSLATE_MODEL.filename,
      loadTimeMs: 120
    });

    const [siToEn, enToSi] = await Promise.all([p1, p2]);
    expect(siToEn.englishText.length).toBeGreaterThan(0);
    expect(enToSi.sinhalaText.length).toBeGreaterThan(0);
    expect(plugin.loadModel).toHaveBeenCalledTimes(1);

    // Unload and verify OfflineTranslateModelManager.loadActiveModel() reloads once
    await manager.unloadModel();
    plugin.loadModel = vi.fn(async (opts) => {
      state.loadedModelId = opts.modelId ?? opts.filename;
      state.loadedFilename = opts.filename;
      state.loadedRuntime = opts.runtime ?? "nllb-ct2";
      return {
        loaded: true,
        modelId: state.loadedModelId,
        filename: opts.filename,
        loadTimeMs: 45
      };
    });
    await manager.loadActiveModel();
    expect(plugin.loadModel).toHaveBeenCalledTimes(1);
    expect(state.loadedFilename).toBe(DEFAULT_NLLB_TRANSLATE_MODEL.filename);
  });
});

describe("LiteRT-LM runtime support & Colombo slang exact + FTS5 retrieval", () => {
  it("supports litert-lm in OfflineModelRuntimeSchema, runtime inference, and model import", async () => {
    const parsedManifest = upsertManifestModel(createDefaultManifest(), {
      id: "sinhaline-litert-int4",
      kind: "translate",
      runtime: "litert-lm",
      name: "Sinhaline LiteRT-LM INT4",
      filename: "sinhaline-translate-int4.litertlm",
      version: "litert-lm-int4",
      quantization: "int4",
      language: "si-en"
    });
    expect(parsedManifest.models.some((m) => m.runtime === "litert-lm")).toBe(true);

    const { plugin, state } = createMockTranslatePlugin({
      supportedRuntimes: ["nllb-ct2", "nllb-onnx", "gguf-llm", "litert-lm"]
    });
    const manager = new OfflineTranslateModelManager(plugin);
    await manager.importTranslateModel({
      entry: { filename: "sinhaline-gemma3-1b-int4.litertlm" },
      setActive: true
    });
    const overview = await manager.getOverview();
    expect(overview.activeModel?.runtime).toBe("litert-lm");
    expect(overview.activeModel?.filename).toBe("sinhaline-gemma3-1b-int4.litertlm");

    const translator = manager.getTranslator();
    const out = await translator.translateSiToEn("මචං කොහොමද?");
    expect(state.loadedRuntime).toBe("litert-lm");
    expect(out.englishText.length).toBeGreaterThan(0);

    const backendPath = path.resolve(
      "android/app/src/main/java/lk/sinhaline/app/translate/LiteRtLmTranslateBackend.kt"
    );
    const slangStorePath = path.resolve(
      "android/app/src/main/java/lk/sinhaline/app/translate/ColomboSlangFtsStore.kt"
    );
    expect(fs.existsSync(backendPath)).toBe(true);
    expect(fs.existsSync(slangStorePath)).toBe(true);
    expect(fs.readFileSync(backendPath, "utf8")).toContain("runtimeId: String = \"litert-lm\"");
    expect(fs.readFileSync(slangStorePath, "utf8")).toContain("USING fts5");
  });

  it("matches exact phrasebook & Colombo slang with provenance and FTS5 retrieval", async () => {
    const {
      COLOMBO_SLANG_CORPUS,
      createColomboSlangRetriever,
      matchExactPhraseOrSlang,
      searchColomboSlangFts
    } = await import("../lib/llm/offline/index.js");
    const { filterPhrasebookEntries } = await import("../src/components/PhrasebookDrawer.js");
    const { OFFLINE_PHRASEBOOK } = await import("../lib/llm/offline/offline-phrasebook.js");

    expect(COLOMBO_SLANG_CORPUS.length).toBeGreaterThanOrEqual(15);

    const exactSlang = matchExactPhraseOrSlang("  AULAK NA! ");
    expect(exactSlang?.exact).toBe(true);
    expect(exactSlang?.provenance.source).toBe("colombo-slang");
    expect(exactSlang?.provenance.register).toBe("casual");
    expect(exactSlang?.entry.english).toContain("no problem");

    const exactPhrase = matchExactPhraseOrSlang("මීටරේට යන්න පුළුවන්ද?");
    expect(exactPhrase?.exact).toBe(true);
    expect(exactPhrase?.provenance.source).toBe("phrasebook");
    expect(exactPhrase?.provenance.register).toBe("polite");

    const retriever = await createColomboSlangRetriever();
    try {
      const hits = await retriever.search("machan scene eka", { limit: 3 });
      expect(hits.length).toBeGreaterThan(0);
      expect(hits.some((h) => h.entry.id === "cmb_machan" || h.entry.id === "cmb_scene_eka")).toBe(true);
    } finally {
      retriever.close();
    }

    const ftsDirect = await searchColomboSlangFts("patta traffic");
    expect(ftsDirect.some((r) => r.entry.id === "cmb_patta")).toBe(true);

    const drawerMatches = filterPhrasebookEntries(OFFLINE_PHRASEBOOK, { query: "machan" });
    expect(drawerMatches.some((e) => e.id === "cmb_machan")).toBe(true);

    const pipeline = new OfflineTranslationPipeline();
    const slangRes = await pipeline.translateAndSuggest({
      sinhalaText: "සිරාවට",
      history: []
    });
    expect(slangRes.isUncertain).toBe(false);
    expect(slangRes.englishText).toContain("seriously");
    expect(slangRes.matchProvenance?.source).toBe("colombo-slang");
    expect(slangRes.matchProvenance?.register).toBe("casual");

    const toSiRes = await pipeline.toSinhala({
      englishText: "bro / buddy / mate",
      register: "casual",
      history: []
    });
    expect(toSiRes.sinhalaText).toBe("මචං");
  });
});
