import fs from "node:fs";
import path from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  inferQuantizationFromFilename,
  NativeWhisperAdapter,
  OfflineSttModelManager,
  uint8ArrayToBase64
} from "../lib/stt/native-whisper.js";
import {
  createDefaultManifest,
  DEFAULT_SINHASPEECH_STT_MODEL,
  getActiveModel,
  isSafeModelFilename,
  parseOfflineManifest,
  removeManifestModel,
  serializeOfflineManifest,
  upsertManifestModel,
  type OfflineModelEntry
} from "../lib/stt/offline-manifest.js";
import type {
  ModelDownloadProgressEvent,
  OfflineSttStatusResult,
  SinhalineOfflineSttPlugin
} from "../lib/stt/offline-plugin.js";
import { SttError } from "../lib/stt/types.js";
import { createNativeOfflineSttProvider } from "../src/lib/offline-stt.js";

function createMockOfflinePlugin(
  overrides: Partial<OfflineSttStatusResult> = {}
): {
  plugin: SinhalineOfflineSttPlugin;
  state: OfflineSttStatusResult;
  emitProgress: (ev: ModelDownloadProgressEvent) => void;
} {
  const state: OfflineSttStatusResult = {
    supported: true,
    nativeBackendReady: true,
    modelsDir: "/data/user/0/lk.sinhaline.app/files/models",
    manifestJson: serializeOfflineManifest(createDefaultManifest()),
    installedFiles: [
      {
        filename: DEFAULT_SINHASPEECH_STT_MODEL.filename,
        sizeBytes: 190_000_000
      }
    ],
    loadedModelId: null,
    loadedFilename: null,
    ...overrides
  };

  let progressListener: ((ev: ModelDownloadProgressEvent) => void) | null = null;

  const plugin: SinhalineOfflineSttPlugin = {
    getStatus: vi.fn(async () => ({ ...state, installedFiles: [...state.installedFiles] })),
    saveManifest: vi.fn(async ({ manifestJson }) => {
      state.manifestJson = manifestJson;
      return { ok: true };
    }),
    downloadModel: vi.fn(async ({ filename }) => {
      progressListener?.({
        filename,
        bytesDownloaded: 190_000_000,
        totalBytes: 190_000_000,
        percent: 100
      });
      state.installedFiles = [
        ...state.installedFiles.filter((f) => f.filename !== filename),
        { filename, sizeBytes: 190_000_000 }
      ];
      return {
        filename,
        sizeBytes: 190_000_000,
        sha256: "a".repeat(64),
        path: `${state.modelsDir}/${filename}`
      };
    }),
    importModel: vi.fn(async ({ filename }) => {
      const targetName = filename ?? "ggml-sinhaspeech-run15-q8_0.bin";
      state.installedFiles = [
        ...state.installedFiles.filter((f) => f.filename !== targetName),
        { filename: targetName, sizeBytes: 265_000_000 }
      ];
      return {
        cancelled: false,
        filename: targetName,
        sizeBytes: 265_000_000,
        sha256: "b".repeat(64),
        path: `${state.modelsDir}/${targetName}`
      };
    }),
    deleteModel: vi.fn(async ({ filename }) => {
      state.installedFiles = state.installedFiles.filter((f) => f.filename !== filename);
      if (state.loadedFilename === filename) {
        state.loadedFilename = null;
        state.loadedModelId = null;
      }
      return { deleted: true };
    }),
    loadModel: vi.fn(async (opts) => {
      const filename = opts?.filename ?? DEFAULT_SINHASPEECH_STT_MODEL.filename;
      const modelId = opts?.modelId ?? DEFAULT_SINHASPEECH_STT_MODEL.id;
      state.loadedFilename = filename;
      state.loadedModelId = modelId;
      return {
        loaded: true,
        modelId,
        filename,
        loadTimeMs: 420
      };
    }),
    unloadModel: vi.fn(async () => {
      state.loadedFilename = null;
      state.loadedModelId = null;
      return { unloaded: true };
    }),
    transcribeWav: vi.fn(async () => ({
      text: "මීටරේට යන්න පුළුවන්ද",
      latencyMs: 680,
      durationSec: 2.1,
      modelId: state.loadedModelId ?? DEFAULT_SINHASPEECH_STT_MODEL.id
    })),
    addListener: vi.fn(async (_event, listener) => {
      progressListener = listener;
      return {
        remove: async () => {
          progressListener = null;
        }
      };
    })
  };

  return {
    plugin,
    state,
    emitProgress: (ev) => progressListener?.(ev)
  };
}

describe("Offline model manifest schema & safety", () => {
  it("validates safe single-segment filenames and blocks path traversal", () => {
    expect(isSafeModelFilename("ggml-sinhaspeech-small-q5_1.bin")).toBe(true);
    expect(isSafeModelFilename("sinha-v2.gguf")).toBe(true);
    expect(isSafeModelFilename("../secret.bin")).toBe(false);
    expect(isSafeModelFilename("sub/dir/model.bin")).toBe(false);
    expect(isSafeModelFilename("..\\windows.bin")).toBe(false);
    expect(isSafeModelFilename("")).toBe(false);
  });

  it("serializes, parses, upserts, swaps active model, and removes entries cleanly", () => {
    const base = createDefaultManifest();
    expect(getActiveModel(base, "stt")?.id).toBe(DEFAULT_SINHASPEECH_STT_MODEL.id);

    const swappedEntry: OfflineModelEntry = {
      id: "sinhaspeech-whisper-small-q8_0",
      kind: "stt",
      runtime: "whisper-ggml",
      name: "SinhaSpeech Whisper Small (Q8_0)",
      filename: "ggml-sinhaspeech-small-q8_0.bin",
      version: "run15-best-q8_0",
      quantization: "q8_0",
      language: "si",
      sizeBytes: 265_000_000
    };

    const withSwapped = upsertManifestModel(base, swappedEntry, { setActive: true });
    const roundTripped = parseOfflineManifest(serializeOfflineManifest(withSwapped));
    expect(roundTripped.activeSttModelId).toBe("sinhaspeech-whisper-small-q8_0");
    expect(roundTripped.models.filter((m) => m.kind === "stt")).toHaveLength(2);
    expect(getActiveModel(roundTripped, "stt")?.filename).toBe(
      "ggml-sinhaspeech-small-q8_0.bin"
    );

    const afterRemove = removeManifestModel(roundTripped, "sinhaspeech-whisper-small-q8_0");
    expect(afterRemove.activeSttModelId).toBe(DEFAULT_SINHASPEECH_STT_MODEL.id);
    expect(afterRemove.models.filter((m) => m.kind === "stt")).toHaveLength(1);
  });

  it("infers quantization tag from sideloaded filenames", () => {
    expect(inferQuantizationFromFilename("ggml-sinhaspeech-small-q5_1.bin")).toBe("q5_1");
    expect(inferQuantizationFromFilename("model-Q8_0.gguf")).toBe("q8_0");
    expect(inferQuantizationFromFilename("custom.bin")).toBe("custom");
  });
});

describe("NativeWhisperAdapter & OfflineSttModelManager", () => {
  it("encodes Uint8Array to base64 browser-safely", () => {
    const bytes = new TextEncoder().encode("RIFFWAVE");
    expect(uint8ArrayToBase64(bytes)).toBe(Buffer.from(bytes).toString("base64"));
  });

  it("auto-loads active model and transcribes 16kHz WAV through Capacitor plugin", async () => {
    const { plugin } = createMockOfflinePlugin();
    const adapter = new NativeWhisperAdapter({ plugin });

    expect(await adapter.isReady()).toBe(true);

    const wavBytes = new Uint8Array(64);
    const res = await adapter.transcribe(wavBytes, "audio/wav", {
      languageHint: "si-en"
    });

    expect(plugin.loadModel).toHaveBeenCalledTimes(1);
    expect(plugin.transcribeWav).toHaveBeenCalledWith(
      expect.objectContaining({
        audioBase64: uint8ArrayToBase64(wavBytes),
        language: "si"
      })
    );
    expect(res.text).toBe("මීටරේට යන්න පුළුවන්ද");
    expect(res.latencyMs).toBe(680);

    // Second call skips loadModel because the same model is already warm in memory
    await adapter.transcribe(wavBytes, "audio/wav");
    expect(plugin.loadModel).toHaveBeenCalledTimes(1);
  });

  it("deduplicates concurrent ensureModelLoaded() calls via an in-flight loadPromise", async () => {
    const { plugin } = createMockOfflinePlugin();
    let resolveLoad!: (val: { loaded: boolean; modelId: string; filename: string; loadTimeMs: number }) => void;
    plugin.loadModel = vi.fn(
      () =>
        new Promise<{ loaded: boolean; modelId: string; filename: string; loadTimeMs: number }>((resolve) => {
          resolveLoad = resolve;
        })
    );

    const adapter = new NativeWhisperAdapter({ plugin });
    const p1 = adapter.ensureModelLoaded();
    const p2 = adapter.ensureModelLoaded();

    await vi.waitFor(() => {
      expect(plugin.loadModel).toHaveBeenCalledTimes(1);
    });

    resolveLoad({
      loaded: true,
      modelId: DEFAULT_SINHASPEECH_STT_MODEL.id,
      filename: DEFAULT_SINHASPEECH_STT_MODEL.filename,
      loadTimeMs: 200
    });
    await Promise.all([p1, p2]);
    expect(plugin.loadModel).toHaveBeenCalledTimes(1);
  });

  it("rejects non-WAV MIME types and empty audio with typed SttError", async () => {
    const { plugin } = createMockOfflinePlugin();
    const adapter = new NativeWhisperAdapter({ plugin });

    await expect(
      adapter.transcribe(new Uint8Array(0), "audio/wav")
    ).rejects.toMatchObject({ name: "SttError", code: "BAD_REQUEST", engineId: "whisper-native" });

    await expect(
      adapter.transcribe(new Uint8Array([1, 2, 3]), "audio/webm")
    ).rejects.toBeInstanceOf(SttError);
  });

  it("supports downloading, sideloading, swapping, and deleting models via manifest", async () => {
    const { plugin } = createMockOfflinePlugin({ installedFiles: [] });
    const manager = new OfflineSttModelManager(plugin);
    const progressSeen: number[] = [];

    expect(await manager.getAdapter().isReady()).toBe(false);

    await manager.downloadSttModel({
      url: "https://example.com/ggml-sinhaspeech-small-q5_1.bin",
      entry: DEFAULT_SINHASPEECH_STT_MODEL,
      onProgress: (ev) => progressSeen.push(ev.percent)
    });
    expect(progressSeen).toEqual([100]);
    expect(await manager.getAdapter().isReady()).toBe(true);

    // Sideload an updated model and verify manifest switches activeSttModelId automatically
    const imported = await manager.importSttModel({ setActive: true });
    expect(imported.cancelled).toBe(false);
    const overviewAfterImport = await manager.getOverview();
    expect(overviewAfterImport.activeModel?.filename).toBe(
      "ggml-sinhaspeech-run15-q8_0.bin"
    );
    expect(overviewAfterImport.activeModel?.quantization).toBe("q8_0");

    // Delete the imported model and verify manifest falls back to previous model
    await manager.deleteSttModel(overviewAfterImport.activeModel!);
    const overviewAfterDelete = await manager.getOverview();
    expect(overviewAfterDelete.activeModel?.id).toBe(DEFAULT_SINHASPEECH_STT_MODEL.id);
  });

  it("adapts cleanly to HybridClient OfflineSttProvider", async () => {
    const { plugin } = createMockOfflinePlugin();
    const adapter = new NativeWhisperAdapter({ plugin });
    const provider = createNativeOfflineSttProvider(adapter);

    expect(provider.id).toBe("whisper-native");
    expect(await provider.isReady()).toBe(true);
    const res = await provider.transcribe(new Uint8Array(48), "audio/wav", {
      languageHint: "si-en-live"
    });
    expect(res.engine).toBe("whisper-native");
    expect(res.text).toBe("මීටරේට යන්න පුළුවන්ද");
  });

  it("reports isReady() === false when active file is invalid (e.g. pytorch_model.bin) or whisperCppReady is false", async () => {
    const { plugin: invalidFilePlugin } = createMockOfflinePlugin({
      whisperCppReady: true,
      sherpaOnnxReady: true,
      installedFiles: [
        {
          filename: DEFAULT_SINHASPEECH_STT_MODEL.filename,
          sizeBytes: 2_346_500_000,
          valid: false,
          invalidReason: "Rejected: raw PyTorch checkpoint (ZIP/pickle)"
        }
      ]
    });
    const invalidAdapter = new NativeWhisperAdapter({ plugin: invalidFilePlugin });
    const invalidOverview = await invalidAdapter.getOverview();
    expect(invalidOverview.activeModelValid).toBe(false);
    expect(invalidOverview.activeModelInstalled).toBe(false);
    expect(await invalidAdapter.isReady()).toBe(false);

    const { plugin: sherpaOnlyPlugin } = createMockOfflinePlugin({
      nativeBackendReady: true,
      whisperCppReady: false,
      sherpaOnnxReady: true
    });
    const sherpaOnlyAdapter = new NativeWhisperAdapter({ plugin: sherpaOnlyPlugin });
    const sherpaOnlyOverview = await sherpaOnlyAdapter.getOverview();
    expect(sherpaOnlyOverview.activeModelBackendReady).toBe(false);
    expect(await sherpaOnlyAdapter.isReady()).toBe(false);
  });

  it("includes native Android Kotlin plugin, validator, JNI C++, and CMake files in android/", () => {
    const requiredNativeFiles = [
      "android/app/src/main/java/lk/sinhaline/app/stt/SinhalineOfflineSttPlugin.kt",
      "android/app/src/main/java/lk/sinhaline/app/stt/SttModelValidator.kt",
      "android/app/src/main/java/lk/sinhaline/app/stt/WhisperNativeBridge.kt",
      "android/app/src/main/cpp/CMakeLists.txt",
      "android/app/src/main/cpp/whisper_jni.cpp"
    ];
    for (const rel of requiredNativeFiles) {
      expect(fs.existsSync(path.resolve(rel)), `Missing native file ${rel}`).toBe(true);
    }

    const sttPluginSrc = fs.readFileSync(
      path.resolve("android/app/src/main/java/lk/sinhaline/app/stt/SinhalineOfflineSttPlugin.kt"),
      "utf8"
    );
    expect(sttPluginSrc).toContain("internal val MANIFEST_LOCK = Any()");
    expect(sttPluginSrc).toContain("synchronized(MANIFEST_LOCK)");
    expect(sttPluginSrc).toContain("UUID.randomUUID()");
    expect(sttPluginSrc).toContain("unloadIfFilenameLoaded");
    expect(sttPluginSrc).toContain("SttModelValidator.validate(");
  });
});
