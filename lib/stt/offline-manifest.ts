import { z } from "zod";

export const OFFLINE_MANIFEST_VERSION = 1 as const;
export const OFFLINE_MANIFEST_FILENAME = "manifest.json";
export const OFFLINE_MODELS_SUBDIR = "models";

export const OfflineModelKindSchema = z.enum(["stt", "translate"]);
export type OfflineModelKind = z.infer<typeof OfflineModelKindSchema>;

export const OfflineModelRuntimeSchema = z.enum([
  "whisper-ggml",
  "nllb-onnx",
  "nllb-ct2",
  "gguf-llm",
  "litert-lm"
]);
export type OfflineModelRuntime = z.infer<typeof OfflineModelRuntimeSchema>;

const SAFE_FILENAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

/**
 * Validates that a model filename is a plain single-segment filename
 * (blocks path traversal such as `../`, slashes, or control characters).
 */
export function isSafeModelFilename(filename: string): boolean {
  const trimmed = filename.trim();
  if (!trimmed || trimmed === "." || trimmed === "..") return false;
  if (trimmed.includes("..") || trimmed.includes("/") || trimmed.includes("\\")) {
    return false;
  }
  return SAFE_FILENAME_RE.test(trimmed);
}

export const OfflineModelEntrySchema = z.object({
  id: z.string().trim().min(1).max(100),
  kind: OfflineModelKindSchema,
  runtime: OfflineModelRuntimeSchema,
  name: z.string().trim().min(1).max(140),
  filename: z
    .string()
    .trim()
    .refine(isSafeModelFilename, "Model filename must be a safe single-segment filename"),
  version: z.string().trim().min(1).max(64),
  quantization: z.string().trim().min(1).max(32),
  language: z.string().trim().min(1).max(32).default("si"),
  sizeBytes: z.number().int().positive().optional(),
  sha256: z
    .string()
    .trim()
    .regex(/^[a-fA-F0-9]{64}$/, "sha256 must be a 64-char hex digest")
    .optional(),
  downloadUrl: z.string().url().optional(),
  sourceRepo: z.string().trim().max(180).optional(),
  installedAt: z.string().trim().optional(),
  compatibilityStatus: z.enum(["compatible", "incompatible"]).optional(),
  incompatibleReason: z.string().trim().max(240).optional()
});

export type OfflineModelEntry = z.infer<typeof OfflineModelEntrySchema>;

export const OfflineModelManifestSchema = z.object({
  schemaVersion: z.literal(OFFLINE_MANIFEST_VERSION).default(OFFLINE_MANIFEST_VERSION),
  activeSttModelId: z.string().trim().min(1).optional(),
  activeTranslateModelId: z.string().trim().min(1).optional(),
  models: z.array(OfflineModelEntrySchema).default([])
});

export type OfflineModelManifest = z.infer<typeof OfflineModelManifestSchema>;

/**
 * Recommended default STT entry for the fine-tuned SinhaSpeech Whisper Small model
 * converted to GGML/GGUF (`q5_1`, ~190 MB) and stored in Android `filesDir/models/`.
 * Swapping in a newer quantized model requires only updating `manifest.json` + the file.
 */
export const DEFAULT_SINHASPEECH_STT_MODEL: OfflineModelEntry = {
  id: "sinhaspeech-whisper-small-q5_1",
  kind: "stt",
  runtime: "whisper-ggml",
  name: "SinhaSpeech Whisper Small (Sinhala, Q5_1)",
  filename: "ggml-sinhaspeech-small-q5_1.bin",
  version: "run12-best-q5_1",
  quantization: "q5_1",
  language: "si",
  sourceRepo: "SinhaSpeech/whisper-small-sinhala-run12-best"
};

/**
 * Default seeded Layer 2 translation entry for NLLB-200-distilled-600M ONNX INT8.
 * Swappable later with a fine-tuned NLLB checkpoint (same architecture and tokenizer)
 * via file import with zero TypeScript code changes.
 */
export const DEFAULT_NLLB_ONNX_TRANSLATE_MODEL: OfflineModelEntry = {
  id: "nllb-200-distilled-600m",
  kind: "translate",
  runtime: "nllb-onnx",
  name: "NLLB-200 Distilled 600M (ONNX INT8, SI↔EN)",
  filename: "nllb-200-distilled-600m-int8.onnx",
  version: "pretrained-onnx-int8",
  quantization: "int8",
  language: "si-en",
  sourceRepo: "facebook/nllb-200-distilled-600M"
};

export function createDefaultManifest(): OfflineModelManifest {
  return {
    schemaVersion: OFFLINE_MANIFEST_VERSION,
    activeSttModelId: DEFAULT_SINHASPEECH_STT_MODEL.id,
    activeTranslateModelId: DEFAULT_NLLB_ONNX_TRANSLATE_MODEL.id,
    models: [
      { ...DEFAULT_SINHASPEECH_STT_MODEL },
      { ...DEFAULT_NLLB_ONNX_TRANSLATE_MODEL }
    ]
  };
}

export function parseOfflineManifest(raw: unknown): OfflineModelManifest {
  if (typeof raw === "string") {
    const trimmed = raw.trim();
    if (!trimmed) {
      return createDefaultManifest();
    }
    const parsedJson = JSON.parse(trimmed) as unknown;
    return OfflineModelManifestSchema.parse(parsedJson);
  }
  return OfflineModelManifestSchema.parse(raw);
}

export function serializeOfflineManifest(manifest: OfflineModelManifest): string {
  const validated = OfflineModelManifestSchema.parse(manifest);
  return `${JSON.stringify(validated, null, 2)}\n`;
}

export function getActiveModel(
  manifest: OfflineModelManifest,
  kind: OfflineModelKind
): OfflineModelEntry | null {
  const activeId =
    kind === "stt" ? manifest.activeSttModelId : manifest.activeTranslateModelId;
  if (activeId) {
    const exact = manifest.models.find((m) => m.id === activeId && m.kind === kind);
    if (exact) return exact;
  }
  return manifest.models.find((m) => m.kind === kind) ?? null;
}

export function upsertManifestModel(
  manifest: OfflineModelManifest,
  entry: OfflineModelEntry,
  opts?: { setActive?: boolean }
): OfflineModelManifest {
  const validated = OfflineModelEntrySchema.parse(entry);
  const existingIdx = manifest.models.findIndex((m) => m.id === validated.id);
  const nextModels =
    existingIdx >= 0
      ? manifest.models.map((m, idx) => (idx === existingIdx ? validated : m))
      : [...manifest.models, validated];

  const shouldSetActive =
    opts?.setActive ??
    (validated.kind === "stt"
      ? !manifest.activeSttModelId
      : !manifest.activeTranslateModelId);

  return {
    ...manifest,
    schemaVersion: OFFLINE_MANIFEST_VERSION,
    models: nextModels,
    ...(shouldSetActive && validated.kind === "stt"
      ? { activeSttModelId: validated.id }
      : {}),
    ...(shouldSetActive && validated.kind === "translate"
      ? { activeTranslateModelId: validated.id }
      : {})
  };
}

export function removeManifestModel(
  manifest: OfflineModelManifest,
  modelId: string
): OfflineModelManifest {
  const nextModels = manifest.models.filter((m) => m.id !== modelId);
  const nextActiveStt =
    manifest.activeSttModelId === modelId
      ? nextModels.find((m) => m.kind === "stt")?.id
      : manifest.activeSttModelId;
  const nextActiveTranslate =
    manifest.activeTranslateModelId === modelId
      ? nextModels.find((m) => m.kind === "translate")?.id
      : manifest.activeTranslateModelId;

  return {
    schemaVersion: OFFLINE_MANIFEST_VERSION,
    ...(nextActiveStt ? { activeSttModelId: nextActiveStt } : {}),
    ...(nextActiveTranslate ? { activeTranslateModelId: nextActiveTranslate } : {}),
    models: nextModels
  };
}
