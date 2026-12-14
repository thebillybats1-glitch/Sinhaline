# Android True Offline Translation Guide (Phrasebook + Pluggable NLLB-200 / GGUF)

Sinhaline uses a **three-tier translation fallback chain** so conversations never break when mobile data drops:

1. **Online LLM (`/api/translate-and-suggest`, `/api/to-sinhala`):** Gemini / Anthropic with full conversation history and Singlish nuance.
2. **Offline Layer 2 (Pluggable Local Model in `filesDir/models/`):** Quantized **NLLB-200-distilled-600M** (`nllb-onnx` / `nllb-ct2`, `sin_Sinh` ↔ `eng_Latn`), a **fine-tuned Singlish/Sinhala GGUF model** (`gguf-llm`), or **LiteRT-LM** (`.litertlm`, `litert-lm`) — swappable via `manifest.json` with **zero TypeScript code changes**.
3. **Offline Layer 1 (Zero-Model Immediate Fallback — Active Now):** Rule-based Sinhala Unicode → Singlish transliteration ([`lib/llm/offline/sinhala-transliterate.ts`](../lib/llm/offline/sinhala-transliterate.ts)), curated Sri Lanka phrasebook/glossary ([`lib/llm/offline/offline-phrasebook.ts`](../lib/llm/offline/offline-phrasebook.ts)), and exact + FTS5 Colombo slang retrieval ([`lib/llm/offline/colombo-slang.ts`](../lib/llm/offline/colombo-slang.ts) & [`ColomboSlangFtsStore.kt`](../android/app/src/main/java/lk/sinhaline/app/translate/ColomboSlangFtsStore.kt)).

---

## 1. Shared `filesDir/models/manifest.json` Slot

Both STT (Stage 3) and Translation (Stage 4) share the same manifest in Android internal storage (`/data/data/lk.sinhaline.app/files/models/manifest.json`):

```json
{
  "schemaVersion": 1,
  "activeSttModelId": "sinhaspeech-whisper-small-q5_1",
  "activeTranslateModelId": "nllb-200-distilled-600m-int8",
  "models": [
    {
      "id": "sinhaspeech-whisper-small-q5_1",
      "kind": "stt",
      "runtime": "whisper-ggml",
      "name": "SinhaSpeech Whisper Small (Sinhala, Q5_1)",
      "filename": "ggml-sinhaspeech-small-q5_1.bin",
      "version": "run12-best-q5_1",
      "quantization": "q5_1",
      "language": "si",
      "sourceRepo": "SinhaSpeech/whisper-small-sinhala-run12-best"
    },
    {
      "id": "nllb-200-distilled-600m-int8",
      "kind": "translate",
      "runtime": "nllb-ct2",
      "name": "NLLB-200 Distilled 600M (INT8, SI↔EN)",
      "filename": "nllb-200-distilled-600m-int8.ct2",
      "version": "pretrained-int8",
      "quantization": "int8",
      "language": "si-en",
      "sourceRepo": "facebook/nllb-200-distilled-600M"
    }
  ]
}
```

When you later fine-tune a small Singlish/Sinhala GGUF model (e.g., Qwen2.5-1.5B or Gemma-2-2B quantized to `Q4_K_M`), simply import the `.gguf` file in **Settings → Offline Translation → Import NLLB / GGUF** — `CapacitorOfflineModelTranslator` automatically switches `activeTranslateModelId` and `runtime: "gguf-llm"` with zero app code changes.

---

## 2. Main PC Model Conversion Checklist

### Option A — Pre-trained `NLLB-200-distilled-600M` (Fastest Start for Sinhala ↔ English)

#### CTranslate2 INT8 (~615 MB)
```bash
pip install -q ctranslate2 transformers sentencepiece
ct2-transformers-converter \
  --model facebook/nllb-200-distilled-600M \
  --output_dir ./nllb-200-distilled-600m-int8 \
  --quantization int8 \
  --copy_files sentencepiece.bpe.model tokenizer.json
```

#### ONNX Runtime Mobile INT8 (Alternative — easiest Android Maven dependency)
```bash
pip install -q optimum[onnxruntime] sentencepiece
optimum-cli export onnx \
  --model facebook/nllb-200-distilled-600M \
  --task text2text-generation-with-past \
  ./nllb-onnx-fp32

optimum-cli onnxruntime quantize \
  --onnx_model ./nllb-onnx-fp32 \
  --avx2 \
  --output ./nllb-onnx-int8
```

### Option B — Future Fine-Tuned Singlish/Sinhala GGUF Model (Best for Spoken Singlish)
1. Fine-tune a compact 1B–3B instruction model (e.g., LoRA on conversational Sri Lankan Sinhala/Singlish ↔ English pairs) and merge weights.
2. Convert & quantize with `llama.cpp`:
   ```bash
   python llama.cpp/convert_hf_to_gguf.py ./sinhaline-merged-hf --outfile sinhaline-singlish-f16.gguf
   ./llama.cpp/build/bin/llama-quantize sinhaline-singlish-f16.gguf sinhaline-singlish-q4_k_m.gguf Q4_K_M
   ```
3. Sideload `sinhaline-singlish-q4_k_m.gguf` via **Settings → Offline Translation → Import NLLB / GGUF**.

---

## 3. Wiring the Native Android Translation Runtime (Main PC)

[`SinhalineOfflineTranslatePlugin.kt`](../android/app/src/main/java/lk/sinhaline/app/translate/SinhalineOfflineTranslatePlugin.kt) is already registered in [`MainActivity.java`](../android/app/src/main/java/lk/sinhaline/app/MainActivity.java) and exposes the clean `NativeTranslateBackend` interface:

```kotlin
interface NativeTranslateBackend {
    val runtimeId: String // "nllb-onnx" | "nllb-ct2" | "gguf-llm"
    fun isLinked(): Boolean
    fun load(modelPath: String): Boolean
    fun unload()
    fun translate(
        text: String,
        sourceLang: String,
        targetLang: String,
        register: String?,
        contextPrompt: String?
    ): String
}
```

When ready to compile the full offline translation APK on your main PC:
1. Add **ONNX Runtime Mobile** (`implementation "com.microsoft.onnxruntime:onnxruntime-android:1.20.0"`) for `nllb-onnx`, **or** link `llama.cpp` in `android/app/src/main/cpp/CMakeLists.txt` for `gguf-llm`.
2. Implement `NativeTranslateBackend` (e.g., `NllbOnnxBackend` or `LlamaGgufBackend`) and call `registerBackend(...)` during plugin `load()`.
3. Run:
   ```powershell
   npm run cap:sync
   cd android
   .\gradlew.bat assembleDebug
   ```
4. Sideload or download your model file once via **Settings → Offline Translation**.
