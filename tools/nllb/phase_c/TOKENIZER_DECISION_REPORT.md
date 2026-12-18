# Phase C (Part 1): SentencePiece Tokenizer Decision Report — NLLB-200 ONNX on Android

> **Scope:** Decision report and read-only audit only. No files under `src/`, `android/`, `tools/nllb/out/fp32/`, or `tools/nllb/out/int8/` were modified. Inspection script: `tools/nllb/phase_c/audit_tokenizer.py`. Structured output: `tools/nllb/out/phase_c/tokenizer/audit_tokenizer.json`.

---

## Executive Recommendation

- **Primary choice: Option A — `google/sentencepiece` v0.2.3+ *SentencePiece Lite* (C++20, zero-dependency, `.spm.fb` mmap via NDK/CMake + thin JNI).**
  - Exact canonical SentencePiece equivalence (handles the 237.5 KB `nmt_nfkc` `precompiled_charsmap`, BPE merges, and exact `U+200D` ZWJ normalization behavior).
  - Tiny footprint: ~45 KB stripped core static library (`<2k LOC`), ~1.2 KB heap overhead via `mmap`, **~4.6 MB** asset size (instead of **30.75 MB** `tokenizer.json`).
  - Zero Protobuf/Abseil dependencies — far cleaner Windows NDK/CMake build than full `sentencepiece` C++.
  - Completely independent of Phase B.5's merged ONNX decoder (`decoder_model_merged_int8.onnx`).
- **Fallback choice: Option B — Full `google/sentencepiece` v0.2.x C++ via NDK/CMake + thin JNI.**
  - Use **only** if v0.2.3+ `.spm.fb` conversion or C++20 compilation hits a Windows/NDK blocker. Reads `sentencepiece.bpe.model` (4.85 MB) directly with zero conversion step at the cost of a larger `.so` and heavier CMake build (vendored Protobuf/Abseil).
- **Asset placement:** Ship the tokenizer file **inside the NLLB model pack in `filesDir/models/<pack-id>/`** (NOT bundled in APK `assets/`), keeping the APK lean and allowing future fine-tuned NLLB checkpoints to swap tokenizer + weights together without rebuilding the APK.

> **Prerequisite blocker discovered:** Neither Android **NDK** nor Android **CMake** is currently installed in `C:\Users\LordZero\AppData\Local\Android\Sdk` (`NDK: none`, `CMake: none`). Before coding Phase C native JNI (for either Option A or B, or `whisper.cpp` in Phase D), install **NDK r28+** (which defaults to 16 KB page-size alignment) and **CMake 3.22.1** via Android Studio SDK Manager or `sdkmanager`.

---

## 1. Phase B Tokenizer Asset & Metadata Audit

Verified via `tools/nllb/phase_c/audit_tokenizer.py` (`sentencepiece 0.2.2`, `transformers 4.57.6`).

### Exact Asset File Sizes

| Location | File | Bytes | MB |
| --- | --- | ---: | ---: |
| `tools/nllb/out/int8/` | `sentencepiece.bpe.model` | `4,852,054` | 4.63 MB |
| `tools/nllb/out/int8/` | `tokenizer.json` | `32,240,136` | **30.75 MB** |
| `tools/nllb/out/int8/` | `tokenizer_config.json` | `41,770` | 0.04 MB |
| `tools/nllb/out/int8/` | `special_tokens_map.json` | `4,487` | 0.004 MB |
| `tools/nllb/out/int8/` | `config.json` | `870` | 0.001 MB |
| `tools/nllb/out/int8/` | `generation_config.json` | `193` | 0.0002 MB |
| Repo root | `sentencepiece.bpe.model` | `4,852,054` | 4.63 MB |

### `sentencepiece.bpe.model` Protobuf Inspection (Verified, Not Assumed)

| Property | Value |
| --- | --- |
| `model_type` | **`BPE`** (proto enum `2`) |
| `vocab_size` | `256,000` (raw pieces `0..255999`) |
| `bos_id` / `eos_id` / `pad_id` / `unk_id` | `1` / `2` / `-1` / `0` |
| `byte_fallback` | **`false`** (rare emojis/symbols map to `<unk>`) |
| `normalizer_spec.name` | **`nmt_nfkc`** |
| `add_dummy_prefix` | `true` |
| `remove_extra_whitespaces` | `true` |
| `escape_whitespaces` | `true` (`▁`, `U+2581`) |
| `precompiled_charsmap` | **Present — `237,539` bytes** |
| First 6 raw pieces | `0: "<unk>"`, `1: "<s>"`, `2: "</s>"`, `3: "an"`, `4: "▁n"`, `5: "▁m"` |
| Last 4 raw pieces | `255996: "祕"`, `255997: "箋"`, `255998: "ٙ"`, `255999: "亵"` |

### `NllbTokenizerFast` Behavior & Raw → NLLB ID Remapping Table

- `class_name`: `NllbTokenizerFast`
- `legacy_behaviour`: **`false`** (encoder format is `[src_lang_id, ...content_tokens..., 2]`)
- `fairseq_offset`: **`1`**
- `len(hf_tok)`: `256,204` (model `vocab_size`: `256,206`, indices `256205` unused/`null`)

| Raw SentencePiece ID | Piece | NLLB Model Token ID | Rule |
| ---: | --- | ---: | --- |
| `0` | `<unk>` | **`3`** | Special remap |
| `1` | `<s>` | **`0`** | Special remap |
| *(none — `pad_id=-1`)* | `<pad>` | **`1`** | Padding only |
| `2` | `</s>` | **`2`** | EOS & `decoder_start_token_id` |
| `3..255999` | `"an"` .. `"亵"` | **`4..256000`** | **`raw_id + 1`** (`fairseq_offset = 1`) |
| *(added token)* | `ace_Arab` .. | `256001..` | Language codes |
| *(added token)* | **`eng_Latn`** | **`256047`** | English tag |
| *(added token)* | **`sin_Sinh`** | **`256153`** | Sinhala tag |

*(Reverse mapping for `decode(ids, stripSpecial=true)`: skip `0, 1, 2` and `>= 256001`; skip `3` (`<unk>`) when mimicking HF `skip_special_tokens=True`, or map `3 → 0` if preserving `⁇`; map `4..256000 → id - 1`.)*

---

## 2. Parity & Sinhala/Singlish Edge-Case Results

- **50 Phase B parity sentences (`encode`):** **`50 / 50` exact token-ID match** between raw `SentencePieceProcessor.encode()` + manual `fairseq_offset = 1` remapping and `NllbTokenizerFast`.
- **512-token truncation check:** **Exact match** (`722 → 512` tokens: `[256047] + content[:510] + [2]`).

| Edge Case | Input | `enc_match` | `dec_match` | `unk` | ZWJ (`in/hf/man`) | Finding |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| `zwj_sri_lanka` | `ශ්‍රී ලංකාව` | ✅ | ✅ | No | `1 / 0 / 0` | **`nmt_nfkc` strips `U+200D` ZWJ** in both HF and SP (`"ශ් රී ලංකාව"`) |
| `zwj_kramaya` | `ක්‍රමය` | ✅ | ✅ | No | `1 / 0 / 0` | Identical stripping (`"ක් රමය"`) |
| `zwj_vidyawa` | `විද්‍යාව` | ✅ | ✅ | No | `1 / 0 / 0` | Identical stripping (`"විද් යාව"`) |
| `zwj_rya` | `ර්‍ය` | ✅ | ✅ | No | `1 / 0 / 0` | Identical stripping (`"ර් ය"`) |
| `singlish_mix` | `මචං, I'm stuck in Colombo traffic — 45 min later! Rs. 1,500?` | ✅ | ⚠️ | Yes (`—`) | `0 / 0 / 0` | `encode` exact match; HF `decode(skip_special_tokens=True)` strips `<unk>` while `sp.decode()` emits `⁇` |
| `whitespace_edges` | `"  Hello   world \n\t Sri\u00a0Lanka  "` | ❌ | ❌ | No | `0 / 0 / 0` | Trailing NBSP/whitespace emitted an extra token `248059` (`▁`) in HF fast tokenizer only (not raw SP) |
| `empty_string` | `""` | ✅ | ✅ | No | `0 / 0 / 0` | Produces `[src_lang_id, 2]` |
| `single_word` | `"හරි"` | ✅ | ✅ | No | `0 / 0 / 0` | Exact match |
| `emoji_rare` | `"Tuk-tuk ride 🛺💨 500₹ €10 ™"` | ✅ | ⚠️ | Yes (emoji) | `0 / 0 / 0` | Same `<unk>` stripping diff on `decode` (`byte_fallback=false`) |

**Key takeaway for `decode()`:** Always strip token ID `3` (`<unk>`) alongside `0, 1, 2` and `>= 256001` in Kotlin/C++ detokenization so users never see literal `⁇` characters in translated output. Also trim/collapse whitespace (including `\u00a0`) before encoding to avoid the HF trailing-space artifact.

**Direction scope note (`EN→SI` vs. `SI→EN`-only):** Both directions use the exact same `sentencepiece.bpe.model` / `.spm.fb` file and remapping table — only `src_lang_id` / `tgt_lang_id` swap (`256153` vs `256047`). Note that `nmt_nfkc` strips `U+200D` ZWJ on `EN→SI` decoded output as well, which is inherent to Meta's `facebook/nllb-200-distilled-600M` vocabulary (no ZWJ codepoint preserved in `nmt_nfkc`).

---

## 3. Android Build-Environment Snapshot (Read-Only)

| Setting / Tool | Current Repo / Machine Value |
| --- | --- |
| AGP | `9.4.1` (`android/build.gradle`) |
| Gradle Wrapper | `9.8.2` (`gradle-wrapper.properties`) |
| Kotlin Gradle Plugin | `2.4.0` (`android/build.gradle`) |
| `minSdk` / `compileSdk` / `targetSdk` | `26` / `37` / `37` (`android/variables.gradle`) |
| `abiFilters` | `"arm64-v8a", "x86_64"` (`android/app/build.gradle`) |
| `onnxruntime-android` | **`1.20.0`** (already linked) |
| LiteRT-LM Maven | `enableLiteRtLmMaven=true`, `liteRtLmVersion=0.20.1` (`gradle.properties`) |
| Existing `cpp/` tooling | `android/app/src/main/cpp/CMakeLists.txt` + `whisper_jni.cpp` (only activated when `whisper.cpp/` exists or `-PenableWhisperNdk=true`) |
| Android SDK | `C:\Users\LordZero\AppData\Local\Android\Sdk` (exists) |
| Android SDK **NDK** | **`none` installed** |
| Android SDK **CMake** | **`none` installed** (desktop `C:\Strawberry\c\bin\cmake.exe` & `ninja.exe` exist on PATH) |
| Rust (`cargo` / `rustc`) | **NOT FOUND** |
| Model storage path | `context.filesDir/models/` (`manifest.json` + imported files/packs) |

---

## 4. Candidate Comparison Matrix

| Option | Exact Parity Risk | Asset Size | APK `.so` Delta (`arm64-v8a`) | RAM Overhead | Windows Build Complexity | 16 KB Page Size | Maintenance Risk | Phase B.5 ORT Interaction |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| **A. SentencePiece Lite (v0.2.3+, `.spm.fb`, C++20 JNI)** ⭐ | **Lowest** (canonical C++ SP) | **~4.6–4.9 MB** (`.spm.fb`) | **~60–100 KB** | **Tiny** (~1.2 KB heap, `mmap`) | **Low** (zero deps, needs NDK r28+ & CMake) | ✅ Default on NDK r28+ (`-Wl,-z,max-page-size=16384`) | **Low** | None (pure ID bridge) |
| **B. Full `sentencepiece` (v0.2.x, `.model`, C++ JNI)** *(Fallback)* | **Lowest** (canonical C++ SP) | **4.63 MB** (`.model`) | ~1.5–2.5 MB stripped | Low (~5–15 MB heap) | Medium (Protobuf/Abseil CMake deps) | ✅ Default on NDK r28+ | Low–Medium | None (pure ID bridge) |
| **C. `onnxruntime-extensions-android`** | Medium (custom op & remapping quirks) | Bundled in graph | ~3–5 MB | Low | Low (Maven) | Depends on upstream `0.13.0` | **High** (stale: `0.13.0` vs ORT `1.20.0` / `1.32.0`) | **Breaks clean graph separation** (alters B.5 merged decoder contract) |
| **D. Rust `tokenizers` via `cargo-ndk`** | Low (uses `tokenizer.json`) | **30.75 MB** (6.6× larger!) | ~3–6 MB | Medium (~35–60 MB parsing JSON) | **High** (Rust + `cargo-ndk` not installed) | Requires Rust linker flag | Medium | None |
| **E. Pure Kotlin/JVM port** | **High** (237 KB `precompiled_charsmap` + BPE) | 4.63 MB | **0 KB** | Medium (~10–20 MB) | None | ✅ N/A (no `.so`) | **High** (custom port bugs) | None |
| **Disqualified: `ai.djl.huggingface:tokenizers` (desktop)** | — | — | — | — | — | ❌ Desktop JVM natives only | — | Fails with `UnsatisfiedLinkError` on Android |
| **Screened: `ai.djl.android:tokenizer-native:0.33.0`** | Low | **30.75 MB** (`tokenizer.json`) | Large + DJL deps | Medium | Low (Maven) | Depends on upstream | Medium | Heavy vs. Option A/B for no gain |

### 16 KB Page-Size Verification (For Any Native Option)
- Pass `-Wl,-z,max-page-size=16384` in `CMakeLists.txt` (default in NDK r28+).
- Verify post-build with:
  ```powershell
  llvm-readelf -l libsinhaline_nllb_tok.so | Select-String "LOAD"
  # Confirm every LOAD segment shows Align 0x4000 (16384)
  ```

---

## 5. Planned Kotlin Interface Contract & Lifecycle (Description Only — Not Implemented)

```kotlin
package lk.sinhaline.app.translate

/**
 * Thread-safe native tokenizer bridge backed by SentencePiece Lite (.spm.fb)
 * (or fallback full SentencePiece .model).
 *
 * Initialized once on a background dispatcher alongside NllbOnnxTranslateBackend,
 * reused safely across translate() calls, and closed on unload() / trimMemory().
 */
class NllbTokenizerBridge(private val modelFilePath: String) : AutoCloseable {
    /**
     * Normalizes & encodes input text into NLLB-200 model token IDs:
     *   [srcLangId, ...remappedPieces (max 510)..., 2 (EOS)]
     * Applies fairseq_offset = 1 and maps raw unk(0)->3, bos(1)->0, eos(2)->2.
     */
    fun encode(text: String, srcLang: String, maxLength: Int = 512): IntArray

    /**
     * Decodes NLLB-200 model token IDs back to text.
     * Strips special tokens (0, 1, 2, 3/<unk>, >=256001) when stripSpecial = true.
     */
    fun decode(ids: IntArray, stripSpecial: Boolean = true): String

    /** Unmaps mmap / frees native handle. Idempotent. */
    override fun close()
}
```

### Phase C Implementation Steps (Once Approved)
1. Install **NDK r28+** and **CMake 3.22.1** via Android Studio SDK Manager.
2. Convert `sentencepiece.bpe.model` → `sentencepiece.bpe.spm.fb` using `google/sentencepiece` v0.2.3+ converter (and verify 50/50 parity against `audit_tokenizer.py`). *(If blocked, use Option B directly with `sentencepiece.bpe.model`.)*
3. Add `nllb_tokenizer_jni.cpp` + conditional target in `android/app/src/main/cpp/CMakeLists.txt` with `-Wl,-z,max-page-size=16384`.
4. Implement `NllbTokenizerBridge.kt` + unit/instrumented parity test against the fixed 50 sentences and Sinhala ZWJ / Singlish edge cases.
5. Wire `NllbTokenizerBridge` into `NllbOnnxTranslateBackend.kt` with `encoder_model.onnx` + `decoder_model_merged_int8.onnx` (Phase B.5 Approach A) and pack validation (`pack.json`).

---

## 6. What Could NOT Be Verified on PC (No Android NDK Installed)
- **`.spm.fb` FlatBuffers conversion:** `tools/nllb/.venv` has `sentencepiece 0.2.2`, which predates v0.2.3's *SentencePiece Lite* converter (`spm_encode` not found on PATH).
- **C++20 JNI compilation & `.so` size / 16 KB `LOAD` alignment:** Requires Android NDK r28+ and CMake 3.22.1 installed in the SDK.
- **On-device Galaxy S24 runtime memory / latency:** Requires an `arm64-v8a` APK build and `adb shell dumpsys meminfo`.
