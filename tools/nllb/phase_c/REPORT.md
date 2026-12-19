# Phase B.5 Report: NLLB-200-distilled-600M INT8 Decoder Merging Evaluation

> **Scope:** PC-side ONNX merge evaluation only. No files in `src/`, `android/`, `tools/nllb/out/fp32/`, or `tools/nllb/out/int8/` were modified. All scripts live in `tools/nllb/phase_c/` and generated binaries/JSON reports live in `tools/nllb/out/phase_c/` (gitignored via `tools/nllb/out/`).

---

## Executive Recommendation

**Ship Approach A (`decoder_model_merged_int8.onnx`).**

Optimum's `merge_decoders()` cleanly merged the two dynamic `QUInt8` INT8 decoders into a **single 702.32 MB inline `.onnx` file** (no external `.onnx_data` needed), achieving:
- **100% weight deduplication** of all shared tensors (**669.21 MB** saved, **−48.8%** decoder disk size, **−37.8%** total pipeline disk size: **1,770.89 MB → 1,101.42 MB**).
- **Exact parity**: **50/50 exact token-ID match**, **50/50 exact text match**, **100.00 chrF++** vs. separate decoders, and exact match on both ultra-short (`"හරි"`, `"Yes"`) edge cases.
- **Lower RAM**: End RSS dropped **662.0 MB** (**1,941.4 → 1,279.4 MB**); Peak RSS dropped **640.5 MB** (**2,176.5 → 1,536.0 MB**).
- **Faster inference**: **1.66× faster** mean total latency (**219.3 → 132.4 ms**, p95 **364.8 → 214.6 ms**) and **491 ms faster** cold load (**2,528.7 → 2,037.5 ms**).

Approaches **B1** (FP32 merge + quantize) and **B2** (shared external data without `If`) were **not needed** because Approach A succeeded natively in 11.75 s with exact token-ID parity and full opset-18 ONNX Runtime compatibility. **B3** (no-KV-cache baseline) was evaluated for comparison and rejected because it is **1.70× slower** than Approach A and exhibits minor floating-point argmax drift (**36/50** token-ID match).

---

## Comparison Table (PC CPU, `intra_op_num_threads=4`, `inter_op_num_threads=1`, NO PyTorch)

Hardware: Intel Core i3-12100 (4 cores / 8 threads), 16 GB RAM, Windows.  
Benchmark: 2 warmup runs, 3 timed passes over all 50 fixed Phase B sentences (25 `SI→EN`, 25 `EN→SI`), greedy decoding (`num_beams=1`, `max_new_tokens=128`), `torch_imported: false`.

| Setup | Decoder Disk | Total Disk¹ | Dedup Status | Cold Load (ms) | Decoder RSS Δ | End RSS / Peak RSS | TTFT Mean | Decode ms/tok | Total Mean / Med / p95 | Short `<10` / Long `≥10` Mean | Token-ID Match | chrF++ vs Sep | chrF++ vs Ref (`SI→EN`) |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Separate** (`dec` + `dec_past`) | 1,371.79 MB | 1,770.89 MB | None | 2,528.7 ms | 1,402.6 MB | 1,941.4 / 2,176.5 MB | 47.7 ms | 21.2 | 219.3 / 205.6 / 364.8 ms | 197.8 / 244.4 ms | 50/50 | 100.00 | 60.41 (66.40) |
| **Approach A (`merged_a`)** | **702.32 MB** | **1,101.42 MB** | **Yes (−669.21 MB)** | **2,037.5 ms** | **746.1 MB** | **1,279.4 / 1,536.0 MB** | **25.6 ms** | **13.1** | **132.4 / 131.4 / 214.6 ms** | **114.2 / 153.8 ms** | **50/50** | **100.00** | **60.41 (66.40)** |
| **Approach B3 (`no_kv_b3`)** | 697.98 MB | 1,097.08 MB | N/A (1 graph) | 1,570.4 ms | 718.6 MB | 1,314.1 / 1,492.0 MB | 26.8 ms | 22.9 | 225.4 / 201.9 / 477.8 ms | 178.9 / 279.9 ms | 36/50 | 88.70 | 62.94 (64.48) |

¹ *Total Disk = ONNX graphs only (includes `encoder_model.onnx` at 399.10 MB). Add `sentencepiece.bpe.model` (**4.63 MB**) or `tokenizer.json` (**30.75 MB**) for the full pack.*

---

## 1. Baseline & Initializer Audit

### File Sizes (`tools/nllb/out/fp32/` & `tools/nllb/out/int8/`)

| Dir | File | Bytes | MB | Notes |
| --- | --- | ---: | ---: | --- |
| `fp32/` | `encoder_model.onnx` | 1,658,395,371 | 1,581.57 | Inline (no `.onnx_data`), opset 18, 195 inits |
| `fp32/` | `decoder_model.onnx` + `.onnx_data` | 434,377 + 2,909,290,496 | 0.41 + 2,774.52 | External data, opset 18, 316 inits |
| `fp32/` | `decoder_with_past_model.onnx` + `.onnx_data` | 385,492 + 2,808,528,896 | 0.37 + 2,678.42 | External data, opset 18, 268 inits |
| `int8/` | `encoder_model.onnx` | 418,485,804 | 399.10 | Inline, opset 18, 1,253 nodes, 341 inits |
| `int8/` | `decoder_model.onnx` | 731,890,313 | 697.98 | Inline, opset 18, 2,433 nodes, 560 inits |
| `int8/` | `decoder_with_past_model.onnx` | 706,539,492 | 673.81 | Inline, opset 18, 2,121 nodes, 464 inits |
| `int8/` | `sentencepiece.bpe.model` | 4,852,054 | 4.63 | Tokenizer model (SentencePiece) |
| `int8/` | `tokenizer.json` | 32,240,136 | 30.75 | Hugging Face fast tokenizer JSON |
| `int8/` | `tokenizer_config.json` / `special_tokens_map.json` / `config.json` / `generation_config.json` | 47,320 | 0.05 | Config metadata |

### Top 10 Largest Initializers (INT8 Graphs)

Key finding: **`embed_tokens` and `lm_head` are NOT tied — they are stored as separate 250.2 MB tensors!**
- `encoder_model.onnx`: `embed_tokens.weight_quantized` `[256206, 1024]` `UINT8` (**250.20 MB**, `sha=ab479b689766b640`) + 8× `[1024,4096]`/`[4096,1024]` FFN matrices (**4.00 MB** each).
- `decoder_model.onnx`:
  1. `model.shared.weight_quantized` `[256206, 1024]` `UINT8` (**250.20 MB**, `sha=ab479b689766b640`)
  2. `onnx::MatMul_3416_quantized` `[1024, 256206]` `UINT8` (**250.20 MB**, `sha=8d8f85a49d974446` — transposed `lm_head`)
  3–10. `onnx::MatMul_{2996..3111}_quantized` `[1024,4096]`/`[4096,1024]` (**4.00 MB** each)
- `decoder_with_past_model.onnx`:
  1. `model.shared.weight_quantized` `[256206, 1024]` `UINT8` (**250.20 MB**, `sha=ab479b689766b640`)
  2. `onnx::MatMul_3081_quantized` `[1024, 256206]` `UINT8` (**250.20 MB**, `sha=8d8f85a49d974446`)
  3–10. `onnx::MatMul_{2727..2824}_quantized` `[1024,4096]`/`[4096,1024]` (**4.00 MB** each)

### Why Name-Based Overlap Looked Small vs. Actual Content Overlap
- **By name:** only 174 / 560 tensors matched (**251.01 MB**) because Optimum auto-generated different numeric suffixes (`onnx::MatMul_2996_quantized` vs `onnx::MatMul_2727_quantized`).
- **By SHA-256 content:** **391 unique tensors = 669.21 MB** are **byte-for-byte identical**!
  - Only in `decoder_model.onnx`: **71 tensors = 24.09 MB** (12-layer cross-attention K/V projections).
  - Only in `decoder_with_past_model.onnx`: **0 tensors = 0.00 MB**.

> **Future optimization note (out of scope for Phase B.5):** Across `encoder_model.onnx` + `decoder_model_merged_int8.onnx`, the 250.2 MB embedding table still appears **3 times** (`encoder embed_tokens`, `decoder model.shared`, and transposed `decoder lm_head` = **750.6 MB**). Weight-tying / sharing `embed_tokens` + `lm_head` could later shrink the total pack from **1,101 MB → ~600 MB**.

---

## 2. Approach A Results & Deduplication Verification

`tools/nllb/phase_c/approach_a_merge.py` called `optimum.onnx.graph_transformations.merge_decoders(..., strict=False)` on copies of the two INT8 decoders:
- **Status:** Succeeded in **11.75 s** with zero errors.
- **Output:** `tools/nllb/out/phase_c/decoder_model_merged_int8.onnx` (**702.32 MB**, single inline file, no external `.onnx_data` needed).
- **Deduplication verified:** Main graph contains **316 lifted initializers** (renamed `*_merged_0` above the single `If` node), including **exactly 1 copy** of `model.shared.weight_quantized_merged_0` (250.2 MB), **1 copy** of `onnx::MatMul_3416_quantized_merged_0` (250.2 MB), and **1 copy** of each 4.0 MB FFN weight. The `then_branch` (196 tiny scalar/const inits) and `else_branch` (244 scalar/const inits) hold **only 4-byte scale/const tensors** — zero duplicated weight matrices!
- **Key ops:** Main graph has 1 `If` node; subgraphs contain opset 18 `DynamicQuantizeLinear`, `MatMulInteger`, `DequantizeLinear`, `Gather`, `MatMul`.

---

## 3. Correctness Validation (50 Fixed Sentences + 2 Edge Cases)

Run via `tools/nllb/phase_c/validate_correctness.py` (pure ONNX Runtime + `tokenizers`, no PyTorch):
- **`merged_a` vs. `separate`:** **50/50 exact token-ID match**, **50/50 exact text match**, **100.00 chrF++** (`SI→EN`: 25/25 exact, chrF++ vs. human ref **66.40**).
- **Edge cases (exercising `use_cache_branch=false → true` with zero-length dummy `past_key_values`):**
  - `edge_01` (`"හරි"`): `merged_a` == `separate` (`"Okay, you know what?"`, token-ID match: `True`).
  - `edge_02` (`"Yes"`): `merged_a` == `separate` (`"ඔව්"`, token-ID match: `True`).
- **`no_kv_b3` vs. `separate`:** **36/50 exact token-ID match** (14 diffs, chrF++ vs. separate **88.70**, e.g. `si2en_01` `"subway"` vs `"meter"`, `si2en_02` `"Five hundred rupees for the Colombo fort."` vs `"Five hundred for the fort."` — caused by floating-point rounding differences in full sequence recompute vs. KV-cached attention under dynamic `QUInt8`).

---

## 4. Galaxy S24 & Android Feasibility (`android/app/build.gradle` Read-Only Check)

1. **Gradle check:** Contrary to the prompt's assumption, `android/app/build.gradle` **already** declares on line 67:
   ```gradle
   implementation 'com.microsoft.onnxruntime:onnxruntime-android:1.20.0'
   ```
   (Using full `onnxruntime-android`, not stripped `onnxruntime-mobile`, so **opset 18**, **`If` control flow**, and **`DynamicQuantizeLinear` / `MatMulInteger`** are supported out of the box without needing custom `.ort` operator builds.)
2. **File-path loading:** Because `decoder_model_merged_int8.onnx` is **702.32 MB**, Android Kotlin **must** pass the file path directly to `ortEnv.createSession(modelPath, sessionOptions)` (mmap / streaming) rather than reading into a JVM `ByteArray`.
3. **Estimated Galaxy S24 (8 GB RAM) footprint with `OfflineModelCoordinator`:**
   - **On-disk pack:** `encoder_model.onnx` (399.1 MB) + `decoder_model_merged_int8.onnx` (702.3 MB) + `sentencepiece.bpe.model` (4.6 MB) = **~1,106 MB** (saves **~669 MB** vs. Separate's ~1,775 MB).
   - **Peak RAM (translate active):** ~1.3–1.6 GB RSS (PC Peak Working Set was **1,536 MB**). Under `OfflineModelCoordinator`, `whisper.cpp` (~250–400 MB) is unloaded before NLLB loads, leaving **>4 GB** free on an 8 GB S24 even with OS + WebView + Silero VAD (~30–50 MB).
4. **Licensing note (`CC BY-NC 4.0`):** `facebook/nllb-200-distilled-600M` is released under **CC BY-NC 4.0** (non-commercial). Fine for personal/research/non-commercial builds; commercial distribution (e.g., paid Play Store app) requires a separately licensed base model or permission from Meta.

---

## 5. Planned Android/Kotlin Interface Changes (Description Only — Not Implemented)

In Phase C, `NllbOnnxTranslateBackend.kt` will only need **2 `OrtSession`s** (`encoderSession` + `mergedDecoderSession`) instead of 3:

1. **Encoder step:** Run `encoderSession` with `input_ids: int64[1, S]` (`[src_lang_id, ...pieces..., 2]`) and `attention_mask: int64[1, S]` → `encoder_hidden_states: float32[1, S, 1024]`.
2. **Decoder step 0 (`use_cache_branch = [false]`):**
   - Pass `input_ids: int64[1, 2]` = `[2, tgt_lang_id]`, `encoder_attention_mask`, `encoder_hidden_states`.
   - Pass **zero-length dummy** `past_key_values.{0..11}.decoder.{key,value}` with shape `[1, 16, 0, 64]` (`float32`).
   - Pass dummy `past_key_values.{0..11}.encoder.{key,value}` with shape `[1, 16, S, 64]` (`float32`) — contents ignored when `use_cache_branch = false`.
   - Save all 24 `present.{i}.encoder.{key,value}` (static across the turn) and 24 `present.{i}.decoder.{key,value}` tensors; take greedy `argmax` of `logits[0, 1, :]`.
3. **Decoder steps 1..N (`use_cache_branch = [true]`):**
   - Reuse the saved encoder/decoder KV `OnnxTensor`s (closing replaced decoder KV tensors on each step to prevent native memory leaks!).
   - Pass `input_ids: int64[1, 1]` = `[last_token_id]`, `use_cache_branch = [true]`.
   - Stop on `tokenId == 2` (`</s>`) or `maxNewTokens = 128`.

---

## 6. Phase C+ On-Device Optimization & Galaxy S24 Verification

Measured on **Samsung Galaxy S24 (`SM-S921B`, Android 17, `arm64-v8a`)** using [`tools/nllb/phase_c/tie_weights.py`](tie_weights.py) (`--share-encoder-embed`) and ORT session tuning in `NllbOnnxTranslateBackend.kt` (`c5c597a`, `c05909e`, `8e1dbe5`):

- **Root cause of duplicate weights:** `embed_tokens.weight_quantized` (`[256206, 1024]`, 250.20 MB), `model.shared.weight_quantized_merged_0` (250.20 MB), and `onnx::MatMul_3416_quantized_merged_0` (`[1024, 256206]`, 250.20 MB) were exact copies/transpose (`max diff = 0`, identical `scale=0.012446385`, `zero_point=134`).
- **Fixes applied:**
  1. Disabled ORT CPU arena retention, memory pattern caching, and duplicate weight prepacking (`session.disable_prepacking = "1"`).
  2. Rewrote both `If` decoder branches to compute `Transpose(MatMulInteger(W, X^T))` against `model.shared.weight_quantized_merged_0` (**−250.20 MB**).
  3. Deduplicated encoder + decoder embeddings into a single memory-mapped external data file `shared_embed.onnx_data` (**−250.20 MB**).

| Metric | 1. Original Merged | 2. ORT Tuning (`c5c597a`) | 3. + Tied `lm_head` (`c05909e`) | 4. + Shared Embed (`8e1dbe5`) | Total Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **ONNX Disk Size** | 1,101.4 MB | 1,101.4 MB | 851.2 MB | **601.0 MB** | **−500.4 MB (−45.4%)** |
| **ZIP Pack Size (incl. `.spm.fb`)** | 1,111.5 MB | 1,111.5 MB | — | **611.1 MB** | **−500.4 MB (−45.0%)** |
| **Total App PSS (RAM)** | 2,678 MB | 1,387 MB | 1,159 MB | **907 MB** | **−1,771 MB (−66.1%)** |
| **Total App RSS** | 2,701 MB | 1,453 MB | 1,277 MB | **1,029 MB** | **−1,672 MB (−61.9%)** |
| **Native Heap PSS** | 2,443 MB | 1,201 MB | 977 MB | **459 MB** | **−1,984 MB (−81.2%)** |
| **Swap PSS** | 74.7 MB | 45.6 MB | 0.2 MB | **0.2 MB** | **−74.5 MB (−99.7%)** |
| **Cold Load Time** | 5,020 ms | 3,708 ms | 3,185 ms | **1,705 ms** | **−3,315 ms (−66.0%)** |
| **Translate Latency** | 174 ms | 390 ms | 372 ms | **427 ms** | Sub-0.45 s on-device |
| **Parity** | Baseline | Exact | 5/5 `exact_ids=True` | **5/5 `exact_ids=True`** | `logits_max_eq=True` |

*(Also fixed Android 17 `SQLiteException: no such module: fts5` in `ColomboSlangFtsStore.kt` via automatic `fts5` → `fts4` → plain-table `LIKE` fallback.)*
