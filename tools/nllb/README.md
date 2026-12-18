# NLLB-200 ONNX Export, Quantization & Parity Tooling (`tools/nllb`)

Python tooling (not packaged into the Android APK) for exporting a pretrained or fine-tuned `facebook/nllb-200-distilled-600M` PyTorch checkpoint to ONNX, applying dynamic INT8 quantization, and verifying translation parity against PyTorch on CPU.

---

## Setup

Create an isolated virtual environment (recommended so `transformers<4.58` required by `optimum-onnx` does not conflict with system packages):

```powershell
python -m venv tools\nllb\.venv --system-site-packages
.\tools\nllb\.venv\Scripts\python.exe -m pip install -r tools\nllb\requirements.txt
```

---

## Pipeline Usage (Pretrained or Fine-Tuned Checkpoint)

Any fine-tuned NLLB-200 checkpoint that keeps the same `m2m_100` architecture and SentencePiece tokenizer works as a drop-in swap by passing its local folder (or Hugging Face repo ID) to `--model-path`:

### 1. Export PyTorch → FP32 ONNX

```powershell
.\tools\nllb\.venv\Scripts\python.exe tools\nllb\export_onnx.py `
  --model-path <path-to-finetuned-checkpoint-or-hf-id> `
  --output-dir tools\nllb\out\fp32
```

- Uses Hugging Face Optimum (`task="text2text-generation-with-past"`, opset `18`).
- Because NLLB-600M FP32 decoders exceed the 2 GiB protobuf serialization limit (~2.7 GB each), `export_onnx.py` automatically falls back to keeping separate `encoder_model.onnx`, `decoder_model.onnx`, and `decoder_with_past_model.onnx` when FP32 decoder merging hits the protobuf limit.

### 2. Dynamic INT8 Quantization

```powershell
.\tools\nllb\.venv\Scripts\python.exe tools\nllb\quantize_int8.py `
  --input-dir tools\nllb\out\fp32 `
  --output-dir tools\nllb\out\int8
```

- Applies `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)` to each `.onnx` graph and copies all tokenizer/config assets into the output directory.

### 3. Run 50-Sentence PyTorch vs ONNX INT8 Parity Test

```powershell
.\tools\nllb\.venv\Scripts\python.exe tools\nllb\parity_test.py `
  --pytorch-model <path-to-finetuned-checkpoint-or-hf-id> `
  --onnx-dir tools\nllb\out\int8 `
  --output-json tools\nllb\out\parity_report.json
```

---

## Verified Baseline Results (`facebook/nllb-200-distilled-600M`, PC CPU)

Measured on Windows PC CPU (`onnxruntime 1.32.0`, `torch 2.13.0+cpu`, greedy decoding `num_beams=1`, `max_new_tokens=128`, 50 fixed sentences: 25 `SI→EN` + 25 `EN→SI`):

### File Sizes (FP32 → Dynamic INT8)

| Artifact | FP32 ONNX (MB) | INT8 ONNX (MB) | Ratio |
| --- | ---: | ---: | ---: |
| `encoder_model.onnx` | 1,581.57 | **399.10** | 25.2% |
| `decoder_model.onnx` | 2,774.93 | **697.98** | 25.2% |
| `decoder_with_past_model.onnx` | 2,678.79 | **673.81** | 25.2% |
| **Total ONNX weights** | **7,035.29** | **1,770.89** | **25.2%** |
| `sentencepiece.bpe.model` | 4.63 | 4.63 | — |

### Parity & Latency (50 Sentences, PC CPU)

| Metric | Overall (50) | `SI → EN` (25) | `EN → SI` (25) |
| --- | ---: | ---: | ---: |
| **Exact Match (ONNX INT8 vs PyTorch FP32)** | **39/50 (78.0%)** | 22/25 (88.0%) | 17/25 (68.0%) |
| **chrF++ (ONNX INT8 vs PyTorch FP32)** | **91.63** | 95.70 | 87.75 |
| **chrF++ vs Human Reference (PyTorch FP32)** | 63.36 | — | — |
| **chrF++ vs Human Reference (ONNX INT8)** | 60.90 | — | — |
| **Quality Delta (`Δ chrF++` vs Ref)** | **−2.46** | — | — |
| **PyTorch CPU Latency (mean / median / p95)** | 680.0 / 503.9 / 825.8 ms | — | — |
| **ONNX INT8 CPU Latency (mean / median / p95)** | **407.3 / 416.3 / 544.7 ms** | — | — |

ONNX INT8 runs **1.67× faster** than PyTorch FP32 on PC CPU with a **−2.46 chrF++** delta against reference translations (**91.63 chrF++** agreement with PyTorch outputs; **95.70** on `SI→EN`).

---

## Special-Token & ONNX Tensor Contract (For Phase C Android Backend)

All fine-tuned NLLB-200 checkpoints share these exact token IDs (`vocab_size = 256206`):

| Token | String | Token ID | Role |
| --- | --- | ---: | --- |
| Sinhala language tag | `sin_Sinh` | `256153` | Source prefix (`SI→EN`) or forced first decoder token (`EN→SI`) |
| English language tag | `eng_Latn` | `256047` | Source prefix (`EN→SI`) or forced first decoder token (`SI→EN`) |
| BOS | `<s>` | `0` | Unused for encoder input (language tag replaces BOS) |
| PAD | `<pad>` | `1` | Padding token |
| EOS / Decoder Start | `</s>` | `2` | Appended to encoder input; also `decoder_start_token_id` and stop token |
| UNK | `<unk>` | `3` | Unknown token |

### Encoding & Decoding Loop

1. **Encoder input (`encoder_model.onnx`):**
   - `input_ids` (`int64[1, S]`): `[src_lang_id, ...sentencepiece_ids..., 2]`
     - Example (`SI→EN`, `"මේක කීයද?"`): `[256153, 35822, 55044, 248571, 248754, 248130, 2]`
     - Example (`EN→SI`, `"How much is this?"`): `[256047, 13374, 9788, 248, 3423, 248130, 2]`
   - `attention_mask` (`int64[1, S]`): all `1`s.
   - Output: `last_hidden_state` (`float32[1, S, 1024]`).

2. **Decoder step 0 (`decoder_model.onnx`, no KV-cache yet):**
   - Inputs:
     - `encoder_attention_mask`: `int64[1, S]`
     - `input_ids`: `int64[1, 2]` = `[2, tgt_lang_id]` (starts with `decoder_start_token_id = 2`, followed by forced target language token `256047` or `256153`)
     - `encoder_hidden_states`: `float32[1, S, 1024]`
   - Outputs:
     - `logits`: `float32[1, 2, 256206]` → take `argmax` at position `1` for the first generated content token.
     - 24 decoder KV tensors: `present.{0..11}.decoder.{key,value}` (`float32[1, 16, 2, 64]`).
     - 24 encoder KV tensors: `present.{0..11}.encoder.{key,value}` (`float32[1, 16, S, 64]`) — **static across all subsequent steps**.

3. **Decoder steps 1..N (`decoder_with_past_model.onnx`, KV-cache loop):**
   - Inputs (50 tensors):
     - `encoder_attention_mask`: `int64[1, S]`
     - `input_ids`: `int64[1, 1]` = `[last_generated_token_id]`
     - `past_key_values.{0..11}.decoder.{key,value}` (from previous step's `present.{i}.decoder.{key,value}`)
     - `past_key_values.{0..11}.encoder.{key,value}` (reused from step 0)
   - Outputs (25 tensors):
     - `logits`: `float32[1, 1, 256206]` → greedy `argmax` for next token.
     - Updated `present.{0..11}.decoder.{key,value}` (`float32[1, 16, past_len + 1, 64]`).

4. **Termination & Detokenization:**
   - Stop when `next_token_id == 2` (`</s>`) or generated length reaches `max_new_tokens` (default `128`).
   - Strip special tokens (`0`, `1`, `2`, `256047`, `256153`) and decode via SentencePiece.
