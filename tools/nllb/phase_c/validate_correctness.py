#!/usr/bin/env python3
"""Correctness validation for NLLB-200 INT8 decoder setups (NO PyTorch imported).

Compares:
  - separate: encoder + decoder_model.onnx + decoder_with_past_model.onnx
  - merged_a: encoder + decoder_model_merged_int8.onnx (Approach A)
  - no_kv_b3: encoder + decoder_model.onnx alone (Approach B3, no KV-cache)

Uses the exact 50 sentences from tools/nllb/parity_test.py plus 2 ultra-short
edge-case inputs (1-2 tokens) to exercise use_cache_branch=false -> true and
zero-length dummy past_key_values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import sacrebleu
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools" / "nllb"))
from parity_test import TEST_SENTENCES  # noqa: E402

INT8_DIR = ROOT / "tools" / "nllb" / "out" / "int8"
PHASE_C_DIR = ROOT / "tools" / "nllb" / "out" / "phase_c"
OUT_JSON = PHASE_C_DIR / "correctness_report.json"

LANG_IDS = {
    "sin_Sinh": 256153,
    "eng_Latn": 256047,
}
EOS_ID = 2
DECODER_START_ID = 2
PAD_ID = 1
NUM_LAYERS = 12
NUM_HEADS = 16
HEAD_DIM = 64
MAX_NEW_TOKENS = 128

# 2 ultra-short edge-case inputs (1-2 content tokens)
EDGE_CASES = [
    {"id": "edge_01", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "හරි", "ref": "Okay"},
    {"id": "edge_02", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Yes", "ref": "ඔව්"},
]


def load_tokenizer() -> Tokenizer:
    return Tokenizer.from_file(str(INT8_DIR / "tokenizer.json"))


def encode_input(tok: Tokenizer, text: str, src_lang: str) -> tuple[np.ndarray, np.ndarray]:
    # Disable automatic post-processor so we match exact NLLB format: [src_lang_id, ...pieces..., </s>]
    raw = tok.encode(text, add_special_tokens=False).ids
    ids = [LANG_IDS[src_lang]] + raw + [EOS_ID]
    input_ids = np.array([ids], dtype=np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)
    return input_ids, attention_mask


def decode_tokens(tok: Tokenizer, token_ids: list[int]) -> str:
    filtered = [t for t in token_ids if t not in (0, PAD_ID, EOS_ID, 256047, 256153)]
    return tok.decode(filtered, skip_special_tokens=True).strip()


def run_separate(
    enc: ort.InferenceSession,
    dec: ort.InferenceSession,
    dec_past: ort.InferenceSession,
    input_ids: np.ndarray,
    attn_mask: np.ndarray,
    tgt_lang_id: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[int]:
    enc_out = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]

    # Step 0: [decoder_start_id, tgt_lang_id]
    dec_input = np.array([[DECODER_START_ID, tgt_lang_id]], dtype=np.int64)
    outputs = dec.run(
        None,
        {
            "encoder_attention_mask": attn_mask,
            "input_ids": dec_input,
            "encoder_hidden_states": enc_out,
        },
    )
    out_names = [o.name for o in dec.get_outputs()]
    out_map = dict(zip(out_names, outputs))
    next_token = int(np.argmax(out_map["logits"][0, -1, :]))

    generated = [tgt_lang_id, next_token]
    if next_token == EOS_ID:
        return generated

    # Cache encoder KV (static) and decoder KV (updated each step)
    past_kv: dict[str, np.ndarray] = {}
    for i in range(NUM_LAYERS):
        past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
        past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
        past_kv[f"past_key_values.{i}.encoder.key"] = out_map[f"present.{i}.encoder.key"]
        past_kv[f"past_key_values.{i}.encoder.value"] = out_map[f"present.{i}.encoder.value"]

    past_out_names = [o.name for o in dec_past.get_outputs()]
    while len(generated) - 1 < max_new_tokens:
        feeds = {
            "encoder_attention_mask": attn_mask,
            "input_ids": np.array([[next_token]], dtype=np.int64),
            **past_kv,
        }
        p_out = dec_past.run(None, feeds)
        p_map = dict(zip(past_out_names, p_out))
        next_token = int(np.argmax(p_map["logits"][0, -1, :]))
        generated.append(next_token)
        if next_token == EOS_ID:
            break
        for i in range(NUM_LAYERS):
            past_kv[f"past_key_values.{i}.decoder.key"] = p_map[f"present.{i}.decoder.key"]
            past_kv[f"past_key_values.{i}.decoder.value"] = p_map[f"present.{i}.decoder.value"]

    return generated


def run_merged(
    enc: ort.InferenceSession,
    dec_merged: ort.InferenceSession,
    input_ids: np.ndarray,
    attn_mask: np.ndarray,
    tgt_lang_id: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[int]:
    enc_out = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
    src_len = input_ids.shape[1]

    # Zero-length dummy past_key_values for step 0 (use_cache_branch=False)
    empty_dec = np.zeros((1, NUM_HEADS, 0, HEAD_DIM), dtype=np.float32)
    empty_enc = np.zeros((1, NUM_HEADS, src_len, HEAD_DIM), dtype=np.float32)
    past_kv: dict[str, np.ndarray] = {}
    for i in range(NUM_LAYERS):
        past_kv[f"past_key_values.{i}.decoder.key"] = empty_dec
        past_kv[f"past_key_values.{i}.decoder.value"] = empty_dec
        past_kv[f"past_key_values.{i}.encoder.key"] = empty_enc
        past_kv[f"past_key_values.{i}.encoder.value"] = empty_enc

    out_names = [o.name for o in dec_merged.get_outputs()]

    # Step 0: use_cache_branch = False
    feeds = {
        "encoder_attention_mask": attn_mask,
        "input_ids": np.array([[DECODER_START_ID, tgt_lang_id]], dtype=np.int64),
        "encoder_hidden_states": enc_out,
        "use_cache_branch": np.array([False], dtype=np.bool_),
        **past_kv,
    }
    outputs = dec_merged.run(None, feeds)
    out_map = dict(zip(out_names, outputs))
    next_token = int(np.argmax(out_map["logits"][0, -1, :]))

    generated = [tgt_lang_id, next_token]
    if next_token == EOS_ID:
        return generated

    for i in range(NUM_LAYERS):
        past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
        past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
        past_kv[f"past_key_values.{i}.encoder.key"] = out_map[f"present.{i}.encoder.key"]
        past_kv[f"past_key_values.{i}.encoder.value"] = out_map[f"present.{i}.encoder.value"]

    # Steps 1..N: use_cache_branch = True
    use_cache_true = np.array([True], dtype=np.bool_)
    while len(generated) - 1 < max_new_tokens:
        feeds = {
            "encoder_attention_mask": attn_mask,
            "input_ids": np.array([[next_token]], dtype=np.int64),
            "encoder_hidden_states": enc_out,
            "use_cache_branch": use_cache_true,
            **past_kv,
        }
        outputs = dec_merged.run(None, feeds)
        out_map = dict(zip(out_names, outputs))
        next_token = int(np.argmax(out_map["logits"][0, -1, :]))
        generated.append(next_token)
        if next_token == EOS_ID:
            break
        for i in range(NUM_LAYERS):
            past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
            past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]

    return generated


def run_no_kv(
    enc: ort.InferenceSession,
    dec: ort.InferenceSession,
    input_ids: np.ndarray,
    attn_mask: np.ndarray,
    tgt_lang_id: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[int]:
    enc_out = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
    generated = [tgt_lang_id]
    dec_seq = [DECODER_START_ID, tgt_lang_id]

    while len(generated) - 1 < max_new_tokens:
        dec_input = np.array([dec_seq], dtype=np.int64)
        logits = dec.run(
            ["logits"],
            {
                "encoder_attention_mask": attn_mask,
                "input_ids": dec_input,
                "encoder_hidden_states": enc_out,
            },
        )[0]
        next_token = int(np.argmax(logits[0, -1, :]))
        generated.append(next_token)
        dec_seq.append(next_token)
        if next_token == EOS_ID:
            break

    return generated


def score_setup(
    name: str,
    items: list[dict[str, str]],
    ref_ids: list[list[int]],
    ref_texts: list[str],
    cand_ids: list[list[int]],
    cand_texts: list[str],
) -> dict[str, Any]:
    human_refs = [x["ref"] for x in items]
    tok_matches = sum(1 for a, b in zip(ref_ids, cand_ids) if a == b)
    txt_matches = sum(1 for a, b in zip(ref_texts, cand_texts) if a == b)

    chrf = sacrebleu.metrics.CHRF(word_order=2)
    vs_sep = round(chrf.corpus_score(cand_texts, [ref_texts]).score, 2)
    vs_ref = round(chrf.corpus_score(cand_texts, [human_refs]).score, 2)

    si_idx = [i for i, x in enumerate(items) if x["dir"] == "si->en"]
    si_tok = sum(1 for i in si_idx if ref_ids[i] == cand_ids[i])
    si_txt = sum(1 for i in si_idx if ref_texts[i] == cand_texts[i])
    si_vs_sep = round(
        chrf.corpus_score([cand_texts[i] for i in si_idx], [[ref_texts[i] for i in si_idx]]).score, 2
    )
    si_vs_ref = round(
        chrf.corpus_score([cand_texts[i] for i in si_idx], [[human_refs[i] for i in si_idx]]).score, 2
    )

    diffs = []
    for i, item in enumerate(items):
        if ref_ids[i] != cand_ids[i] or ref_texts[i] != cand_texts[i]:
            diffs.append(
                {
                    "id": item["id"],
                    "dir": item["dir"],
                    "src": item["src"],
                    "ref": item["ref"],
                    "separate_text": ref_texts[i],
                    "cand_text": cand_texts[i],
                    "separate_ids": ref_ids[i],
                    "cand_ids": cand_ids[i],
                }
            )

    return {
        "name": name,
        "count": len(items),
        "token_id_exact_matches": tok_matches,
        "text_exact_matches": txt_matches,
        "chrfpp_vs_separate": vs_sep,
        "chrfpp_vs_ref": vs_ref,
        "si_to_en": {
            "count": len(si_idx),
            "token_id_exact_matches": si_tok,
            "text_exact_matches": si_txt,
            "chrfpp_vs_separate": si_vs_sep,
            "chrfpp_vs_ref": si_vs_ref,
        },
        "diffs": diffs,
    }


def main() -> int:
    PHASE_C_DIR.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer()
    all_items = TEST_SENTENCES + EDGE_CASES

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1

    print("[validate] Loading encoder + separate decoders...")
    enc = ort.InferenceSession(str(INT8_DIR / "encoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(INT8_DIR / "decoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
    dec_past = ort.InferenceSession(str(INT8_DIR / "decoder_with_past_model.onnx"), opts, providers=["CPUExecutionProvider"])

    sep_ids, sep_texts = [], []
    for item in all_items:
        ids, mask = encode_input(tok, item["src"], item["src_lang"])
        out_ids = run_separate(enc, dec, dec_past, ids, mask, LANG_IDS[item["tgt_lang"]])
        sep_ids.append(out_ids)
        sep_texts.append(decode_tokens(tok, out_ids))

    # Free dec_past before loading merged
    del dec_past

    print("[validate] Running Approach B3 (decoder_model.onnx alone, no KV-cache)...")
    b3_ids, b3_texts = [], []
    for item in all_items:
        ids, mask = encode_input(tok, item["src"], item["src_lang"])
        out_ids = run_no_kv(enc, dec, ids, mask, LANG_IDS[item["tgt_lang"]])
        b3_ids.append(out_ids)
        b3_texts.append(decode_tokens(tok, out_ids))

    del dec

    print("[validate] Loading Approach A merged decoder...")
    dec_merged = ort.InferenceSession(str(PHASE_C_DIR / "decoder_model_merged_int8.onnx"), opts, providers=["CPUExecutionProvider"])

    a_ids, a_texts = [], []
    for item in all_items:
        ids, mask = encode_input(tok, item["src"], item["src_lang"])
        out_ids = run_merged(enc, dec_merged, ids, mask, LANG_IDS[item["tgt_lang"]])
        a_ids.append(out_ids)
        a_texts.append(decode_tokens(tok, out_ids))

    # Score on the 50 standard sentences and also report the 2 edge cases
    n50 = len(TEST_SENTENCES)
    report = {
        "separate_50": score_setup("separate", TEST_SENTENCES, sep_ids[:n50], sep_texts[:n50], sep_ids[:n50], sep_texts[:n50]),
        "merged_a_50": score_setup("merged_a", TEST_SENTENCES, sep_ids[:n50], sep_texts[:n50], a_ids[:n50], a_texts[:n50]),
        "no_kv_b3_50": score_setup("no_kv_b3", TEST_SENTENCES, sep_ids[:n50], sep_texts[:n50], b3_ids[:n50], b3_texts[:n50]),
        "edge_cases": [
            {
                "id": EDGE_CASES[i]["id"],
                "src": EDGE_CASES[i]["src"],
                "separate_text": sep_texts[n50 + i],
                "merged_a_text": a_texts[n50 + i],
                "no_kv_b3_text": b3_texts[n50 + i],
                "merged_a_token_match": sep_ids[n50 + i] == a_ids[n50 + i],
                "no_kv_b3_token_match": sep_ids[n50 + i] == b3_ids[n50 + i],
                "separate_ids": sep_ids[n50 + i],
                "merged_a_ids": a_ids[n50 + i],
            }
            for i in range(len(EDGE_CASES))
        ],
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Correctness Summary (50 sentences, greedy, pure ONNX Runtime) ===")
    for key in ["separate_50", "merged_a_50", "no_kv_b3_50"]:
        r = report[key]
        print(
            f"  {r['name']:10s}: tok_match={r['token_id_exact_matches']}/50 | "
            f"txt_match={r['text_exact_matches']}/50 | "
            f"chrF++(vs sep)={r['chrfpp_vs_separate']} | chrF++(vs ref)={r['chrfpp_vs_ref']} | "
            f"SI->EN: tok={r['si_to_en']['token_id_exact_matches']}/25, chrF++={r['si_to_en']['chrfpp_vs_ref']}"
        )
        if r["diffs"]:
            print(f"    Diffs ({len(r['diffs'])}):")
            for d in r["diffs"][:10]:
                print(f"      [{d['id']}] SEP='{d['separate_text']}' vs CAND='{d['cand_text']}'")

    print("\n=== Edge Cases (1-2 tokens, use_cache_branch=false->true) ===")
    for e in report["edge_cases"]:
        print(
            f"  [{e['id']}] '{e['src']}' -> SEP='{e['separate_text']}' | "
            f"MERGED='{e['merged_a_text']}' (tok_match={e['merged_a_token_match']}) | "
            f"NO_KV='{e['no_kv_b3_text']}' (tok_match={e['no_kv_b3_token_match']})"
        )

    print(f"\nSaved correctness report to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
