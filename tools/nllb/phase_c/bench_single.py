#!/usr/bin/env python3
"""Isolated ONNX Runtime CPU benchmark for ONE NLLB-200 INT8 decoder setup.

MUST run in a fresh Python process with NO PyTorch imported so RSS / PeakWorkingSet
reflects only ONNX Runtime + model weights + runtime buffers.

Usage:
    python bench_single.py --mode separate|merged_a|no_kv_b3
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
INT8_DIR = ROOT / "tools" / "nllb" / "out" / "int8"
PHASE_C_DIR = ROOT / "tools" / "nllb" / "out" / "phase_c"
PARITY_JSON = ROOT / "tools" / "nllb" / "out" / "parity_report.json"


def load_test_sentences() -> list[dict[str, str]]:
    data = json.loads(PARITY_JSON.read_text(encoding="utf-8"))
    items = []
    for row in data["rows"]:
        src_lang, tgt_lang = ("sin_Sinh", "eng_Latn") if row["dir"] == "si->en" else ("eng_Latn", "sin_Sinh")
        items.append(
            {
                "id": row["id"],
                "dir": row["dir"],
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "src": row["src"],
                "ref": row["ref"],
            }
        )
    return items

LANG_IDS = {"sin_Sinh": 256153, "eng_Latn": 256047}
EOS_ID = 2
DECODER_START_ID = 2
NUM_LAYERS = 12
NUM_HEADS = 16
HEAD_DIM = 64
MAX_NEW_TOKENS = 128

INTRA_THREADS = 4
INTER_THREADS = 1


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> tuple[float, float]:
    """Return (current_working_set_mb, peak_working_set_mb) on 64-bit Windows."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        ctypes.wintypes.DWORD,
    ]
    kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    handle = kernel32.GetCurrentProcess()
    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    ok = kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    if not ok:
        return (0.0, 0.0)
    return (
        round(pmc.WorkingSetSize / (1024 * 1024), 1),
        round(pmc.PeakWorkingSetSize / (1024 * 1024), 1),
    )


def encode_input(tok: Tokenizer, text: str, src_lang: str) -> tuple[np.ndarray, np.ndarray]:
    raw = tok.encode(text, add_special_tokens=False).ids
    ids = [LANG_IDS[src_lang]] + raw + [EOS_ID]
    arr = np.array([ids], dtype=np.int64)
    return arr, np.ones_like(arr, dtype=np.int64)


def run_one_separate(
    enc: ort.InferenceSession,
    dec: ort.InferenceSession,
    dec_past: ort.InferenceSession,
    dec_out_names: list[str],
    past_out_names: list[str],
    input_ids: np.ndarray,
    attn_mask: np.ndarray,
    tgt_lang_id: int,
) -> tuple[float, float, int]:
    t0 = time.perf_counter()
    enc_out = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
    outputs = dec.run(
        None,
        {
            "encoder_attention_mask": attn_mask,
            "input_ids": np.array([[DECODER_START_ID, tgt_lang_id]], dtype=np.int64),
            "encoder_hidden_states": enc_out,
        },
    )
    t_first = time.perf_counter()
    out_map = dict(zip(dec_out_names, outputs))
    next_token = int(np.argmax(out_map["logits"][0, -1, :]))
    gen_count = 1
    if next_token != EOS_ID:
        past_kv: dict[str, np.ndarray] = {}
        for i in range(NUM_LAYERS):
            past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
            past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
            past_kv[f"past_key_values.{i}.encoder.key"] = out_map[f"present.{i}.encoder.key"]
            past_kv[f"past_key_values.{i}.encoder.value"] = out_map[f"present.{i}.encoder.value"]
        while gen_count < MAX_NEW_TOKENS:
            p_out = dec_past.run(
                None,
                {
                    "encoder_attention_mask": attn_mask,
                    "input_ids": np.array([[next_token]], dtype=np.int64),
                    **past_kv,
                },
            )
            p_map = dict(zip(past_out_names, p_out))
            next_token = int(np.argmax(p_map["logits"][0, -1, :]))
            gen_count += 1
            if next_token == EOS_ID:
                break
            for i in range(NUM_LAYERS):
                past_kv[f"past_key_values.{i}.decoder.key"] = p_map[f"present.{i}.decoder.key"]
                past_kv[f"past_key_values.{i}.decoder.value"] = p_map[f"present.{i}.decoder.value"]
    t_end = time.perf_counter()
    return (t_first - t0) * 1000.0, (t_end - t0) * 1000.0, gen_count


def run_one_merged(
    enc: ort.InferenceSession,
    dec_merged: ort.InferenceSession,
    out_names: list[str],
    input_ids: np.ndarray,
    attn_mask: np.ndarray,
    tgt_lang_id: int,
) -> tuple[float, float, int]:
    t0 = time.perf_counter()
    enc_out = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
    src_len = input_ids.shape[1]
    empty_dec = np.zeros((1, NUM_HEADS, 0, HEAD_DIM), dtype=np.float32)
    empty_enc = np.zeros((1, NUM_HEADS, src_len, HEAD_DIM), dtype=np.float32)
    past_kv: dict[str, np.ndarray] = {}
    for i in range(NUM_LAYERS):
        past_kv[f"past_key_values.{i}.decoder.key"] = empty_dec
        past_kv[f"past_key_values.{i}.decoder.value"] = empty_dec
        past_kv[f"past_key_values.{i}.encoder.key"] = empty_enc
        past_kv[f"past_key_values.{i}.encoder.value"] = empty_enc
    outputs = dec_merged.run(
        None,
        {
            "encoder_attention_mask": attn_mask,
            "input_ids": np.array([[DECODER_START_ID, tgt_lang_id]], dtype=np.int64),
            "encoder_hidden_states": enc_out,
            "use_cache_branch": np.array([False], dtype=np.bool_),
            **past_kv,
        },
    )
    t_first = time.perf_counter()
    out_map = dict(zip(out_names, outputs))
    next_token = int(np.argmax(out_map["logits"][0, -1, :]))
    gen_count = 1
    if next_token != EOS_ID:
        for i in range(NUM_LAYERS):
            past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
            past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
            past_kv[f"past_key_values.{i}.encoder.key"] = out_map[f"present.{i}.encoder.key"]
            past_kv[f"past_key_values.{i}.encoder.value"] = out_map[f"present.{i}.encoder.value"]
        use_cache_true = np.array([True], dtype=np.bool_)
        while gen_count < MAX_NEW_TOKENS:
            outputs = dec_merged.run(
                None,
                {
                    "encoder_attention_mask": attn_mask,
                    "input_ids": np.array([[next_token]], dtype=np.int64),
                    "encoder_hidden_states": enc_out,
                    "use_cache_branch": use_cache_true,
                    **past_kv,
                },
            )
            out_map = dict(zip(out_names, outputs))
            next_token = int(np.argmax(out_map["logits"][0, -1, :]))
            gen_count += 1
            if next_token == EOS_ID:
                break
            for i in range(NUM_LAYERS):
                past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
                past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
    t_end = time.perf_counter()
    return (t_first - t0) * 1000.0, (t_end - t0) * 1000.0, gen_count


def run_one_no_kv(
    enc: ort.InferenceSession,
    dec: ort.InferenceSession,
    input_ids: np.ndarray,
    attn_mask: np.ndarray,
    tgt_lang_id: int,
) -> tuple[float, float, int]:
    t0 = time.perf_counter()
    enc_out = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
    dec_seq = [DECODER_START_ID, tgt_lang_id]
    logits = dec.run(
        ["logits"],
        {
            "encoder_attention_mask": attn_mask,
            "input_ids": np.array([dec_seq], dtype=np.int64),
            "encoder_hidden_states": enc_out,
        },
    )[0]
    t_first = time.perf_counter()
    next_token = int(np.argmax(logits[0, -1, :]))
    gen_count = 1
    while next_token != EOS_ID and gen_count < MAX_NEW_TOKENS:
        dec_seq.append(next_token)
        logits = dec.run(
            ["logits"],
            {
                "encoder_attention_mask": attn_mask,
                "input_ids": np.array([dec_seq], dtype=np.int64),
                "encoder_hidden_states": enc_out,
            },
        )[0]
        next_token = int(np.argmax(logits[0, -1, :]))
        gen_count += 1
    t_end = time.perf_counter()
    return (t_first - t0) * 1000.0, (t_end - t0) * 1000.0, gen_count


def stats(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    p95_idx = min(len(s) - 1, int(0.95 * len(s)))
    return {
        "mean_ms": round(statistics.mean(vals), 1),
        "median_ms": round(statistics.median(vals), 1),
        "p95_ms": round(s[p95_idx], 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["separate", "merged_a", "no_kv_b3"], required=True)
    args = parser.parse_args()

    assert "torch" not in sys.modules, "PyTorch MUST NOT be imported in clean benchmark!"

    tok = Tokenizer.from_file(str(INT8_DIR / "tokenizer.json"))
    test_sentences = load_test_sentences()
    encoded = []
    for item in test_sentences:
        ids, mask = encode_input(tok, item["src"], item["src_lang"])
        encoded.append((item, ids, mask, LANG_IDS[item["tgt_lang"]], int(ids.shape[1])))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = INTRA_THREADS
    opts.inter_op_num_threads = INTER_THREADS

    rss_before_cur, _ = get_rss_mb()

    # Load decoder(s) FIRST to measure decoder-only RSS cleanly
    t_dec0 = time.perf_counter()
    dec = dec_past = dec_merged = None
    dec_out_names: list[str] = []
    past_out_names: list[str] = []
    merged_out_names: list[str] = []

    if args.mode == "separate":
        dec = ort.InferenceSession(str(INT8_DIR / "decoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
        dec_past = ort.InferenceSession(str(INT8_DIR / "decoder_with_past_model.onnx"), opts, providers=["CPUExecutionProvider"])
        dec_out_names = [o.name for o in dec.get_outputs()]
        past_out_names = [o.name for o in dec_past.get_outputs()]
    elif args.mode == "merged_a":
        dec_merged = ort.InferenceSession(str(PHASE_C_DIR / "decoder_model_merged_int8.onnx"), opts, providers=["CPUExecutionProvider"])
        merged_out_names = [o.name for o in dec_merged.get_outputs()]
    else:
        dec = ort.InferenceSession(str(INT8_DIR / "decoder_model.onnx"), opts, providers=["CPUExecutionProvider"])

    dec_load_ms = round((time.perf_counter() - t_dec0) * 1000.0, 1)
    rss_after_dec_cur, rss_after_dec_peak = get_rss_mb()

    # Now load encoder
    t_enc0 = time.perf_counter()
    enc = ort.InferenceSession(str(INT8_DIR / "encoder_model.onnx"), opts, providers=["CPUExecutionProvider"])
    enc_load_ms = round((time.perf_counter() - t_enc0) * 1000.0, 1)
    total_load_ms = round(dec_load_ms + enc_load_ms, 1)
    rss_after_all_cur, rss_after_all_peak = get_rss_mb()

    def run_item(item_tuple):
        _, ids, mask, tgt_id, _ = item_tuple
        if args.mode == "separate":
            return run_one_separate(enc, dec, dec_past, dec_out_names, past_out_names, ids, mask, tgt_id)
        elif args.mode == "merged_a":
            return run_one_merged(enc, dec_merged, merged_out_names, ids, mask, tgt_id)
        else:
            return run_one_no_kv(enc, dec, ids, mask, tgt_id)

    # 2 warmup runs
    for _ in range(2):
        run_item(encoded[0])

    # 3 timed passes over all 50 sentences
    ttfts, totals, ms_per_toks = [], [], []
    short_totals, long_totals = [], []
    for _pass in range(3):
        for et in encoded:
            ttft, total, n_tok = run_item(et)
            ttfts.append(ttft)
            totals.append(total)
            if n_tok > 1:
                ms_per_toks.append((total - ttft) / (n_tok - 1))
            if et[4] < 10:
                short_totals.append(total)
            else:
                long_totals.append(total)

    rss_end_cur, rss_end_peak = get_rss_mb()

    result = {
        "mode": args.mode,
        "torch_imported": "torch" in sys.modules,
        "intra_op_num_threads": INTRA_THREADS,
        "inter_op_num_threads": INTER_THREADS,
        "passes": 3,
        "sentences_per_pass": len(encoded),
        "cold_load_ms": {
            "decoder_ms": dec_load_ms,
            "encoder_ms": enc_load_ms,
            "total_ms": total_load_ms,
        },
        "rss_mb": {
            "baseline_mb": rss_before_cur,
            "after_decoder_cur_mb": rss_after_dec_cur,
            "after_decoder_peak_mb": rss_after_dec_peak,
            "decoder_delta_mb": round(rss_after_dec_cur - rss_before_cur, 1),
            "after_all_cur_mb": rss_after_all_cur,
            "after_all_peak_mb": rss_after_all_peak,
            "end_cur_mb": rss_end_cur,
            "end_peak_mb": rss_end_peak,
        },
        "latency": {
            "ttft": stats(ttfts),
            "total": stats(totals),
            "decode_ms_per_tok_mean": round(statistics.mean(ms_per_toks), 1) if ms_per_toks else 0.0,
            "short_src_lt10": stats(short_totals),
            "long_src_ge10": stats(long_totals),
            "short_count_per_pass": len(short_totals) // 3,
            "long_count_per_pass": len(long_totals) // 3,
        },
    }

    out_path = PHASE_C_DIR / f"bench_{args.mode}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
