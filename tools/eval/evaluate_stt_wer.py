#!/usr/bin/env python3
"""
Phase D: Sinhala STT WER & CER evaluation helper.

Compares one or more STT hypotheses (e.g., SinhaSpeech Whisper vs Google Live
Transcribe baseline) against native Sinhala reference transcripts in a UTF-8 CSV.

Expected CSV columns:
  audio_file,reference,sinhaspeech_hyp,live_transcribe_hyp
  (any extra *_hyp columns are automatically scored too)

Zero external dependencies required (uses exact Levenshtein edit distance).
Unicode NFC normalization is applied so combining-mark variations do not inflate CER/WER.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    # Strip common punctuation while keeping Sinhala vowel signs, virama, and ZWJ
    text = re.sub(r"[.,!?;:\"'()\[\]{}\-—–/\\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def score_column(rows: list[dict[str, str]], col: str) -> dict[str, object]:
    total_word_edits = 0
    total_ref_words = 0
    total_char_edits = 0
    total_ref_chars = 0
    per_row: list[dict[str, object]] = []

    for idx, row in enumerate(rows, start=1):
        ref_norm = normalize_text(row.get("reference", ""))
        hyp_norm = normalize_text(row.get(col, ""))
        ref_words = ref_norm.split() if ref_norm else []
        hyp_words = hyp_norm.split() if hyp_norm else []

        w_edits = edit_distance(ref_words, hyp_words)
        c_edits = edit_distance(list(ref_norm), list(hyp_norm))

        total_word_edits += w_edits
        total_ref_words += len(ref_words)
        total_char_edits += c_edits
        total_ref_chars += len(ref_norm)

        per_row.append({
            "index": idx,
            "audio_file": row.get("audio_file", ""),
            "wer": round(w_edits / len(ref_words), 4) if ref_words else 0.0,
            "cer": round(c_edits / len(ref_norm), 4) if ref_norm else 0.0,
            "reference": row.get("reference", ""),
            "hypothesis": row.get(col, ""),
        })

    wer = total_word_edits / total_ref_words if total_ref_words else 0.0
    cer = total_char_edits / total_ref_chars if total_ref_chars else 0.0
    return {
        "system": col,
        "utterances": len(rows),
        "wer": round(wer, 4),
        "wer_pct": round(wer * 100.0, 2),
        "cer": round(cer, 4),
        "cer_pct": round(cer * 100.0, 2),
        "word_edits": total_word_edits,
        "ref_words": total_ref_words,
        "char_edits": total_char_edits,
        "ref_chars": total_ref_chars,
        "per_utterance": per_row,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Sinhala STT WER/CER from CSV.")
    parser.add_argument("csv_path", type=Path, help="Input UTF-8 CSV with reference and *_hyp columns.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    with args.csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "reference" not in reader.fieldnames:
            raise SystemExit("CSV must contain a 'reference' column.")
        hyp_cols = [c for c in reader.fieldnames if c.endswith("_hyp")]
        if not hyp_cols:
            raise SystemExit("CSV must contain at least one '*_hyp' hypothesis column.")
        rows = [r for r in reader if (r.get("reference") or "").strip()]

    if not rows:
        raise SystemExit("No non-empty reference rows found in CSV.")

    results = [score_column(rows, col) for col in hyp_cols]

    print(f"Evaluated {len(rows)} utterances from {args.csv_path}")
    print(f"{'System':<28} {'WER %':>8} {'CER %':>8} {'W-Edits':>12}")
    print("-" * 60)
    for res in results:
        print(
            f"{res['system']:<28} {res['wer_pct']:>7.2f}% {res['cer_pct']:>7.2f}% "
            f"{res['word_edits']:>5}/{res['ref_words']:<6}"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
