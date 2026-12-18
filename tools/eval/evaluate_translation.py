#!/usr/bin/env python3
"""
Phase E: Offline NLLB-200 SI<->EN translation evaluation harness.

Scores a UTF-8 CSV with columns:
  source,reference,direction,register_tag[,hypothesis]

Metrics:
  - chrF++ (primary: sacrebleu CHRF with word_order=2)
  - BLEU   (secondary: sacrebleu BLEU)
  - Splits: overall, si->en, en->si, Colombo slang subset (register_tag in
    {colombo_slang, slang, colloquial, spoken}), plus per-register breakdown
    and per-sentence score table.

Runs live ONNX INT8 inference with ZERO PyTorch import using the exact same
fairseq_offset = 1 SentencePiece contract verified for Android Phase C.

Usage:
  # Score merged INT8 ONNX pack directly:
  python tools/eval/evaluate_translation.py tools/eval/eval_baseline_50.csv \
    --encoder tools/nllb/out/int8/encoder_model.onnx \
    --decoder tools/nllb/out/phase_c/decoder_model_merged_int8.onnx \
    --tokenizer sentencepiece.bpe.model \
    --out-prefix tools/eval/baselines/nllb_600m_int8_merged

  # Or score a CSV that already contains a 'hypothesis' column:
  python tools/eval/evaluate_translation.py predictions.csv --out-prefix tools/eval/baselines/custom
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

# Verified NLLB-200-distilled-600M special token contract (Phase C)
NLLB_BOS_ID = 0
NLLB_PAD_ID = 1
NLLB_EOS_ID = 2
NLLB_UNK_ID = 3
NLLB_FAIRSEQ_OFFSET = 1
NLLB_LANG_IDS = {
    "eng_Latn": 256047,
    "en": 256047,
    "sin_Sinh": 256153,
    "si": 256153,
}
RAW_SP_UNK = 0
RAW_SP_BOS = 1
RAW_SP_EOS = 2
RAW_SP_MAX = 255999
LANG_TOKEN_START = 256001

SLANG_TAGS = {"colombo_slang", "slang", "colloquial", "spoken"}


def parse_direction(direction: str) -> tuple[str, str, int, int]:
    d = (direction or "").strip().lower().replace("→", "->")
    if d in ("si->en", "sin_sinh->eng_latn", "si-en"):
        return "si->en", "sin_Sinh->eng_Latn", NLLB_LANG_IDS["si"], NLLB_LANG_IDS["en"]
    if d in ("en->si", "eng_latn->sin_sinh", "en-si"):
        return "en->si", "eng_Latn->sin_Sinh", NLLB_LANG_IDS["en"], NLLB_LANG_IDS["si"]
    raise ValueError(f"Unsupported direction: {direction!r}")


class NllbOnnxRunner:
    """Pure ONNX Runtime + SentencePiece runner matching Android NllbOnnxTranslateBackend."""

    def __init__(
        self,
        encoder_path: Path,
        decoder_path: Path,
        tokenizer_path: Path,
        threads: int = 4,
        max_new_tokens: int = 128,
        max_input_tokens: int = 512,
    ) -> None:
        import onnxruntime as ort
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor()
        if not self.sp.load(str(tokenizer_path)):
            raise RuntimeError(f"Failed to load SentencePiece model: {tokenizer_path}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.enc_sess = ort.InferenceSession(str(encoder_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.dec_sess = ort.InferenceSession(str(decoder_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.dec_input_names = [i.name for i in self.dec_sess.get_inputs()]
        self.dec_output_names = [o.name for o in self.dec_sess.get_outputs()]
        self.past_input_names = [n for n in self.dec_input_names if n.startswith("past_key_values.")]
        self.num_layers = len(self.past_input_names) // 4
        self.num_heads = 16
        self.head_dim = 64
        self.max_new_tokens = max_new_tokens
        self.max_input_tokens = max_input_tokens

    def encode(self, text: str, src_lang_id: int) -> list[int]:
        raw_ids = self.sp.encode(text.strip(), out_type=int)
        max_content = max(0, self.max_input_tokens - 2)
        out = [src_lang_id]
        for r in raw_ids[:max_content]:
            if r == RAW_SP_UNK:
                out.append(NLLB_UNK_ID)
            elif r == RAW_SP_BOS:
                out.append(NLLB_BOS_ID)
            elif r == RAW_SP_EOS:
                out.append(NLLB_EOS_ID)
            elif 3 <= r <= RAW_SP_MAX:
                out.append(r + NLLB_FAIRSEQ_OFFSET)
            else:
                out.append(NLLB_UNK_ID)
        out.append(NLLB_EOS_ID)
        return out

    def decode(self, ids: list[int]) -> str:
        raw_ids: list[int] = []
        for tid in ids:
            if tid in (NLLB_BOS_ID, NLLB_PAD_ID, NLLB_EOS_ID, NLLB_UNK_ID) or tid >= LANG_TOKEN_START:
                continue
            if 4 <= tid <= RAW_SP_MAX + NLLB_FAIRSEQ_OFFSET:
                raw_ids.append(tid - NLLB_FAIRSEQ_OFFSET)
        return self.sp.decode(raw_ids).strip()

    def translate(self, text: str, src_lang_id: int, tgt_lang_id: int) -> tuple[str, float, int]:
        t0 = time.perf_counter()
        input_ids = np.array([self.encode(text, src_lang_id)], dtype=np.int64)
        src_len = input_ids.shape[1]
        attn_mask = np.ones((1, src_len), dtype=np.int64)

        enc_hidden = self.enc_sess.run(
            None,
            {"input_ids": input_ids, "attention_mask": attn_mask},
        )[0]

        # Step 0: decoder start = [EOS (2), tgt_lang_id], use_cache_branch = False, dummy KV shapes
        empty_dec = np.zeros((1, self.num_heads, 0, self.head_dim), dtype=np.float32)
        empty_enc = np.zeros((1, self.num_heads, src_len, self.head_dim), dtype=np.float32)
        past_kv: dict[str, np.ndarray] = {}
        for i in range(self.num_layers):
            past_kv[f"past_key_values.{i}.decoder.key"] = empty_dec
            past_kv[f"past_key_values.{i}.decoder.value"] = empty_dec
            past_kv[f"past_key_values.{i}.encoder.key"] = empty_enc
            past_kv[f"past_key_values.{i}.encoder.value"] = empty_enc

        outputs = self.dec_sess.run(
            None,
            {
                "input_ids": np.array([[NLLB_EOS_ID, tgt_lang_id]], dtype=np.int64),
                "encoder_attention_mask": attn_mask,
                "encoder_hidden_states": enc_hidden,
                "use_cache_branch": np.array([False], dtype=np.bool_),
                **past_kv,
            },
        )
        out_map = dict(zip(self.dec_output_names, outputs))
        next_tok = int(np.argmax(out_map["logits"][0, -1, :]))
        generated: list[int] = [tgt_lang_id]

        if next_tok != NLLB_EOS_ID:
            generated.append(next_tok)
            for i in range(self.num_layers):
                past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
                past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
                past_kv[f"past_key_values.{i}.encoder.key"] = out_map[f"present.{i}.encoder.key"]
                past_kv[f"past_key_values.{i}.encoder.value"] = out_map[f"present.{i}.encoder.value"]

            use_cache_true = np.array([True], dtype=np.bool_)
            for _ in range(self.max_new_tokens - 2):
                outputs = self.dec_sess.run(
                    None,
                    {
                        "input_ids": np.array([[next_tok]], dtype=np.int64),
                        "encoder_attention_mask": attn_mask,
                        "encoder_hidden_states": enc_hidden,
                        "use_cache_branch": use_cache_true,
                        **past_kv,
                    },
                )
                out_map = dict(zip(self.dec_output_names, outputs))
                next_tok = int(np.argmax(out_map["logits"][0, -1, :]))
                if next_tok == NLLB_EOS_ID:
                    break
                generated.append(next_tok)
                for i in range(self.num_layers):
                    past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
                    past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self.decode(generated), round(elapsed_ms, 2), len(generated)


def compute_metrics(hyps: list[str], refs: list[str]) -> dict[str, float | int]:
    if not hyps:
        return {"count": 0, "chrf_pp": 0.0, "bleu": 0.0}
    chrf = CHRF(word_order=2)
    bleu = BLEU(effective_order=True)
    return {
        "count": len(hyps),
        "chrf_pp": round(chrf.corpus_score(hyps, [refs]).score, 2),
        "bleu": round(bleu.corpus_score(hyps, [refs]).score, 2),
    }


def is_slang_tag(tag: str) -> bool:
    t = (tag or "").strip().lower()
    return any(k in t for k in SLANG_TAGS)


def render_markdown(report: dict[str, object]) -> str:
    lines = [
        f"# Translation Evaluation Baseline — `{report['model_label']}`",
        "",
        f"- **Dataset:** `{report['csv_path']}` ({report['overall']['count']} rows)",
        f"- **Metrics:** chrF++ (primary, `word_order=2`), BLEU (secondary)",
    ]
    if report.get("latency_ms_mean") is not None:
        lines.append(
            f"- **PC CPU Latency:** mean `{report['latency_ms_mean']} ms`, "
            f"median `{report['latency_ms_median']} ms`, p95 `{report['latency_ms_p95']} ms`"
        )
    lines.extend([
        "",
        "## Summary Splits",
        "",
        "| Split | N | chrF++ | BLEU |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Overall** | {report['overall']['count']} | **{report['overall']['chrf_pp']:.2f}** | {report['overall']['bleu']:.2f} |",
        f"| `si->en` | {report['by_direction'].get('si->en', {}).get('count', 0)} | {report['by_direction'].get('si->en', {}).get('chrf_pp', 0.0):.2f} | {report['by_direction'].get('si->en', {}).get('bleu', 0.0):.2f} |",
        f"| `en->si` | {report['by_direction'].get('en->si', {}).get('count', 0)} | {report['by_direction'].get('en->si', {}).get('chrf_pp', 0.0):.2f} | {report['by_direction'].get('en->si', {}).get('bleu', 0.0):.2f} |",
        f"| **Colombo slang subset** | {report['colombo_slang_subset']['count']} | **{report['colombo_slang_subset']['chrf_pp']:.2f}** | {report['colombo_slang_subset']['bleu']:.2f} |",
        "",
        "## By Register Tag",
        "",
        "| Register Tag | N | chrF++ | BLEU |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for tag, m in sorted(report["by_register"].items()):
        lines.append(f"| `{tag}` | {m['count']} | {m['chrf_pp']:.2f} | {m['bleu']:.2f} |")
    lines.extend([
        "",
        "## Per-Sentence Scores",
        "",
        "| # | Dir | Register | chrF++ | ms | Source | Reference | Hypothesis |",
        "| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |",
    ])
    for row in report["rows"]:
        def esc(s: str) -> str:
            return (s or "").replace("|", "\\|").replace("\n", " ")
        ms_str = f"{row['latency_ms']:.1f}" if row.get("latency_ms") is not None else "—"
        lines.append(
            f"| {row['index']} | `{row['direction']}` | `{esc(row['register_tag'])}` | "
            f"{row['chrf_pp']:.2f} | {ms_str} | {esc(row['source'])} | "
            f"{esc(row['reference'])} | {esc(row['hypothesis'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate SI<->EN translation CSV with chrF++ and BLEU.")
    parser.add_argument("csv_path", type=Path, help="Input CSV with source,reference,direction,register_tag[,hypothesis]")
    parser.add_argument("--encoder", type=Path, default=None, help="Path to encoder_model.onnx")
    parser.add_argument("--decoder", type=Path, default=None, help="Path to decoder_model_merged_int8.onnx")
    parser.add_argument("--tokenizer", type=Path, default=Path("sentencepiece.bpe.model"), help="Path to sentencepiece.bpe.model")
    parser.add_argument("--threads", type=int, default=4, help="ORT intra_op_num_threads")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--label", type=str, default="nllb-200-distilled-600m-int8-merged")
    parser.add_argument("--out-prefix", type=Path, required=True, help="Output path prefix (writes .json and .md)")
    args = parser.parse_args()

    with args.csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"source", "reference", "direction"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise SystemExit(f"CSV must contain columns: {sorted(required)}")
        raw_rows = [r for r in reader if (r.get("source") or "").strip() and (r.get("reference") or "").strip()]

    if not raw_rows:
        raise SystemExit("No non-empty evaluation rows found in CSV.")

    use_onnx = args.encoder is not None and args.decoder is not None
    runner: NllbOnnxRunner | None = None
    if use_onnx:
        runner = NllbOnnxRunner(
            encoder_path=args.encoder,
            decoder_path=args.decoder,
            tokenizer_path=args.tokenizer,
            threads=args.threads,
            max_new_tokens=args.max_new_tokens,
        )

    sent_chrf = CHRF(word_order=2)
    scored_rows: list[dict[str, object]] = []
    latencies: list[float] = []
    by_dir_hyps: dict[str, list[str]] = defaultdict(list)
    by_dir_refs: dict[str, list[str]] = defaultdict(list)
    by_reg_hyps: dict[str, list[str]] = defaultdict(list)
    by_reg_refs: dict[str, list[str]] = defaultdict(list)
    slang_hyps: list[str] = []
    slang_refs: list[str] = []

    for idx, r in enumerate(raw_rows, start=1):
        norm_dir, _, src_lang_id, tgt_lang_id = parse_direction(r["direction"])
        source = r["source"].strip()
        reference = r["reference"].strip()
        register_tag = (r.get("register_tag") or "general").strip()

        latency_ms: float | None = None
        gen_tokens: int | None = None
        if runner is not None:
            hypothesis, latency_ms, gen_tokens = runner.translate(source, src_lang_id, tgt_lang_id)
            latencies.append(latency_ms)
        else:
            hypothesis = (r.get("hypothesis") or "").strip()
            if not hypothesis:
                raise SystemExit(f"Row {idx} missing 'hypothesis' and no --encoder/--decoder provided.")

        s_chrf = round(sent_chrf.sentence_score(hypothesis, [reference]).score, 2)
        scored_rows.append({
            "index": idx,
            "direction": norm_dir,
            "register_tag": register_tag,
            "source": source,
            "reference": reference,
            "hypothesis": hypothesis,
            "chrf_pp": s_chrf,
            "latency_ms": latency_ms,
            "gen_tokens": gen_tokens,
        })
        by_dir_hyps[norm_dir].append(hypothesis)
        by_dir_refs[norm_dir].append(reference)
        by_reg_hyps[register_tag].append(hypothesis)
        by_reg_refs[register_tag].append(reference)
        if is_slang_tag(register_tag):
            slang_hyps.append(hypothesis)
            slang_refs.append(reference)

    all_hyps = [r["hypothesis"] for r in scored_rows]
    all_refs = [r["reference"] for r in scored_rows]
    report: dict[str, object] = {
        "model_label": args.label,
        "csv_path": str(args.csv_path),
        "overall": compute_metrics(all_hyps, all_refs),
        "by_direction": {d: compute_metrics(by_dir_hyps[d], by_dir_refs[d]) for d in sorted(by_dir_hyps)},
        "colombo_slang_subset": compute_metrics(slang_hyps, slang_refs),
        "by_register": {t: compute_metrics(by_reg_hyps[t], by_reg_refs[t]) for t in sorted(by_reg_hyps)},
        "latency_ms_mean": round(float(np.mean(latencies)), 2) if latencies else None,
        "latency_ms_median": round(float(np.median(latencies)), 2) if latencies else None,
        "latency_ms_p95": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
        "rows": scored_rows,
    }

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = args.out_prefix.with_suffix(".json")
    md_path = args.out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")

    print(f"=== {args.label} ===")
    print(f"Overall:  chrF++={report['overall']['chrf_pp']:.2f}  BLEU={report['overall']['bleu']:.2f}  (N={report['overall']['count']})")
    for d, m in report["by_direction"].items():
        print(f"{d:<9} chrF++={m['chrf_pp']:.2f}  BLEU={m['bleu']:.2f}  (N={m['count']})")
    sl = report["colombo_slang_subset"]
    print(f"Slang:    chrF++={sl['chrf_pp']:.2f}  BLEU={sl['bleu']:.2f}  (N={sl['count']})")
    if latencies:
        print(f"Latency:  mean={report['latency_ms_mean']} ms  med={report['latency_ms_median']} ms  p95={report['latency_ms_p95']} ms")
    print(f"Saved:    {json_path}")
    print(f"Saved:    {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
