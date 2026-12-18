#!/usr/bin/env python3
"""Parity benchmark: PyTorch NLLB-200 vs dynamic-INT8 ONNX on 50 fixed sentences.

Compares 25 SI->EN and 25 EN->SI sentences using greedy decoding (matching Android
Phase C target), reporting exact-match rate, chrF++ similarity & delta vs reference,
file sizes, and per-sentence PC CPU latency.

Usage:
    python tools/nllb/parity_test.py \
        --pytorch-model facebook/nllb-200-distilled-600M \
        --onnx-dir tools/nllb/out/int8 \
        --output-json tools/nllb/out/parity_report.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import sacrebleu
import torch
from optimum.onnxruntime import ORTModelForSeq2SeqLM
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# 50 fixed sentences: 25 Sinhala -> English, 25 English -> Sinhala
# Covers tuk-tuk, cafe, directions, market, prices, greetings, and everyday speech.
TEST_SENTENCES: list[dict[str, str]] = [
    # --- 25 SI -> EN ---
    {"id": "si2en_01", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මීටරේට යන්න පුළුවන්ද?", "ref": "Can we go by the meter?"},
    {"id": "si2en_02", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "කොළඹ කොටුවට රුපියල් පන්සීයයි.", "ref": "It is five hundred rupees to Colombo Fort."},
    {"id": "si2en_03", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "කරුණාකරලා මෙතනින් නවත්තන්න.", "ref": "Please stop here."},
    {"id": "si2en_04", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මේක කීයද?", "ref": "How much is this?"},
    {"id": "si2en_05", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මිරිස් අඩුවෙන් දාන්න.", "ref": "Put less chili."},
    {"id": "si2en_06", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "බිල ගේන්න පුළුවන්ද?", "ref": "Could you bring the bill?"},
    {"id": "si2en_07", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "වතුර බෝතලයක් දෙන්න.", "ref": "Give me a bottle of water."},
    {"id": "si2en_08", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "බොහොම ස්තූතියි.", "ref": "Thank you very much."},
    {"id": "si2en_09", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "කොහෙද යන්නේ?", "ref": "Where are you going?"},
    {"id": "si2en_10", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "දකුණට හැරෙන්න.", "ref": "Turn right."},
    {"id": "si2en_11", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "වමට හැරෙන්න.", "ref": "Turn left."},
    {"id": "si2en_12", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "කෙලින්ම යන්න.", "ref": "Go straight."},
    {"id": "si2en_13", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මේක ටිකක් අඩු කරන්න පුළුවන්ද?", "ref": "Can you reduce the price of this a little?"},
    {"id": "si2en_14", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "දුම්රිය ස්ථානය කොහෙද?", "ref": "Where is the railway station?"},
    {"id": "si2en_15", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "අද කාලගුණය හරිම රස්නෙයි.", "ref": "The weather is very hot today."},
    {"id": "si2en_16", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මට කෝපි එකක් ඕනේ.", "ref": "I want a coffee."},
    {"id": "si2en_17", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "සීනි නැතුව තේ එකක් දෙන්න.", "ref": "Give me a tea without sugar."},
    {"id": "si2en_18", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "ගාල්ලට යන්න කොච්චර වෙලා යනවද?", "ref": "How long does it take to go to Galle?"},
    {"id": "si2en_19", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මට සිංහල ටිකක් විතරයි තේරෙන්නේ.", "ref": "I only understand a little Sinhala."},
    {"id": "si2en_20", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "කරුණාකරලා ටිකක් හිමින් කියන්න.", "ref": "Please speak a little slowly."},
    {"id": "si2en_21", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "ළඟම ඖෂධහල කොහෙද?", "ref": "Where is the nearest pharmacy?"},
    {"id": "si2en_22", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මට කාඩ් එකෙන් ගෙවන්න පුළුවන්ද?", "ref": "Can I pay by card?"},
    {"id": "si2en_23", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "විනාඩි පහක් ඉන්න පුළුවන්ද?", "ref": "Can you wait five minutes?"},
    {"id": "si2en_24", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "මේ බස් එක මහනුවරට යනවද?", "ref": "Does this bus go to Kandy?"},
    {"id": "si2en_25", "dir": "si->en", "src_lang": "sin_Sinh", "tgt_lang": "eng_Latn", "src": "ඔබට කොහොමද?", "ref": "How are you?"},
    # --- 25 EN -> SI ---
    {"id": "en2si_01", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Can we go by the meter?", "ref": "මීටරේට යන්න පුළුවන්ද?"},
    {"id": "en2si_02", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Please stop right here.", "ref": "කරුණාකරලා මෙතනින් නවත්තන්න."},
    {"id": "en2si_03", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "How much is this?", "ref": "මේක කීයද?"},
    {"id": "en2si_04", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Could I get the bill, please?", "ref": "බිල ගේන්න පුළුවන්ද?"},
    {"id": "en2si_05", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "One bottle of cold water, please.", "ref": "සීතල වතුර බෝතලයක් දෙන්න."},
    {"id": "en2si_06", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Not too spicy, please.", "ref": "මිරිස් අඩුවෙන් දාන්න."},
    {"id": "en2si_07", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Thank you very much.", "ref": "බොහොම ස්තූතියි."},
    {"id": "en2si_08", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Where is the train station?", "ref": "දුම්රිය ස්ථානය කොහෙද?"},
    {"id": "en2si_09", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Turn left at the next junction.", "ref": "ඊළඟ හන්දියෙන් වමට හැරෙන්න."},
    {"id": "en2si_10", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Go straight ahead.", "ref": "කෙලින්ම ඉදිරියට යන්න."},
    {"id": "en2si_11", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "How far is Colombo Fort from here?", "ref": "මෙතන ඉඳන් කොළඹ කොටුවට කොච්චර දුරද?"},
    {"id": "en2si_12", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Can I pay by credit card?", "ref": "මට ක්‍රෙඩිට් කාඩ් එකෙන් ගෙවන්න පුළුවන්ද?"},
    {"id": "en2si_13", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Please wait five minutes.", "ref": "කරුණාකරලා විනාඩි පහක් ඉන්න."},
    {"id": "en2si_14", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "I am looking for a good hotel.", "ref": "මම හොඳ හෝටලයක් හොයනවා."},
    {"id": "en2si_15", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "What time does the bus leave?", "ref": "බස් එක කීයටද පිටත් වෙන්නේ?"},
    {"id": "en2si_16", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "I only speak a little Sinhala.", "ref": "මට සිංහල ටිකක් විතරයි කතා කරන්න පුළුවන්."},
    {"id": "en2si_17", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Please speak slowly.", "ref": "කරුණාකරලා හිමින් කතා කරන්න."},
    {"id": "en2si_18", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Where can I buy a SIM card?", "ref": "මට සිම් කාඩ් එකක් ගන්න පුළුවන් කොහෙන්ද?"},
    {"id": "en2si_19", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Two cups of tea with milk, please.", "ref": "කිරි තේ කෝප්ප දෙකක් දෙන්න."},
    {"id": "en2si_20", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Is the Wi-Fi working here?", "ref": "මෙතන වයිෆයි වැඩ කරනවද?"},
    {"id": "en2si_21", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "How much for one kilogram of mangoes?", "ref": "අඹ කිලෝ එකක් කීයද?"},
    {"id": "en2si_22", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "I need to go to the airport.", "ref": "මට ගුවන්තොටුපළට යන්න ඕනේ."},
    {"id": "en2si_23", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Good morning, how are you?", "ref": "සුබ උදෑසනක්, ඔබට කොහොමද?"},
    {"id": "en2si_24", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "Excuse me, where is the restroom?", "ref": "සමාවෙන්න, වැසිකිළිය කොහෙද?"},
    {"id": "en2si_25", "dir": "en->si", "src_lang": "eng_Latn", "tgt_lang": "sin_Sinh", "src": "That is too expensive.", "ref": "ඒක ගොඩක් ගණන් වැඩියි."},
]


def translate_batch(
    model: Any,
    tokenizer: Any,
    sentences: list[dict[str, str]],
    max_new_tokens: int,
    num_beams: int,
) -> tuple[list[str], list[float]]:
    outputs: list[str] = []
    latencies_ms: list[float] = []

    for item in sentences:
        tokenizer.src_lang = item["src_lang"]
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(item["tgt_lang"])
        inputs = tokenizer(item["src"], return_tensors="pt")

        t0 = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos_token_id,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
        outputs.append(decoded)
        latencies_ms.append(round(dt_ms, 2))

    return outputs, latencies_ms


def summarize_metrics(
    sentences: list[dict[str, str]],
    pt_outputs: list[str],
    onnx_outputs: list[str],
    pt_latencies: list[float],
    onnx_latencies: list[float],
) -> dict[str, Any]:
    refs = [s["ref"] for s in sentences]
    exact_matches = sum(1 for a, b in zip(pt_outputs, onnx_outputs) if a == b)
    exact_rate = round(100.0 * exact_matches / len(sentences), 2)

    chrf_metric = sacrebleu.metrics.CHRF(word_order=2)  # chrF++
    onnx_vs_pt_chrf = round(chrf_metric.corpus_score(onnx_outputs, [pt_outputs]).score, 2)
    pt_vs_ref_chrf = round(chrf_metric.corpus_score(pt_outputs, [refs]).score, 2)
    onnx_vs_ref_chrf = round(chrf_metric.corpus_score(onnx_outputs, [refs]).score, 2)

    def lat_stats(vals: list[float]) -> dict[str, float]:
        sorted_vals = sorted(vals)
        p95_idx = min(len(sorted_vals) - 1, int(0.95 * len(sorted_vals)))
        return {
            "mean_ms": round(statistics.mean(vals), 1),
            "median_ms": round(statistics.median(vals), 1),
            "p95_ms": round(sorted_vals[p95_idx], 1),
        }

    return {
        "count": len(sentences),
        "exact_matches": exact_matches,
        "exact_match_pct": exact_rate,
        "chrfpp_onnx_vs_pytorch": onnx_vs_pt_chrf,
        "chrfpp_pytorch_vs_ref": pt_vs_ref_chrf,
        "chrfpp_onnx_vs_ref": onnx_vs_ref_chrf,
        "chrfpp_delta_vs_ref": round(onnx_vs_ref_chrf - pt_vs_ref_chrf, 2),
        "pytorch_latency": lat_stats(pt_latencies),
        "onnx_int8_latency": lat_stats(onnx_latencies),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run 50-sentence PyTorch vs ONNX INT8 parity test for NLLB-200."
    )
    parser.add_argument(
        "--pytorch-model",
        default="facebook/nllb-200-distilled-600M",
        help="HF model ID or local path to the PyTorch NLLB checkpoint.",
    )
    parser.add_argument(
        "--onnx-dir",
        default="tools/nllb/out/int8",
        help="Directory containing quantized INT8 ONNX model and tokenizer.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum generated tokens per sentence (default: 128).",
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=1,
        help="Beam width (default: 1 for greedy decoding, matching Android Phase C).",
    )
    parser.add_argument(
        "--output-json",
        default="tools/nllb/out/parity_report.json",
        help="Path to write full JSON parity report.",
    )
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir).resolve()
    if not onnx_dir.exists():
        print(f"[parity_test] ERROR: ONNX dir not found: {onnx_dir}", file=sys.stderr)
        return 1

    print(f"[parity_test] Loading tokenizer & PyTorch model from: {args.pytorch_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.pytorch_model)
    pt_model = AutoModelForSeq2SeqLM.from_pretrained(args.pytorch_model)
    pt_model.eval()

    print(f"[parity_test] Running {len(TEST_SENTENCES)} sentences on PyTorch CPU...")
    pt_outputs, pt_latencies = translate_batch(
        pt_model, tokenizer, TEST_SENTENCES, args.max_new_tokens, args.num_beams
    )
    # Free PyTorch model RAM before loading ONNX
    del pt_model

    print(f"[parity_test] Loading INT8 ONNX model from: {onnx_dir}")
    onnx_tokenizer = AutoTokenizer.from_pretrained(onnx_dir)
    onnx_model = ORTModelForSeq2SeqLM.from_pretrained(
        onnx_dir,
        provider="CPUExecutionProvider",
    )

    print(f"[parity_test] Running {len(TEST_SENTENCES)} sentences on ONNX Runtime INT8 CPU...")
    onnx_outputs, onnx_latencies = translate_batch(
        onnx_model, onnx_tokenizer, TEST_SENTENCES, args.max_new_tokens, args.num_beams
    )

    overall = summarize_metrics(
        TEST_SENTENCES, pt_outputs, onnx_outputs, pt_latencies, onnx_latencies
    )
    si_idx = [i for i, s in enumerate(TEST_SENTENCES) if s["dir"] == "si->en"]
    en_idx = [i for i, s in enumerate(TEST_SENTENCES) if s["dir"] == "en->si"]

    si_summary = summarize_metrics(
        [TEST_SENTENCES[i] for i in si_idx],
        [pt_outputs[i] for i in si_idx],
        [onnx_outputs[i] for i in si_idx],
        [pt_latencies[i] for i in si_idx],
        [onnx_latencies[i] for i in si_idx],
    )
    en_summary = summarize_metrics(
        [TEST_SENTENCES[i] for i in en_idx],
        [pt_outputs[i] for i in en_idx],
        [onnx_outputs[i] for i in en_idx],
        [pt_latencies[i] for i in en_idx],
        [onnx_latencies[i] for i in en_idx],
    )

    onnx_files = {
        f.name: round(f.stat().st_size / (1024 * 1024), 2)
        for f in sorted(onnx_dir.glob("*.onnx*"))
        if f.is_file()
    }

    rows = []
    for i, item in enumerate(TEST_SENTENCES):
        rows.append(
            {
                "id": item["id"],
                "dir": item["dir"],
                "src": item["src"],
                "ref": item["ref"],
                "pytorch": pt_outputs[i],
                "onnx_int8": onnx_outputs[i],
                "exact_match": pt_outputs[i] == onnx_outputs[i],
                "pytorch_ms": pt_latencies[i],
                "onnx_int8_ms": onnx_latencies[i],
            }
        )

    report = {
        "pytorch_model": str(args.pytorch_model),
        "onnx_dir": str(onnx_dir),
        "max_new_tokens": args.max_new_tokens,
        "num_beams": args.num_beams,
        "onnx_files_mb": onnx_files,
        "overall": overall,
        "si_to_en": si_summary,
        "en_to_si": en_summary,
        "rows": rows,
    }

    out_json = Path(args.output_json).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== NLLB-200 PyTorch FP32 vs ONNX INT8 Parity Summary ===")
    print(f"Sentences      : {overall['count']} (25 SI->EN, 25 EN->SI), num_beams={args.num_beams}")
    print(f"Exact Match    : {overall['exact_matches']}/{overall['count']} ({overall['exact_match_pct']}%)")
    print(f"  SI->EN Exact : {si_summary['exact_matches']}/{si_summary['count']} ({si_summary['exact_match_pct']}%)")
    print(f"  EN->SI Exact : {en_summary['exact_matches']}/{en_summary['count']} ({en_summary['exact_match_pct']}%)")
    print(f"chrF++ (ONNX vs PyTorch): {overall['chrfpp_onnx_vs_pytorch']} (SI->EN {si_summary['chrfpp_onnx_vs_pytorch']}, EN->SI {en_summary['chrfpp_onnx_vs_pytorch']})")
    print(f"chrF++ vs Ref  : PyTorch={overall['chrfpp_pytorch_vs_ref']} | ONNX INT8={overall['chrfpp_onnx_vs_ref']} (delta {overall['chrfpp_delta_vs_ref']:+.2f})")
    print(f"Latency PyTorch: mean={overall['pytorch_latency']['mean_ms']}ms, median={overall['pytorch_latency']['median_ms']}ms, p95={overall['pytorch_latency']['p95_ms']}ms")
    print(f"Latency ONNX-I8: mean={overall['onnx_int8_latency']['mean_ms']}ms, median={overall['onnx_int8_latency']['median_ms']}ms, p95={overall['onnx_int8_latency']['p95_ms']}ms")
    print(f"ONNX INT8 files: {onnx_files}")
    print(f"Full report    : {out_json}")

    diffs = [r for r in rows if not r["exact_match"]]
    if diffs:
        print(f"\nSample differences ({min(5, len(diffs))} of {len(diffs)}):")
        for d in diffs[:5]:
            print(f"  [{d['id']}] PT: {d['pytorch']}  ||  ONNX: {d['onnx_int8']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
