#!/usr/bin/env python3
"""Audit NLLB-200 SentencePiece tokenizer assets, ID remapping, and Sinhala/Singlish edge cases.

Read-only with respect to tools/nllb/out/int8/ and repo root.
Writes structured JSON report to tools/nllb/out/phase_c/tokenizer/audit_tokenizer.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import sentencepiece as spm
import transformers
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
INT8_DIR = ROOT / "tools" / "nllb" / "out" / "int8"
PARITY_JSON = ROOT / "tools" / "nllb" / "out" / "parity_report.json"
OUT_JSON = ROOT / "tools" / "nllb" / "out" / "phase_c" / "tokenizer" / "audit_tokenizer.json"

MODEL_TYPES = {1: "UNIGRAM", 2: "BPE", 3: "WORD", 4: "CHAR"}


def list_tokenizer_assets() -> dict:
    int8_files = {}
    for p in sorted(INT8_DIR.iterdir()):
        if p.is_file() and any(
            k in p.name for k in ("tokenizer", "sentencepiece", "special_tokens", "config")
        ):
            int8_files[p.name] = {
                "bytes": p.stat().st_size,
                "mb": round(p.stat().st_size / (1024 * 1024), 4),
            }
    root_spm = ROOT / "sentencepiece.bpe.model"
    root_files = {}
    if root_spm.exists():
        root_files[root_spm.name] = {
            "bytes": root_spm.stat().st_size,
            "mb": round(root_spm.stat().st_size / (1024 * 1024), 4),
        }
    return {"int8_dir": int8_files, "repo_root": root_files}


def main() -> int:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    spm_path = INT8_DIR / "sentencepiece.bpe.model"

    sp = spm.SentencePieceProcessor()
    sp.Load(str(spm_path))

    # Inspect protobuf metadata directly via serialized_model_proto
    from sentencepiece import sentencepiece_model_pb2

    sp_proto = sentencepiece_model_pb2.ModelProto()
    sp_proto.ParseFromString(sp.serialized_model_proto())
    ts = sp_proto.trainer_spec
    ns = sp_proto.normalizer_spec

    sp_meta = {
        "sentencepiece_version": getattr(spm, "__version__", "unknown"),
        "transformers_version": transformers.__version__,
        "model_type": MODEL_TYPES.get(int(ts.model_type), str(ts.model_type)),
        "vocab_size_proto": int(ts.vocab_size),
        "vocab_size_processor": int(sp.get_piece_size()),
        "bos_id": int(sp.bos_id()),
        "eos_id": int(sp.eos_id()),
        "pad_id": int(sp.pad_id()),
        "unk_id": int(sp.unk_id()),
        "byte_fallback": bool(ts.byte_fallback),
        "normalizer_spec": {
            "name": ns.name,
            "add_dummy_prefix": bool(ns.add_dummy_prefix),
            "remove_extra_whitespaces": bool(ns.remove_extra_whitespaces),
            "escape_whitespaces": bool(ns.escape_whitespaces),
            "has_precompiled_charsmap": len(ns.precompiled_charsmap) > 0,
            "precompiled_charsmap_bytes": len(ns.precompiled_charsmap),
        },
        "first_6_pieces": [
            {"id": i, "piece": sp.id_to_piece(i)} for i in range(6)
        ],
        "last_4_pieces": [
            {"id": i, "piece": sp.id_to_piece(i)}
            for i in range(sp.get_piece_size() - 4, sp.get_piece_size())
        ],
    }

    # Load HF NllbTokenizer
    hf_tok = AutoTokenizer.from_pretrained(str(INT8_DIR))
    legacy_behaviour = getattr(hf_tok, "legacy_behaviour", None)
    fairseq_offset = getattr(hf_tok, "fairseq_offset", 1)

    hf_meta = {
        "class_name": type(hf_tok).__name__,
        "legacy_behaviour": legacy_behaviour,
        "fairseq_offset": fairseq_offset,
        "len_tokenizer": len(hf_tok),
        "special_tokens_ids": {
            "<s>": hf_tok.convert_tokens_to_ids("<s>"),
            "<pad>": hf_tok.convert_tokens_to_ids("<pad>"),
            "</s>": hf_tok.convert_tokens_to_ids("</s>"),
            "<unk>": hf_tok.convert_tokens_to_ids("<unk>"),
            "sin_Sinh": hf_tok.convert_tokens_to_ids("sin_Sinh"),
            "eng_Latn": hf_tok.convert_tokens_to_ids("eng_Latn"),
        },
        "nllb_id_to_sp_check": {
            "raw_3_piece": sp.id_to_piece(3),
            "hf_4_token": hf_tok.convert_ids_to_tokens(4),
            "raw_256000_piece": sp.id_to_piece(256000 - 1) if sp.get_piece_size() >= 256000 else "OOB",
            "hf_256000_token": hf_tok.convert_ids_to_tokens(256000),
            "hf_256001_token": hf_tok.convert_ids_to_tokens(256001),
            "hf_256205_token": hf_tok.convert_ids_to_tokens(256205),
        },
    }

    # Manual remapping function mirroring fairseq / NllbTokenizer contract:
    # - raw sp id 0 (<unk>) -> 3 (<unk>)
    # - raw sp id 1 (<s>)   -> 0 (<s>)
    # - raw sp id 2 (</s>)  -> 2 (</s>)
    # - raw sp id >= 3      -> raw_id + 1 (fairseq_offset = 1)
    # Encoder format (legacy_behaviour=False): [src_lang_id, ...mapped_ids..., 2]
    # Note: raw sp.encode() of "" returns [] -> [src_lang_id, 2]
    def manual_encode(text: str, src_lang: str) -> list[int]:
        raw_ids = sp.encode(text, out_type=int)
        mapped = []
        for r in raw_ids:
            if r == sp.unk_id():  # 0
                mapped.append(3)
            elif r == sp.bos_id():  # 1
                mapped.append(0)
            elif r == sp.eos_id():  # 2
                mapped.append(2)
            else:
                mapped.append(r + fairseq_offset)
        src_lang_id = hf_tok.convert_tokens_to_ids(src_lang)
        return [src_lang_id] + mapped + [2]

    def manual_decode(ids: list[int], strip_special: bool = True) -> str:
        raw_ids = []
        for tid in ids:
            if strip_special and tid in (0, 1, 2) or (strip_special and tid >= 256001):
                continue
            if tid == 3:
                raw_ids.append(sp.unk_id())
            elif tid == 0:
                raw_ids.append(sp.bos_id())
            elif tid == 2:
                raw_ids.append(sp.eos_id())
            elif 4 <= tid <= sp.get_piece_size():
                raw_ids.append(tid - fairseq_offset)
        return sp.decode(raw_ids).strip()

    # Verify on all 50 Phase B parity sentences
    parity_rows = json.loads(PARITY_JSON.read_text(encoding="utf-8"))["rows"]
    matches_50 = 0
    mismatches_50 = []
    for row in parity_rows:
        src_lang = "sin_Sinh" if row["dir"] == "si->en" else "eng_Latn"
        hf_tok.src_lang = src_lang
        hf_ids = hf_tok(row["src"]).input_ids
        man_ids = manual_encode(row["src"], src_lang)
        if hf_ids == man_ids:
            matches_50 += 1
        else:
            mismatches_50.append(
                {"id": row["id"], "src": row["src"], "hf_ids": hf_ids, "manual_ids": man_ids}
            )

    # Edge cases: ZWJ, Singlish code-switching, whitespace, empty, emoji, 512-token truncation
    edge_inputs = [
        ("zwj_sri_lanka", "sin_Sinh", "ශ්‍රී ලංකාව"),
        ("zwj_kramaya", "sin_Sinh", "ක්‍රමය"),
        ("zwj_vidyawa", "sin_Sinh", "විද්‍යාව"),
        ("zwj_rya", "sin_Sinh", "ර්‍ය"),
        ("singlish_mix", "sin_Sinh", "මචං, I'm stuck in Colombo traffic — 45 min later! Rs. 1,500?"),
        ("whitespace_edges", "eng_Latn", "  Hello   world \n\t Sri\u00a0Lanka  "),
        ("empty_string", "eng_Latn", ""),
        ("single_word", "sin_Sinh", "හරි"),
        ("emoji_rare", "eng_Latn", "Tuk-tuk ride 🛺💨 500₹ €10 ™"),
    ]

    edge_results = []
    for name, src_lang, text in edge_inputs:
        hf_tok.src_lang = src_lang
        hf_ids = hf_tok(text).input_ids
        man_ids = manual_encode(text, src_lang)
        hf_dec = hf_tok.decode(hf_ids, skip_special_tokens=True)
        man_dec = manual_decode(man_ids, strip_special=True)
        zwj_in = text.count("\u200d")
        zwj_hf = hf_dec.count("\u200d")
        zwj_man = man_dec.count("\u200d")
        edge_results.append(
            {
                "name": name,
                "src_lang": src_lang,
                "text": text,
                "encode_exact_match": hf_ids == man_ids,
                "hf_ids": hf_ids,
                "manual_ids": man_ids,
                "hf_decode": hf_dec,
                "manual_decode": man_dec,
                "decode_exact_match": hf_dec == man_dec,
                "zwj_counts": {"input": zwj_in, "hf_decode": zwj_hf, "manual_decode": zwj_man},
                "has_unk": 3 in hf_ids,
            }
        )

    # 512-token truncation check
    long_text = " ".join(["Can we go to Colombo Fort by the meter please?"] * 60)
    hf_tok.src_lang = "eng_Latn"
    hf_long = hf_tok(long_text, truncation=True, max_length=512).input_ids
    raw_long = manual_encode(long_text, "eng_Latn")
    # Truncate content tokens keeping [src_lang_id] + content[:510] + [2]
    man_long_trunc = [raw_long[0]] + raw_long[1:-1][:510] + [2]

    trunc_result = {
        "untruncated_len": len(raw_long),
        "hf_truncated_len": len(hf_long),
        "manual_truncated_len": len(man_long_trunc),
        "exact_match": hf_long == man_long_trunc,
        "starts_with_lang": hf_long[0] == 256047,
        "ends_with_eos": hf_long[-1] == 2,
    }

    report = {
        "assets": list_tokenizer_assets(),
        "sentencepiece_meta": sp_meta,
        "hf_tokenizer_meta": hf_meta,
        "parity_50": {
            "exact_matches": matches_50,
            "total": len(parity_rows),
            "mismatches": mismatches_50,
        },
        "edge_cases": edge_results,
        "truncation_512": trunc_result,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== SentencePiece Meta ===")
    print(json.dumps(sp_meta, indent=2, ensure_ascii=False))
    print("\n=== HF Tokenizer Meta ===")
    print(json.dumps(hf_meta, indent=2, ensure_ascii=False))
    print(f"\n=== 50-Sentence Encode Parity: {matches_50}/{len(parity_rows)} ===")
    if mismatches_50:
        for m in mismatches_50[:5]:
            print("  MISMATCH:", m)
    print("\n=== Edge Cases ===")
    for e in edge_results:
        print(
            f"  [{e['name']:18s}] enc_match={e['encode_exact_match']} | "
            f"dec_match={e['decode_exact_match']} | unk={e['has_unk']} | "
            f"zwj(in/hf/man)={e['zwj_counts']['input']}/{e['zwj_counts']['hf_decode']}/{e['zwj_counts']['manual_decode']}"
        )
    print("\n=== 512-Token Truncation ===")
    print(json.dumps(trunc_result, indent=2))
    print(f"\nSaved to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
