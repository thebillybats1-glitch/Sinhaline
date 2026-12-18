#!/usr/bin/env python3
"""Export an NLLB-200 PyTorch checkpoint (pretrained or fine-tuned) to ONNX.

Produces encoder, decoder, decoder-with-past, and merged KV-cache decoder
(when supported by Optimum), along with tokenizer and special-token metadata.

Usage:
    python tools/nllb/export_onnx.py \
        --model-path facebook/nllb-200-distilled-600M \
        --output-dir tools/nllb/out/fp32
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

from optimum.exporters.onnx import main_export
from optimum.exporters.onnx.model_configs import M2M100OnnxConfig
from optimum.utils.normalized_config import NormalizedSeq2SeqConfig
from transformers import AutoConfig, AutoTokenizer


def _patch_optimum_m2m100_normalized_config() -> None:
    """Work around optimum 2.1.0 + optimum-onnx 0.1.0 M2M100 normalized config bug."""
    cls = M2M100OnnxConfig.NORMALIZED_CONFIG_CLASS
    if isinstance(cls, functools.partial):
        fixed_kw = {k: v for k, v in (cls.keywords or {}).items() if k != "allow_new"}
        fixed_kw.setdefault("vocab_size", "vocab_size")
        fixed_kw.setdefault("hidden_size", "d_model")
        M2M100OnnxConfig.NORMALIZED_CONFIG_CLASS = staticmethod(
            lambda config, _kw=fixed_kw: NormalizedSeq2SeqConfig(
                config, allow_new=True, **_kw
            )
        )


def format_mb(size_bytes: int) -> float:
    return round(size_bytes / (1024 * 1024), 2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export an NLLB-200 checkpoint to ONNX via Hugging Face Optimum."
    )
    parser.add_argument(
        "--model-path",
        default="facebook/nllb-200-distilled-600M",
        help="Hugging Face model ID or local path to a pretrained/fine-tuned NLLB checkpoint.",
    )
    parser.add_argument(
        "--output-dir",
        default="tools/nllb/out/fp32",
        help="Directory to write exported FP32 ONNX files and tokenizer assets.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=18,
        help="ONNX opset version (default: 18, recommended for m2m_100 and supported by onnxruntime-android 1.20.0).",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Disable merging decoder_model.onnx and decoder_with_past_model.onnx.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export_onnx] Source checkpoint: {args.model_path}")
    print(f"[export_onnx] Output directory : {out_dir}")
    print(f"[export_onnx] ONNX opset       : {args.opset}")

    _patch_optimum_m2m100_normalized_config()

    t0 = time.perf_counter()
    merged_decoder = not args.no_merge
    try:
        main_export(
            model_name_or_path=args.model_path,
            output=out_dir,
            task="text2text-generation-with-past",
            opset=args.opset,
            no_post_process=args.no_merge,
        )
    except RuntimeError as exc:
        if not args.no_merge and "post-processing" in str(exc).lower():
            print(
                "[export_onnx] Note: FP32 decoder merge exceeded 2 GiB protobuf limit; "
                "keeping separate encoder_model.onnx, decoder_model.onnx, and decoder_with_past_model.onnx."
            )
            merged_decoder = False
        else:
            raise
    elapsed_s = round(time.perf_counter() - t0, 2)

    config = AutoConfig.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    onnx_files = {}
    for f in sorted(out_dir.glob("*.onnx*")):
        if f.is_file():
            onnx_files[f.name] = {
                "size_bytes": f.stat().st_size,
                "size_mb": format_mb(f.stat().st_size),
            }

    special_tokens = {
        "sin_Sinh_id": tokenizer.convert_tokens_to_ids("sin_Sinh"),
        "eng_Latn_id": tokenizer.convert_tokens_to_ids("eng_Latn"),
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token": tokenizer.unk_token,
        "unk_token_id": tokenizer.unk_token_id,
        "decoder_start_token_id": getattr(config, "decoder_start_token_id", None),
        "vocab_size": getattr(config, "vocab_size", len(tokenizer)),
    }

    meta = {
        "model_path": str(args.model_path),
        "opset": args.opset,
        "merged_decoder": merged_decoder,
        "export_seconds": elapsed_s,
        "onnx_files": onnx_files,
        "special_tokens": special_tokens,
    }

    meta_path = out_dir / "export_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"\n[export_onnx] Completed in {elapsed_s}s. Exported ONNX files:")
    for name, info in onnx_files.items():
        print(f"  - {name}: {info['size_mb']} MB")
    print(f"[export_onnx] Special tokens: {json.dumps(special_tokens)}")
    print(f"[export_onnx] Metadata saved to {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
