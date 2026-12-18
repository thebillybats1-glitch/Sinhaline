#!/usr/bin/env python3
"""Apply dynamic INT8 quantization to exported NLLB-200 ONNX graphs.

Usage:
    python tools/nllb/quantize_int8.py \
        --input-dir tools/nllb/out/fp32 \
        --output-dir tools/nllb/out/int8
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def format_mb(size_bytes: int) -> float:
    return round(size_bytes / (1024 * 1024), 2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dynamic INT8 quantization for exported NLLB-200 ONNX files."
    )
    parser.add_argument(
        "--input-dir",
        default="tools/nllb/out/fp32",
        help="Directory containing FP32 exported ONNX files.",
    )
    parser.add_argument(
        "--output-dir",
        default="tools/nllb/out/int8",
        help="Directory to write dynamic INT8 quantized ONNX files + tokenizer assets.",
    )
    parser.add_argument(
        "--only-merged",
        action="store_true",
        help="If decoder_model_merged.onnx exists, skip separate decoder_model/decoder_with_past_model.",
    )
    args = parser.parse_args()

    in_dir = Path(args.input_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if not in_dir.exists():
        print(f"[quantize_int8] ERROR: Input directory not found: {in_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer, config, and metadata files (everything except .onnx / .onnx_data)
    for item in sorted(in_dir.iterdir()):
        if item.is_file() and ".onnx" not in item.name:
            shutil.copy2(item, out_dir / item.name)

    onnx_candidates = sorted(in_dir.glob("*.onnx"))
    has_merged = (in_dir / "decoder_model_merged.onnx").exists()
    if args.only_merged and has_merged:
        onnx_candidates = [
            f
            for f in onnx_candidates
            if f.name not in ("decoder_model.onnx", "decoder_with_past_model.onnx")
        ]

    if not onnx_candidates:
        print(f"[quantize_int8] ERROR: No .onnx files found in {in_dir}", file=sys.stderr)
        return 1

    results = {}
    t_total = time.perf_counter()

    for src in onnx_candidates:
        dst = out_dir / src.name
        print(f"[quantize_int8] Quantizing {src.name} -> {dst.name} (QUInt8)...")
        t0 = time.perf_counter()
        quantize_dynamic(
            model_input=str(src),
            model_output=str(dst),
            weight_type=QuantType.QUInt8,
        )
        dt = round(time.perf_counter() - t0, 2)

        # Include external data file size if FP32 model used external data
        src_ext = in_dir / f"{src.name}_data"
        src_bytes = src.stat().st_size + (src_ext.stat().st_size if src_ext.exists() else 0)
        dst_ext = out_dir / f"{dst.name}_data"
        dst_bytes = dst.stat().st_size + (dst_ext.stat().st_size if dst_ext.exists() else 0)
        ratio = round(dst_bytes / src_bytes, 3) if src_bytes > 0 else 0.0

        results[src.name] = {
            "fp32_bytes": src_bytes,
            "fp32_mb": format_mb(src_bytes),
            "int8_bytes": dst_bytes,
            "int8_mb": format_mb(dst_bytes),
            "size_ratio": ratio,
            "quantize_seconds": dt,
        }
        print(
            f"  {src.name}: {format_mb(src_bytes)} MB -> {format_mb(dst_bytes)} MB "
            f"({round(ratio * 100, 1)}%, {dt}s)"
        )

    total_fp32 = sum(v["fp32_bytes"] for v in results.values())
    total_int8 = sum(v["int8_bytes"] for v in results.values())

    meta = {
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "weight_type": "QUInt8",
        "only_merged": args.only_merged,
        "total_seconds": round(time.perf_counter() - t_total, 2),
        "total_fp32_mb": format_mb(total_fp32),
        "total_int8_mb": format_mb(total_int8),
        "files": results,
    }
    meta_path = out_dir / "quantize_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[quantize_int8] Done in {meta['total_seconds']}s. "
        f"Total ONNX size: {meta['total_fp32_mb']} MB -> {meta['total_int8_mb']} MB"
    )
    print(f"[quantize_int8] Metadata saved to {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
