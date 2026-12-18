#!/usr/bin/env python3
"""Approach A: Attempt post-quantization merging of the two INT8 NLLB decoders.

Tries:
  A1: optimum.onnx.graph_transformations.merge_decoders() on copies of the INT8 decoders.
  A2: Exact SHA-256 content-based deduplication check between the two INT8 decoders.

All outputs go to tools/nllb/out/phase_c/. Source files in tools/nllb/out/int8/ are never modified.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import onnx
from onnx import TensorProto, numpy_helper

ROOT = Path(__file__).resolve().parents[3]
INT8_DIR = ROOT / "tools" / "nllb" / "out" / "int8"
OUT_DIR = ROOT / "tools" / "nllb" / "out" / "phase_c"
REPORT_PATH = OUT_DIR / "approach_a_report.json"


def init_bytes_and_sha(init: onnx.TensorProto) -> tuple[int, str]:
    raw = init.raw_data if init.raw_data else numpy_helper.to_array(init).tobytes()
    return len(raw), hashlib.sha256(raw).hexdigest()[:16]


def inspect_content_overlap(dec_path: Path, past_path: Path) -> dict:
    dec = onnx.load(str(dec_path), load_external_data=True)
    past = onnx.load(str(past_path), load_external_data=True)

    dec_by_sha: dict[str, tuple[str, list[int], int, int]] = {}
    for i in dec.graph.initializer:
        b, h = init_bytes_and_sha(i)
        dec_by_sha[h] = (i.name, list(i.dims), i.data_type, b)

    past_by_sha: dict[str, tuple[str, list[int], int, int]] = {}
    for i in past.graph.initializer:
        b, h = init_bytes_and_sha(i)
        past_by_sha[h] = (i.name, list(i.dims), i.data_type, b)

    common_shas = set(dec_by_sha) & set(past_by_sha)
    only_dec_shas = set(dec_by_sha) - set(past_by_sha)
    only_past_shas = set(past_by_sha) - set(dec_by_sha)

    common_bytes = sum(dec_by_sha[h][3] for h in common_shas)
    only_dec_bytes = sum(dec_by_sha[h][3] for h in only_dec_shas)
    only_past_bytes = sum(past_by_sha[h][3] for h in only_past_shas)
    union_bytes = common_bytes + only_dec_bytes + only_past_bytes

    return {
        "common_unique_tensors": len(common_shas),
        "common_mb": round(common_bytes / (1024 * 1024), 2),
        "only_decoder_unique_tensors": len(only_dec_shas),
        "only_decoder_mb": round(only_dec_bytes / (1024 * 1024), 2),
        "only_past_unique_tensors": len(only_past_shas),
        "only_past_mb": round(only_past_bytes / (1024 * 1024), 2),
        "theoretical_dedup_mb": round(union_bytes / (1024 * 1024), 2),
    }


def inspect_merged_initializers(path: Path) -> dict:
    model = onnx.load(str(path), load_external_data=False)
    data_path = path.with_name(f"{path.name}_data")
    # Check both main graph and If-branch subgraphs
    def summarize_graph(g: onnx.GraphProto) -> tuple[int, list[dict]]:
        inits = []
        for init in g.initializer:
            if init.data_location == TensorProto.EXTERNAL:
                length = 0
                for kv in init.external_data:
                    if kv.key == "length":
                        length = int(kv.value)
                b = length
                loc = "EXTERNAL"
            elif init.raw_data:
                b = len(init.raw_data)
                loc = "INLINE"
            else:
                b = int(numpy_helper.to_array(init).nbytes)
                loc = "INLINE"
            inits.append(
                {
                    "name": init.name,
                    "shape": list(init.dims),
                    "dtype": int(init.data_type),
                    "bytes": b,
                    "mb": round(b / (1024 * 1024), 2),
                    "loc": loc,
                }
            )
        inits.sort(key=lambda x: x["bytes"], reverse=True)
        return len(inits), inits[:10]

    main_count, main_top10 = summarize_graph(model.graph)
    subgraphs = []
    for n in model.graph.node:
        if n.op_type == "If":
            for attr in n.attribute:
                if attr.name in ("then_branch", "else_branch") and attr.HasField("g"):
                    sc, stop = summarize_graph(attr.g)
                    subgraphs.append({"branch": attr.name, "init_count": sc, "top_5": stop[:5]})

    onnx_bytes = path.stat().st_size
    data_bytes = data_path.stat().st_size if data_path.exists() else 0
    return {
        "onnx_mb": round(onnx_bytes / (1024 * 1024), 2),
        "external_data_exists": data_path.exists(),
        "external_data_mb": round(data_bytes / (1024 * 1024), 2),
        "total_mb": round((onnx_bytes + data_bytes) / (1024 * 1024), 2),
        "main_init_count": main_count,
        "main_top_10": main_top10,
        "if_subgraphs": subgraphs,
        "op_types": sorted({n.op_type for n in model.graph.node}),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work_dir = OUT_DIR / "approach_a_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    dec_copy = work_dir / "decoder_model.onnx"
    past_copy = work_dir / "decoder_with_past_model.onnx"
    merged_out = OUT_DIR / "decoder_model_merged_int8.onnx"

    print("[Approach A] Copying INT8 decoders to work dir...")
    shutil.copy2(INT8_DIR / "decoder_model.onnx", dec_copy)
    shutil.copy2(INT8_DIR / "decoder_with_past_model.onnx", past_copy)

    print("[Approach A] Computing content-based SHA-256 overlap...")
    content_overlap = inspect_content_overlap(dec_copy, past_copy)
    print(json.dumps(content_overlap, indent=2))

    report: dict = {
        "content_overlap_ignoring_names": content_overlap,
        "optimum_merge_decoders": {},
    }

    print("\n[Approach A] Attempting optimum.onnx.graph_transformations.merge_decoders()...")
    t0 = time.perf_counter()
    try:
        from optimum.onnx.graph_transformations import merge_decoders

        if merged_out.exists():
            merged_out.unlink()
        merged_data = merged_out.with_name(f"{merged_out.name}_data")
        if merged_data.exists():
            merged_data.unlink()

        merge_decoders(
            decoder=str(dec_copy),
            decoder_with_past=str(past_copy),
            save_path=str(merged_out),
            strict=False,
        )
        dt = round(time.perf_counter() - t0, 2)
        print(f"[Approach A] merge_decoders succeeded in {dt}s!")
        info = inspect_merged_initializers(merged_out)
        print(json.dumps(info, indent=2))
        report["optimum_merge_decoders"] = {
            "success": True,
            "seconds": dt,
            "output_info": info,
        }
    except Exception as exc:
        dt = round(time.perf_counter() - t0, 2)
        tb = traceback.format_exc()
        print(f"[Approach A] merge_decoders FAILED after {dt}s: {exc}")
        print(tb)
        report["optimum_merge_decoders"] = {
            "success": False,
            "seconds": dt,
            "error": str(exc),
            "traceback": tb,
        }

    # Cleanup temp copies to save disk space
    shutil.rmtree(work_dir, ignore_errors=True)

    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Approach A report to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
