#!/usr/bin/env python3
"""Audit ONNX graphs in tools/nllb/out/int8/ and tools/nllb/out/fp32/.

Reports file sizes, opset versions, op type counts, top 10 largest initializers,
and exact weight overlap between decoder_model.onnx and decoder_with_past_model.onnx.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto, numpy_helper

ROOT = Path(__file__).resolve().parents[3]
FP32_DIR = ROOT / "tools" / "nllb" / "out" / "fp32"
INT8_DIR = ROOT / "tools" / "nllb" / "out" / "int8"
OUT_JSON = ROOT / "tools" / "nllb" / "out" / "phase_c" / "audit_report.json"

DTYPE_NAMES = {
    TensorProto.FLOAT: "FLOAT32",
    TensorProto.FLOAT16: "FLOAT16",
    TensorProto.INT8: "INT8",
    TensorProto.UINT8: "UINT8",
    TensorProto.INT32: "INT32",
    TensorProto.INT64: "INT64",
    TensorProto.BOOL: "BOOL",
}


def init_byte_size(init: onnx.TensorProto) -> int:
    if init.data_location == TensorProto.EXTERNAL:
        for kv in init.external_data:
            if kv.key == "length":
                return int(kv.value)
        return 0
    if init.raw_data:
        return len(init.raw_data)
    arr = numpy_helper.to_array(init)
    return int(arr.nbytes)


def init_sha16(init: onnx.TensorProto) -> str:
    if init.data_location == TensorProto.EXTERNAL:
        return "external"
    if init.raw_data:
        return hashlib.sha256(init.raw_data).hexdigest()[:16]
    arr = numpy_helper.to_array(init)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def inspect_graph(path: Path, load_external: bool = False) -> dict:
    model = onnx.load(str(path), load_external_data=load_external)
    opsets = {op.domain or "ai.onnx": op.version for op in model.opset_import}
    op_counts = Counter(n.op_type for n in model.graph.node)

    inits = []
    for init in model.graph.initializer:
        b = init_byte_size(init)
        inits.append(
            {
                "name": init.name,
                "shape": list(init.dims),
                "dtype": DTYPE_NAMES.get(init.data_type, str(init.data_type)),
                "bytes": b,
                "mb": round(b / (1024 * 1024), 2),
                "data_location": "EXTERNAL" if init.data_location == TensorProto.EXTERNAL else "INLINE",
                "sha16": init_sha16(init),
            }
        )
    inits_sorted = sorted(inits, key=lambda x: x["bytes"], reverse=True)
    total_init_bytes = sum(x["bytes"] for x in inits)

    return {
        "file": path.name,
        "file_bytes": path.stat().st_size,
        "file_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "ir_version": model.ir_version,
        "opsets": opsets,
        "num_nodes": len(model.graph.node),
        "num_initializers": len(inits),
        "total_init_bytes": total_init_bytes,
        "total_init_mb": round(total_init_bytes / (1024 * 1024), 2),
        "top_10_initializers": inits_sorted[:10],
        "key_ops": {
            k: op_counts.get(k, 0)
            for k in [
                "If",
                "DynamicQuantizeLinear",
                "MatMulInteger",
                "ConvInteger",
                "QuantizeLinear",
                "DequantizeLinear",
                "Gather",
                "MatMul",
            ]
            if op_counts.get(k, 0) > 0
        },
        "inputs": [i.name for i in model.graph.input],
        "outputs": [o.name for o in model.graph.output],
        "_all_inits": {x["name"]: x for x in inits},
    }


def main() -> int:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"fp32_external_check": {}, "int8": {}, "decoder_overlap": {}}

    print("=== FP32 External Data Check ===")
    for name in ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]:
        p = FP32_DIR / name
        data_p = FP32_DIR / f"{name}_data"
        info = inspect_graph(p, load_external=False)
        info_stripped = {k: v for k, v in info.items() if k != "_all_inits"}
        info_stripped["companion_data_exists"] = data_p.exists()
        info_stripped["companion_data_bytes"] = data_p.stat().st_size if data_p.exists() else 0
        info_stripped["companion_data_mb"] = (
            round(data_p.stat().st_size / (1024 * 1024), 2) if data_p.exists() else 0.0
        )
        report["fp32_external_check"][name] = info_stripped
        print(
            f"  {name}: onnx={info_stripped['file_mb']} MB, "
            f"companion={info_stripped['companion_data_mb']} MB, "
            f"opsets={info_stripped['opsets']}, "
            f"inits={info_stripped['num_initializers']}"
        )

    print("\n=== INT8 Graphs ===")
    int8_infos = {}
    for name in ["encoder_model.onnx", "decoder_model.onnx", "decoder_with_past_model.onnx"]:
        p = INT8_DIR / name
        info = inspect_graph(p, load_external=True)
        int8_infos[name] = info
        report["int8"][name] = {k: v for k, v in info.items() if k != "_all_inits"}
        print(
            f"\n{name}: {info['file_mb']} MB ({info['file_bytes']} bytes), "
            f"opsets={info['opsets']}, nodes={info['num_nodes']}, inits={info['num_initializers']}, "
            f"total_init={info['total_init_mb']} MB"
        )
        print(f"  key_ops: {info['key_ops']}")
        print(f"  Top 10 initializers:")
        for idx, it in enumerate(info["top_10_initializers"], 1):
            print(
                f"    {idx:2d}. {it['name']} | shape={it['shape']} | {it['dtype']} | "
                f"{it['mb']} MB | sha={it['sha16']}"
            )

    # Compare decoder_model.onnx vs decoder_with_past_model.onnx
    dec_map = int8_infos["decoder_model.onnx"]["_all_inits"]
    past_map = int8_infos["decoder_with_past_model.onnx"]["_all_inits"]
    dec_names = set(dec_map.keys())
    past_names = set(past_map.keys())
    shared_names = dec_names & past_names
    only_dec = dec_names - past_names
    only_past = past_names - dec_names

    exact_match_bytes = 0
    exact_match_count = 0
    diverged = []
    for n in sorted(shared_names):
        a, b = dec_map[n], past_map[n]
        if a["sha16"] == b["sha16"] and a["bytes"] == b["bytes"] and a["shape"] == b["shape"]:
            exact_match_count += 1
            exact_match_bytes += a["bytes"]
        else:
            diverged.append({"name": n, "dec": a, "past": b})

    # Also check by sha16 regardless of name
    dec_by_sha = {}
    for x in dec_map.values():
        if x["bytes"] > 0:
            dec_by_sha.setdefault(x["sha16"], []).append(x)

    # Check embed_tokens vs lm_head within decoder_model
    embed_inits = [x for x in dec_map.values() if "embed" in x["name"].lower() or "lm_head" in x["name"].lower() or 256206 in x["shape"]]
    overlap = {
        "decoder_init_count": len(dec_names),
        "past_init_count": len(past_names),
        "shared_name_count": len(shared_names),
        "exact_match_by_name_and_sha_count": exact_match_count,
        "exact_match_by_name_and_sha_mb": round(exact_match_bytes / (1024 * 1024), 2),
        "only_in_decoder_count": len(only_dec),
        "only_in_decoder_mb": round(sum(dec_map[n]["bytes"] for n in only_dec) / (1024 * 1024), 2),
        "only_in_past_count": len(only_past),
        "only_in_past_mb": round(sum(past_map[n]["bytes"] for n in only_past) / (1024 * 1024), 2),
        "diverged_same_name_count": len(diverged),
        "diverged_same_name_sample": diverged[:10],
        "embed_or_lm_head_in_decoder": embed_inits,
    }
    report["decoder_overlap"] = overlap

    print("\n=== INT8 Decoder Overlap ===")
    print(f"  shared names      : {overlap['shared_name_count']} / {overlap['decoder_init_count']} dec, {overlap['past_init_count']} past")
    print(f"  exact match (sha) : {overlap['exact_match_by_name_and_sha_count']} ({overlap['exact_match_by_name_and_sha_mb']} MB)")
    print(f"  only in decoder   : {overlap['only_in_decoder_count']} ({overlap['only_in_decoder_mb']} MB)")
    print(f"  only in past      : {overlap['only_in_past_count']} ({overlap['only_in_past_mb']} MB)")
    print(f"  diverged same name: {overlap['diverged_same_name_count']}")
    print("  embed/lm_head/vocab=256206 in decoder:")
    for e in embed_inits:
        print(f"    - {e['name']} | {e['shape']} | {e['dtype']} | {e['mb']} MB | sha={e['sha16']}")

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved audit report to {OUT_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
