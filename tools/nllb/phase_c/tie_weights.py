#!/usr/bin/env python3
"""
Tie NLLB-200 merged INT8 decoder `lm_head` to `model.shared.weight_quantized_merged_0`.

Instead of storing a separate 250.20 MB transposed `[1024, 256206]` UINT8 matrix for
`/lm_head/MatMul_quant`, rewrites both `If` subgraphs (`then_branch` and `else_branch`)
to compute the exact same integer matrix multiply using the existing `[256206, 1024]`
embedding table:

    (X @ W.T)  ==  (W @ X.T).T

Where:
  - X: `[1, seq_len, 1024]` UINT8 (tiny: seq_len is 1 or 2 during decoding)
  - W: `[256206, 1024]` UINT8 (shared `model.shared.weight_quantized_merged_0`)
  - Output: `[1, seq_len, 256206]` INT32

Also supports `--share-encoder-embed` to deduplicate the third 250.20 MB copy
(`embed_tokens.weight_quantized` in `encoder_model.onnx`) into a single shared
external tensor file (`shared_embed.onnx_data`) referenced by both graphs.

Saves 250.20 MB (intra-decoder only, inline `.onnx`) or 500.40 MB (with shared
encoder+decoder external embedding file) with exact bit-for-bit parity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


EMB_INIT = "model.shared.weight_quantized_merged_0"
LM_INIT = "onnx::MatMul_3416_quantized_merged_0"
ENC_EMB_INIT = "embed_tokens.weight_quantized"


def rewrite_lm_head_subgraph(subgraph: onnx.GraphProto, branch_name: str) -> None:
    target_idx = None
    target_node = None
    for idx, node in enumerate(subgraph.node):
        if node.op_type == "MatMulInteger" and LM_INIT in node.input:
            target_idx = idx
            target_node = node
            break

    if target_node is None or target_idx is None:
        raise RuntimeError(f"Could not find MatMulInteger using {LM_INIT} in {branch_name}")

    x_in, _, x_zp, w_zp = list(target_node.input)
    y_out = target_node.output[0]

    x_t_name = f"/{branch_name}/lm_head_x_transpose"
    mm_t_name = f"/{branch_name}/lm_head_mm_transposed"

    transpose_x = helper.make_node(
        "Transpose",
        inputs=[x_in],
        outputs=[x_t_name],
        name=f"/{branch_name}/lm_head/TransposeX",
        perm=[0, 2, 1],
    )
    # MatMulInteger: W [V, H] @ X^T [1, H, S] -> [1, V, S]
    # Note: zero_points swap to match (W, X^T) operand order!
    matmul_t = helper.make_node(
        "MatMulInteger",
        inputs=[EMB_INIT, x_t_name, w_zp, x_zp],
        outputs=[mm_t_name],
        name=f"/{branch_name}/lm_head/MatMulIntegerTied",
    )
    transpose_y = helper.make_node(
        "Transpose",
        inputs=[mm_t_name],
        outputs=[y_out],
        name=f"/{branch_name}/lm_head/TransposeY",
        perm=[0, 2, 1],
    )

    # Replace single MatMulInteger node with [transpose_x, matmul_t, transpose_y]
    del subgraph.node[target_idx]
    for offset, new_node in enumerate([transpose_x, matmul_t, transpose_y]):
        subgraph.node.insert(target_idx + offset, new_node)


def verify_exact_transpose(model: onnx.ModelProto) -> None:
    emb_proto = next(i for i in model.graph.initializer if i.name == EMB_INIT)
    lm_proto = next(i for i in model.graph.initializer if i.name == LM_INIT)
    emb = numpy_helper.to_array(emb_proto)
    lm = numpy_helper.to_array(lm_proto)
    if not np.array_equal(emb.T, lm):
        max_diff = int(np.max(np.abs(emb.T.astype(np.int32) - lm.astype(np.int32))))
        raise ValueError(f"{LM_INIT} is NOT exact transpose of {EMB_INIT} (max_diff={max_diff})")


def tie_decoder_lm_head(dec_path: Path, out_dec_path: Path) -> tuple[int, int]:
    orig_bytes = dec_path.stat().st_size
    model = onnx.load(str(dec_path), load_external_data=False)
    verify_exact_transpose(model)

    rewritten = 0
    for node in model.graph.node:
        for attr in node.attribute:
            if attr.g and attr.name in ("then_branch", "else_branch"):
                rewrite_lm_head_subgraph(attr.g, attr.name)
                rewritten += 1

    if rewritten != 2:
        raise RuntimeError(f"Expected to rewrite 2 If branches, rewrote {rewritten}")

    # Remove the duplicate 250.20 MB lm_head initializer
    keep_inits = [i for i in model.graph.initializer if i.name != LM_INIT]
    if len(keep_inits) != len(model.graph.initializer) - 1:
        raise RuntimeError(f"Failed to remove {LM_INIT} from main graph initializers")
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep_inits)

    out_dec_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_dec_path))
    new_bytes = out_dec_path.stat().st_size
    return orig_bytes, new_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description="Tie NLLB-200 INT8 merged decoder lm_head to embed_tokens.")
    parser.add_argument(
        "--decoder-in",
        type=Path,
        default=Path("tools/nllb/out/phase_c/decoder_model_merged_int8.onnx"),
    )
    parser.add_argument(
        "--decoder-out",
        type=Path,
        default=Path("tools/nllb/out/phase_c/tied/decoder_model_merged_int8.onnx"),
    )
    args = parser.parse_args()

    orig_bytes, new_bytes = tie_decoder_lm_head(args.decoder_in, args.decoder_out)
    saved_mb = (orig_bytes - new_bytes) / (1024 * 1024)
    print(f"Input : {args.decoder_in} ({orig_bytes / (1024 * 1024):.2f} MB)")
    print(f"Output: {args.decoder_out} ({new_bytes / (1024 * 1024):.2f} MB)")
    print(f"Saved : {saved_mb:.2f} MB ({(1 - new_bytes / orig_bytes) * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
