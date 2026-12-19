#!/usr/bin/env python3
"""
Export SinhaSpeech/whisper-small-sinhala-run12-best (HuggingFace Whisper)
to sherpa-onnx Whisper ONNX INT8 format:
  - small-encoder.int8.onnx
  - small-decoder.int8.onnx
  - small-tokens.txt

Reuses the exact graph rewrites, metadata keys, and dynamic QInt8 quantization
from the upstream sherpa-onnx scripts/whisper/export-onnx.py.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
from pathlib import Path
from typing import Dict

import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import WhisperForConditionalGeneration

import whisper
from whisper.model import (
    AudioEncoder,
    ModelDimensions,
    MultiHeadAttention,
    ResidualAttentionBlock,
    TextDecoder,
    Whisper,
    disable_sdpa,
)


def load_upstream_exporter(path: Path):
    spec = importlib.util.spec_from_file_location("sherpa_export_onnx", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hf_to_openai_state_dict(hf_sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map HuggingFace WhisperForConditionalGeneration state_dict keys to openai-whisper keys."""
    mapping = {
        "model.encoder.conv1.weight": "encoder.conv1.weight",
        "model.encoder.conv1.bias": "encoder.conv1.bias",
        "model.encoder.conv2.weight": "encoder.conv2.weight",
        "model.encoder.conv2.bias": "encoder.conv2.bias",
        "model.encoder.embed_positions.weight": "encoder.positional_embedding",
        "model.encoder.layer_norm.weight": "encoder.ln_post.weight",
        "model.encoder.layer_norm.bias": "encoder.ln_post.bias",
        "model.decoder.embed_tokens.weight": "decoder.token_embedding.weight",
        "model.decoder.embed_positions.weight": "decoder.positional_embedding",
        "model.decoder.layer_norm.weight": "decoder.ln.weight",
        "model.decoder.layer_norm.bias": "decoder.ln.bias",
    }

    def map_block(prefix_in: str, prefix_out: str, k: str) -> str | None:
        if not k.startswith(prefix_in):
            return None
        rest = k[len(prefix_in):]
        # e.g. "0.self_attn.q_proj.weight"
        parts = rest.split(".", 1)
        idx, sub = parts[0], parts[1]
        sub_map = {
            "self_attn.q_proj.weight": "attn.query.weight",
            "self_attn.q_proj.bias": "attn.query.bias",
            "self_attn.k_proj.weight": "attn.key.weight",
            "self_attn.v_proj.weight": "attn.value.weight",
            "self_attn.v_proj.bias": "attn.value.bias",
            "self_attn.out_proj.weight": "attn.out.weight",
            "self_attn.out_proj.bias": "attn.out.bias",
            "self_attn_layer_norm.weight": "attn_ln.weight",
            "self_attn_layer_norm.bias": "attn_ln.bias",
            "encoder_attn.q_proj.weight": "cross_attn.query.weight",
            "encoder_attn.q_proj.bias": "cross_attn.query.bias",
            "encoder_attn.k_proj.weight": "cross_attn.key.weight",
            "encoder_attn.v_proj.weight": "cross_attn.value.weight",
            "encoder_attn.v_proj.bias": "cross_attn.value.bias",
            "encoder_attn.out_proj.weight": "cross_attn.out.weight",
            "encoder_attn.out_proj.bias": "cross_attn.out.bias",
            "encoder_attn_layer_norm.weight": "cross_attn_ln.weight",
            "encoder_attn_layer_norm.bias": "cross_attn_ln.bias",
            "fc1.weight": "mlp.0.weight",
            "fc1.bias": "mlp.0.bias",
            "fc2.weight": "mlp.2.weight",
            "fc2.bias": "mlp.2.bias",
            "final_layer_norm.weight": "mlp_ln.weight",
            "final_layer_norm.bias": "mlp_ln.bias",
        }
        if sub in sub_map:
            return f"{prefix_out}.{idx}.{sub_map[sub]}"
        return None

    out: Dict[str, torch.Tensor] = {}
    for k, v in hf_sd.items():
        if k == "proj_out.weight":
            # Tied to decoder.token_embedding.weight in openai-whisper
            continue
        if k in mapping:
            out[mapping[k]] = v
            continue
        mapped = map_block("model.encoder.layers.", "encoder.blocks", k)
        if mapped:
            out[mapped] = v
            continue
        mapped = map_block("model.decoder.layers.", "decoder.blocks", k)
        if mapped:
            out[mapped] = v
            continue
        raise KeyError(f"Unmapped HuggingFace Whisper key: {k}")
    return out


def build_openai_whisper_from_hf(model_id: str) -> Whisper:
    print(f"Loading HuggingFace model: {model_id} ...")
    hf_model = WhisperForConditionalGeneration.from_pretrained(model_id)
    hf_model.eval()
    cfg = hf_model.config

    dims = ModelDimensions(
        n_mels=cfg.num_mel_bins,
        n_audio_ctx=cfg.max_source_positions,
        n_audio_state=cfg.d_model,
        n_audio_head=cfg.encoder_attention_heads,
        n_audio_layer=cfg.encoder_layers,
        n_vocab=cfg.vocab_size,
        n_text_ctx=cfg.max_target_positions,
        n_text_state=cfg.d_model,
        n_text_head=cfg.decoder_attention_heads,
        n_text_layer=cfg.decoder_layers,
    )
    print(f"Model dims: {dims}")

    oai_model = Whisper(dims)
    oai_sd = hf_to_openai_state_dict(hf_model.state_dict())
    missing, unexpected = oai_model.load_state_dict(oai_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch: missing={missing}, unexpected={unexpected}")
    oai_model.eval()
    print("Successfully converted HF -> OpenAI Whisper state_dict (strict=True, 0 mismatches).")
    return oai_model


def write_tokens_file(tokenizer, out_path: Path) -> None:
    d = {}
    for k, v in tokenizer.encoding._mergeable_ranks.items():
        d[v] = k
    for k, v in tokenizer.encoding._special_tokens.items():
        d[v] = k
    with out_path.open("w", encoding="utf-8") as f:
        for i in range(len(d)):
            if i not in d:
                continue
            token = d[i]
            if isinstance(token, str):
                token = token.encode("utf-8")
            s = base64.b64encode(token).decode("ascii")
            f.write(f"{s} {i}\n")
    print(f"Wrote tokens file: {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export SinhaSpeech Whisper Small to sherpa-onnx INT8.")
    parser.add_argument("--model-id", default="SinhaSpeech/whisper-small-sinhala-run12-best")
    parser.add_argument("--prefix", default="sinhaspeech-small")
    parser.add_argument("--out-dir", type=Path, default=Path("tools/whisper/out/sinhaspeech-small-int8"))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--keep-fp32", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    exp = load_upstream_exporter(Path(__file__).with_name("export-onnx.py"))

    # Apply upstream sherpa-onnx monkey-patches for variable T <= 30s and KV cache
    if hasattr(exp, "modified_audio_encoder_forward"):
        AudioEncoder.forward = exp.modified_audio_encoder_forward
    if hasattr(exp, "modified_text_decoder_forward"):
        TextDecoder.forward = exp.modified_text_decoder_forward
    if hasattr(exp, "modified_multi_head_attention_forward"):
        MultiHeadAttention.forward = exp.modified_multi_head_attention_forward
    if hasattr(exp, "modified_residual_attention_block_forward"):
        ResidualAttentionBlock.forward = exp.modified_residual_attention_block_forward

    model = build_openai_whisper_from_hf(args.model_id)
    tokenizer = whisper.tokenizer.get_tokenizer(model.is_multilingual, num_languages=model.num_languages)

    tokens_path = args.out_dir / f"{args.prefix}-tokens.txt"
    write_tokens_file(tokenizer, tokens_path)

    # Dummy mel input (30s)
    audio = torch.zeros(16000 * 30, dtype=torch.float32)
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).unsqueeze(0)
    batch_size = 1

    encoder = exp.AudioEncoderTensorCache(model.encoder, model.decoder)
    n_layer_cross_k, n_layer_cross_v = encoder(mel)

    enc_fp32 = args.out_dir / f"{args.prefix}-encoder.onnx"
    enc_int8 = args.out_dir / f"{args.prefix}-encoder.int8.onnx"
    print(f"Exporting encoder FP32 -> {enc_fp32} ...")
    torch.onnx.export(
        encoder,
        mel,
        str(enc_fp32),
        opset_version=args.opset,
        dynamo=False,
        input_names=["mel"],
        output_names=["n_layer_cross_k", "n_layer_cross_v"],
        dynamic_axes={
            "mel": {0: "n_audio", 2: "T"},
            "n_layer_cross_k": {1: "n_audio", 2: "T"},
            "n_layer_cross_v": {1: "n_audio", 2: "T"},
        },
    )

    encoder_meta_data = {
        "model_type": "whisper-small",
        "version": "1",
        "maintainer": "k2-fsa",
        "n_mels": model.dims.n_mels,
        "n_audio_ctx": model.dims.n_audio_ctx,
        "n_audio_state": model.dims.n_audio_state,
        "n_audio_head": model.dims.n_audio_head,
        "n_audio_layer": model.dims.n_audio_layer,
        "n_vocab": model.dims.n_vocab,
        "n_text_ctx": model.dims.n_text_ctx,
        "n_text_state": model.dims.n_text_state,
        "n_text_head": model.dims.n_text_head,
        "n_text_layer": model.dims.n_text_layer,
        "sot_sequence": ",".join(map(str, tokenizer.sot_sequence)),
        "all_language_tokens": ",".join(map(str, tokenizer.all_language_tokens)),
        "all_language_codes": ",".join(tokenizer.all_language_codes),
        "sot": tokenizer.sot,
        "sot_index": tokenizer.sot_sequence.index(tokenizer.sot),
        "eot": tokenizer.eot,
        "blank_id": tokenizer.encode(" ")[0],
        "is_multilingual": int(model.is_multilingual),
        "no_speech": tokenizer.no_speech,
        "non_speech_tokens": ",".join(map(str, tokenizer.non_speech_tokens)),
        "transcribe": tokenizer.transcribe,
        "translate": tokenizer.translate,
        "sot_prev": tokenizer.sot_prev,
        "sot_lm": tokenizer.sot_lm,
        "no_timestamps": tokenizer.no_timestamps,
    }
    exp.add_meta_data(filename=str(enc_fp32), meta_data=encoder_meta_data)

    tokens = torch.tensor([[tokenizer.sot, tokenizer.sot, tokenizer.sot]] * batch_size)
    decoder = exp.TextDecoderTensorCache(model.decoder, model.dims.n_text_ctx)
    self_k = torch.zeros((len(model.decoder.blocks), batch_size, model.dims.n_text_ctx, model.dims.n_text_state))
    self_v = torch.zeros((len(model.decoder.blocks), batch_size, model.dims.n_text_ctx, model.dims.n_text_state))
    offset = torch.zeros(1, dtype=torch.int64)
    _, self_k, self_v = decoder(tokens, self_k, self_v, n_layer_cross_k, n_layer_cross_v, offset)

    offset = torch.tensor([tokens.shape[1]], dtype=torch.int64)
    tokens = torch.tensor([[tokenizer.sot]] * batch_size)

    dec_fp32 = args.out_dir / f"{args.prefix}-decoder.onnx"
    dec_int8 = args.out_dir / f"{args.prefix}-decoder.int8.onnx"
    print(f"Exporting decoder FP32 -> {dec_fp32} ...")
    torch.onnx.export(
        decoder,
        (tokens, self_k, self_v, n_layer_cross_k, n_layer_cross_v, offset),
        str(dec_fp32),
        opset_version=args.opset,
        dynamo=False,
        input_names=[
            "tokens",
            "in_n_layer_self_k_cache",
            "in_n_layer_self_v_cache",
            "n_layer_cross_k",
            "n_layer_cross_v",
            "offset",
        ],
        output_names=["logits", "out_n_layer_self_k_cache", "out_n_layer_self_v_cache"],
        dynamic_axes={
            "tokens": {0: "n_audio", 1: "n_tokens"},
            "in_n_layer_self_k_cache": {1: "n_audio"},
            "in_n_layer_self_v_cache": {1: "n_audio"},
            "n_layer_cross_k": {1: "n_audio", 2: "T"},
            "n_layer_cross_v": {1: "n_audio", 2: "T"},
        },
    )

    print("Quantizing encoder & decoder to dynamic QInt8 ...")
    quantize_dynamic(
        model_input=str(enc_fp32),
        model_output=str(enc_int8),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )
    quantize_dynamic(
        model_input=str(dec_fp32),
        model_output=str(dec_int8),
        op_types_to_quantize=["MatMul"],
        weight_type=QuantType.QInt8,
    )

    if not args.keep_fp32:
        enc_fp32.unlink(missing_ok=True)
        dec_fp32.unlink(missing_ok=True)

    mb = 1024 * 1024
    print(f"\nExport complete in {args.out_dir}:")
    print(f"  encoder INT8 : {enc_int8.name} ({enc_int8.stat().st_size / mb:.2f} MB)")
    print(f"  decoder INT8 : {dec_int8.name} ({dec_int8.stat().st_size / mb:.2f} MB)")
    print(f"  tokens       : {tokens_path.name} ({tokens_path.stat().st_size / 1024:.1f} KB)")
    print(f"  TOTAL        : {(enc_int8.stat().st_size + dec_int8.stat().st_size + tokens_path.stat().st_size) / mb:.2f} MB")
    return 0


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with disable_sdpa():
        raise SystemExit(main())
