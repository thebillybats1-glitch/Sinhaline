#!/usr/bin/env python3
"""
Phase D: Real Sinhala STT WER/CER benchmark comparing:
  - openai/whisper-base (baseline matching S24's whisper-base-int8)
  - SinhaSpeech/whisper-small-sinhala-run12-best (fine-tuned Sinhala Whisper Small)

Uses a cached shard of SPEAK-ASR/openslr-sinhala-asr (OpenSLR SLR52 test split),
samples N diverse speakers (duration 1.5s-12.0s), saves a CSV compatible with
tools/eval/evaluate_stt_wer.py, and writes JSON + Markdown baseline reports.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# Import repo scorer
import evaluate_stt_wer as scorer


def resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32)
    duration = len(audio) / float(orig_sr)
    target_len = int(round(duration * target_sr))
    old_idx = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    new_idx = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(new_idx, old_idx, audio).astype(np.float32)


def load_samples(num_samples: int) -> list[dict[str, object]]:
    parquet_path = hf_hub_download(
        "SPEAK-ASR/openslr-sinhala-asr",
        "data/test-00000-of-00003.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(parquet_path, columns=["file_id", "speaker_id", "text", "audio", "duration"])
    file_ids = table["file_id"].to_pylist()
    speaker_ids = table["speaker_id"].to_pylist()
    texts = table["text"].to_pylist()
    audios = table["audio"].to_pylist()
    durations = table["duration"].to_pylist()

    samples: list[dict[str, object]] = []
    seen_speakers: set[str] = set()
    for fid, spk, txt, aud, dur in zip(file_ids, speaker_ids, texts, audios, durations):
        if not txt or not txt.strip():
            continue
        if dur is None or dur < 1.5 or dur > 12.0:
            continue
        if spk in seen_speakers:
            continue
        raw_bytes = aud.get("bytes") if isinstance(aud, dict) else None
        if not raw_bytes:
            continue
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav_16k = resample_linear(wav, sr, 16000)
        seen_speakers.add(spk)
        samples.append({
            "file_id": fid,
            "speaker_id": spk,
            "reference": txt.strip(),
            "duration": float(dur),
            "audio": wav_16k,
        })
        if len(samples) >= num_samples:
            break
    return samples


def transcribe_model(
    model_id: str,
    samples: list[dict[str, object]],
    label: str,
) -> tuple[list[str], dict[str, float]]:
    print(f"\n[{label}] Loading {model_id} ...")
    t_load0 = time.perf_counter()
    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id)
    model.eval()
    load_s = time.perf_counter() - t_load0
    print(f"[{label}] Loaded in {load_s:.2f}s")

    forced_decoder_ids = processor.get_decoder_prompt_ids(language="si", task="transcribe")
    hyps: list[str] = []
    latencies_ms: list[float] = []
    total_audio_s = 0.0

    with torch.no_grad():
        for idx, sample in enumerate(samples, start=1):
            wav = sample["audio"]
            total_audio_s += float(sample["duration"])
            inputs = processor(wav, sampling_rate=16000, return_tensors="pt")
            t0 = time.perf_counter()
            pred_ids = model.generate(
                inputs.input_features,
                forced_decoder_ids=forced_decoder_ids,
                max_new_tokens=128,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            hyps.append(text)
            if idx <= 5 or idx % 5 == 0:
                print(f"  [{label}] {idx}/{len(samples)} ({dt_ms:.0f} ms) ref={sample['reference']!r} | hyp={text!r}")

    total_infer_s = sum(latencies_ms) / 1000.0
    stats = {
        "load_s": round(load_s, 2),
        "mean_ms": round(statistics.mean(latencies_ms), 1),
        "median_ms": round(statistics.median(latencies_ms), 1),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "total_audio_s": round(total_audio_s, 2),
        "rtf": round(total_infer_s / total_audio_s, 3) if total_audio_s else 0.0,
    }
    return hyps, stats


def transcribe_sherpa_onnx(
    pack_dir: Path,
    samples: list[dict[str, object]],
    label: str = "sinhaspeech-sherpa-int8",
    num_threads: int = 4,
) -> tuple[list[str], dict[str, float]]:
    import sherpa_onnx

    enc = next(p for p in pack_dir.glob("*encoder*.onnx"))
    dec = next(p for p in pack_dir.glob("*decoder*.onnx"))
    tok = next(p for p in pack_dir.glob("*tokens.txt"))

    print(f"\n[{label}] Loading sherpa-onnx Whisper INT8 from {pack_dir} ...")
    t_load0 = time.perf_counter()
    recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(enc),
        decoder=str(dec),
        tokens=str(tok),
        language="si",
        task="transcribe",
        num_threads=num_threads,
        provider="cpu",
    )
    load_s = time.perf_counter() - t_load0
    print(f"[{label}] Loaded in {load_s:.2f}s")

    hyps: list[str] = []
    latencies_ms: list[float] = []
    total_audio_s = 0.0

    for idx, sample in enumerate(samples, start=1):
        wav = np.asarray(sample["audio"], dtype=np.float32)
        total_audio_s += float(sample["duration"])
        stream = recognizer.create_stream()
        # Sinhala byte-BPE needs ~2-3 tokens/char (far above sherpa-onnx's default 6 tok/s)
        stream.set_option("max_tokens_per_second", "40")
        t0 = time.perf_counter()
        stream.accept_waveform(16000, wav)
        recognizer.decode_stream(stream)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        text = stream.result.text.strip()
        hyps.append(text)
        if idx <= 5 or idx % 5 == 0:
            print(f"  [{label}] {idx}/{len(samples)} ({dt_ms:.0f} ms) ref={sample['reference']!r} | hyp={text!r}")

    total_infer_s = sum(latencies_ms) / 1000.0
    stats = {
        "load_s": round(load_s, 2),
        "mean_ms": round(statistics.mean(latencies_ms), 1),
        "median_ms": round(statistics.median(latencies_ms), 1),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 1),
        "total_audio_s": round(total_audio_s, 2),
        "rtf": round(total_infer_s / total_audio_s, 3) if total_audio_s else 0.0,
    }
    return hyps, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase D real Sinhala STT WER/CER benchmark.")
    parser.add_argument("--num-samples", type=int, default=25)
    parser.add_argument("--sherpa-dir", type=Path, default=None, help="Optional exported sherpa-onnx Whisper INT8 pack dir to evaluate.")
    parser.add_argument("--csv-out", type=Path, default=Path("tools/eval/phase_d_stt_25.csv"))
    parser.add_argument("--json-out", type=Path, default=Path("tools/eval/baselines/phase_d_stt_wer.json"))
    parser.add_argument("--md-out", type=Path, default=Path("tools/eval/baselines/phase_d_stt_wer.md"))
    args = parser.parse_args()

    samples = load_samples(args.num_samples)
    total_dur = sum(float(s["duration"]) for s in samples)
    print(f"Loaded {len(samples)} diverse-speaker Sinhala utterances ({total_dur:.1f}s total audio).")

    if args.sherpa_dir is not None:
        sh_hyps, sh_stats = transcribe_sherpa_onnx(args.sherpa_dir, samples)
        sh_rows = [
            {
                "audio_file": str(s["file_id"]),
                "reference": str(s["reference"]),
                "sinhaspeech_sherpa_int8_hyp": h,
            }
            for s, h in zip(samples, sh_hyps)
        ]
        sh_score = scorer.score_column(sh_rows, "sinhaspeech_sherpa_int8_hyp")
        sh_score["latency"] = sh_stats
        out_json = Path("tools/eval/baselines/phase_d_sherpa_int8.json")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(sh_score, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n=== SHERPA-ONNX INT8 SUMMARY ===")
        print(
            f"sinhaspeech-small-int8 (sherpa-onnx): WER={sh_score['wer_pct']:.2f}%  "
            f"CER={sh_score['cer_pct']:.2f}%  word_edits={sh_score['word_edits']}/{sh_score['ref_words']}  "
            f"char_edits={sh_score['char_edits']}/{sh_score['ref_chars']}"
        )
        print(
            f"Latency: mean={sh_stats['mean_ms']:.1f}ms  median={sh_stats['median_ms']:.1f}ms  "
            f"p95={sh_stats['p95_ms']:.1f}ms  RTF={sh_stats['rtf']:.3f}x  load={sh_stats['load_s']:.2f}s"
        )
        print(f"Saved: {out_json}")
        return 0

    base_hyps, base_stats = transcribe_model("openai/whisper-base", samples, "whisper-base")
    sinha_hyps, sinha_stats = transcribe_model(
        "SinhaSpeech/whisper-small-sinhala-run12-best",
        samples,
        "sinhaspeech-small",
    )

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    with args.csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["audio_file", "reference", "whisper_base_hyp", "sinhaspeech_small_hyp"],
        )
        writer.writeheader()
        for s, bh, sh in zip(samples, base_hyps, sinha_hyps):
            row = {
                "audio_file": str(s["file_id"]),
                "reference": str(s["reference"]),
                "whisper_base_hyp": bh,
                "sinhaspeech_small_hyp": sh,
            }
            writer.writerow(row)
            rows.append(row)

    base_score = scorer.score_column(rows, "whisper_base_hyp")
    sinha_score = scorer.score_column(rows, "sinhaspeech_small_hyp")
    base_score["latency"] = base_stats
    sinha_score["latency"] = sinha_stats

    report = {
        "dataset": "SPEAK-ASR/openslr-sinhala-asr (data/test-00000-of-00003.parquet)",
        "num_samples": len(samples),
        "total_audio_s": round(total_dur, 2),
        "systems": [base_score, sinha_score],
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# Phase D: Sinhala STT WER/CER Benchmark",
        "",
        f"- **Dataset:** `SPEAK-ASR/openslr-sinhala-asr` (`test-00000-of-00003.parquet`, {len(samples)} diverse speakers, {total_dur:.1f}s total audio)",
        "- **Device:** Windows PC CPU (`torch 2.13.0+cpu`, FP32, forced `language=si`, `task=transcribe`)",
        "",
        "## Summary",
        "",
        "| Model | WER % | CER % | Word Edits | Mean Latency | RTF |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| `openai/whisper-base` *(S24 baseline)* | **{base_score['wer_pct']:.2f}%** | **{base_score['cer_pct']:.2f}%** | {base_score['word_edits']}/{base_score['ref_words']} | {base_stats['mean_ms']:.0f} ms | {base_stats['rtf']:.2f}x |",
        f"| `SinhaSpeech/whisper-small-sinhala-run12-best` | **{sinha_score['wer_pct']:.2f}%** | **{sinha_score['cer_pct']:.2f}%** | {sinha_score['word_edits']}/{sinha_score['ref_words']} | {sinha_stats['mean_ms']:.0f} ms | {sinha_stats['rtf']:.2f}x |",
        "",
        "## Per-Utterance Comparison",
        "",
        "| # | Audio ID | Reference | `whisper-base` (WER) | `SinhaSpeech-small` (WER) |",
        "| :---: | :--- | :--- | :--- | :--- |",
    ]
    for i, (r, b, sh) in enumerate(zip(rows, base_score["per_utterance"], sinha_score["per_utterance"]), start=1):
        lines.append(
            f"| {i} | `{r['audio_file']}` | {r['reference']} | {r['whisper_base_hyp']} ({b['wer']*100:.0f}%) | {r['sinhaspeech_small_hyp']} ({sh['wer']*100:.0f}%) |"
        )
    args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== PHASE D SUMMARY ===")
    print(f"openai/whisper-base                         : WER={base_score['wer_pct']:.2f}%  CER={base_score['cer_pct']:.2f}%  mean={base_stats['mean_ms']:.0f}ms  RTF={base_stats['rtf']:.2f}x")
    print(f"SinhaSpeech/whisper-small-sinhala-run12-best: WER={sinha_score['wer_pct']:.2f}%  CER={sinha_score['cer_pct']:.2f}%  mean={sinha_stats['mean_ms']:.0f}ms  RTF={sinha_stats['rtf']:.2f}x")
    print(f"Saved: {args.csv_out}, {args.json_out}, {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
