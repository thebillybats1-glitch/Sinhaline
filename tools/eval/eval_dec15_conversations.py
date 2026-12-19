#!/usr/bin/env python3
"""
100% local/offline evaluation of authentic multi-speaker Sinhala + English
recordings (e.g. C:\\Users\\LordZero\\Music\\voices dec_15) through Sinhaline's
exact offline pipeline:

  1. Decode .m4a -> 16 kHz mono PCM16 WAV (via imageio-ffmpeg)
  2. Segment with Silero VAD v5 (public/vad/silero_vad_v5.onnx via sherpa-onnx)
  3. Transcribe each segment with SinhaSpeech-small sherpa-onnx INT8
     (max_tokens_per_second=40, matching SherpaOnnxWhisperBackend.kt)
  4. Translate each segment SI -> EN with NLLB-200 distilled 600M INT8 merged
     (matching NllbOnnxTranslateBackend.kt)
  5. Write gitignored JSON + human-scorable Markdown reports under bench/results/
     and export the 5 hardest segments for live Galaxy S24 parity replay.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
import onnxruntime as ort
import sherpa_onnx
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "nllb" / "phase_c"))
from validate_correctness import (  # noqa: E402
    DECODER_START_ID,
    EOS_ID,
    HEAD_DIM,
    LANG_IDS,
    MAX_NEW_TOKENS,
    NUM_HEADS,
    NUM_LAYERS,
    decode_tokens,
    encode_input,
    load_tokenizer,
)

DEFAULT_SOURCE_DIR = Path(r"C:\Users\LordZero\Music\voices dec_15")
VAD_MODEL_PATH = ROOT / "public" / "vad" / "silero_vad_v5.onnx"
WHISPER_DIR = ROOT / "tools" / "whisper" / "out" / "sinhaspeech-small-int8"
NLLB_ENC_PATH = ROOT / "tools" / "nllb" / "out" / "int8" / "encoder_model.onnx"
NLLB_DEC_PATH = ROOT / "tools" / "nllb" / "out" / "phase_c" / "decoder_model_merged_int8.onnx"

PILOT_FILES = [
    "Voice 261215_144509.m4a",  # 10s
    "Voice 261215_144527.m4a",  # 4s
    "Voice 261215_144716.m4a",  # 7s
    "Voice 261215_153220.m4a",  # 28s
    "Voice 261215_153252.m4a",  # 21s
    "Voice 261215_153318.m4a",  # 30s
    "Voice 261215_144737.m4a",  # 2m09s
    "Voice 261215_150007.m4a",  # 1m54s
]


def fmt_ts(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def compute_rms_db(samples: np.ndarray) -> float:
    if len(samples) == 0:
        return -100.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-9:
        return -100.0
    return round(20.0 * math.log10(rms), 1)


def normalize_audio_agc(
    samples: np.ndarray,
    target_rms_db: float = -18.0,
    max_gain_db: float = 16.0,
    peak_limit: float = 0.95,
) -> tuple[np.ndarray, float]:
    """Lift quiet room recordings toward target_rms_db without clipping peaks."""
    if len(samples) == 0:
        return samples, 0.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms < 1e-5:
        return samples, 0.0
    cur_db = 20.0 * math.log10(rms)
    gain_db = min(max(target_rms_db - cur_db, 0.0), max_gain_db)
    if gain_db <= 0.25:
        return samples, 0.0
    gain = 10.0 ** (gain_db / 20.0)
    peak = float(np.max(np.abs(samples)))
    if peak > 1e-6 and peak * gain > peak_limit:
        gain = peak_limit / peak
        gain_db = 20.0 * math.log10(max(gain, 1.0))
    if gain <= 1.01:
        return samples, 0.0
    boosted = np.clip(samples * gain, -peak_limit, peak_limit).astype(np.float32)
    return boosted, round(gain_db, 1)


def split_long_segment(
    seg_samples: np.ndarray,
    start_s: float,
    max_speech_s: float,
    overlap_s: float = 0.35,
    sr: int = 16000,
) -> list[tuple[float, np.ndarray]]:
    """Hard-split any continuous-chatter segment > max_speech_s at lowest-energy 20ms frame."""
    max_len = int(round(max_speech_s * sr))
    if len(seg_samples) <= max_len:
        return [(start_s, seg_samples)]

    out: list[tuple[float, np.ndarray]] = []
    ov_len = int(round(overlap_s * sr))
    frame = int(round(0.02 * sr))  # 20 ms
    pos = 0
    total = len(seg_samples)

    while pos < total:
        rem = total - pos
        if rem <= max_len:
            out.append((start_s + pos / sr, seg_samples[pos:]))
            break
        # Search lowest-energy 20ms window between 65% and 100% of max_len
        win_start = pos + int(max_len * 0.65)
        win_end = pos + max_len
        best_cut = win_end
        best_energy = float("inf")
        for c in range(win_start, win_end - frame + 1, frame):
            e = float(np.mean(np.square(seg_samples[c : c + frame], dtype=np.float64)))
            if e < best_energy:
                best_energy = e
                best_cut = c + frame // 2
        out.append((start_s + pos / sr, seg_samples[pos:best_cut]))
        pos = max(best_cut - ov_len, pos + frame)
    return out


def script_stats(text: str) -> dict[str, Any]:
    nfc = unicodedata.normalize("NFC", text or "")
    si = sum(1 for ch in nfc if "\u0D80" <= ch <= "\u0DFF")
    la = sum(1 for ch in nfc if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    total_alpha = si + la
    return {
        "sinhala_chars": si,
        "latin_chars": la,
        "sinhala_ratio": round(si / total_alpha, 3) if total_alpha else 0.0,
        "latin_ratio": round(la / total_alpha, 3) if total_alpha else 0.0,
    }


def collapse_stt_repetitions(text: str) -> str:
    """Collapse 3+ consecutive repeated word n-grams (n=1..4) while keeping 2x Sinhala reduplications."""
    trimmed = text.strip()
    if not trimmed:
        return ""
    words = trimmed.split()
    if len(words) < 3:
        return trimmed
    for ngram in range(1, 5):
        out: list[str] = []
        i = 0
        while i < len(words):
            if i + ngram * 3 <= len(words):
                repeats = 1
                while i + (repeats + 1) * ngram <= len(words):
                    if words[i : i + ngram] != words[i + repeats * ngram : i + (repeats + 1) * ngram]:
                        break
                    repeats += 1
                if repeats >= 3:
                    out.extend(words[i : i + ngram])
                    i += repeats * ngram
                    continue
            out.append(words[i])
            i += 1
        words = out
    return " ".join(words)


def compute_banned_next_tokens(generated_ids: list[int], no_repeat_ngram: int = 4) -> set[int]:
    n = len(generated_ids)
    if n < 2:
        return set()
    banned: set[int] = set()
    if generated_ids[-1] == generated_ids[-2]:
        banned.add(generated_ids[-1])
    if n >= 4 and generated_ids[-4] == generated_ids[-2] and generated_ids[-3] == generated_ids[-1]:
        banned.add(generated_ids[-2])
    prefix_len = no_repeat_ngram - 1
    if n >= no_repeat_ngram:
        tail = generated_ids[n - prefix_len :]
        for i in range(0, n - no_repeat_ngram + 1):
            if generated_ids[i : i + prefix_len] == tail:
                banned.add(generated_ids[i + prefix_len])
    banned.discard(EOS_ID)
    return banned


def run_merged_guarded(
    enc: ort.InferenceSession,
    dec_merged: ort.InferenceSession,
    input_ids: np.ndarray,
    attn_mask: np.ndarray,
    tgt_lang_id: int,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> list[int]:
    enc_out = enc.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
    src_len = input_ids.shape[1]
    empty_dec = np.zeros((1, NUM_HEADS, 0, HEAD_DIM), dtype=np.float32)
    empty_enc = np.zeros((1, NUM_HEADS, src_len, HEAD_DIM), dtype=np.float32)
    past_kv: dict[str, np.ndarray] = {}
    for i in range(NUM_LAYERS):
        past_kv[f"past_key_values.{i}.decoder.key"] = empty_dec
        past_kv[f"past_key_values.{i}.decoder.value"] = empty_dec
        past_kv[f"past_key_values.{i}.encoder.key"] = empty_enc
        past_kv[f"past_key_values.{i}.encoder.value"] = empty_enc

    out_names = [o.name for o in dec_merged.get_outputs()]
    outputs = dec_merged.run(
        None,
        {
            "encoder_attention_mask": attn_mask,
            "input_ids": np.array([[DECODER_START_ID, tgt_lang_id]], dtype=np.int64),
            "encoder_hidden_states": enc_out,
            "use_cache_branch": np.array([False], dtype=np.bool_),
            **past_kv,
        },
    )
    out_map = dict(zip(out_names, outputs))
    generated = [tgt_lang_id]

    def pick_next(logits_1d: np.ndarray) -> int:
        banned = compute_banned_next_tokens(generated)
        if banned:
            logits_1d = logits_1d.copy()
            for idx in banned:
                if 0 <= idx < logits_1d.shape[0]:
                    logits_1d[idx] = -1e9
        return int(np.argmax(logits_1d))

    next_token = pick_next(out_map["logits"][0, -1, :])
    generated.append(next_token)
    if next_token == EOS_ID:
        return generated

    for i in range(NUM_LAYERS):
        past_kv[f"past_key_values.{i}.decoder.key"] = out_map[f"present.{i}.decoder.key"]
        past_kv[f"past_key_values.{i}.decoder.value"] = out_map[f"present.{i}.decoder.value"]
        past_kv[f"past_key_values.{i}.encoder.key"] = out_map[f"present.{i}.encoder.key"]
        past_kv[f"past_key_values.{i}.encoder.value"] = out_map[f"present.{i}.encoder.value"]

    while len(generated) - 1 < max_new_tokens:
        p_out = dec_merged.run(
            None,
            {
                "encoder_attention_mask": attn_mask,
                "input_ids": np.array([[next_token]], dtype=np.int64),
                "encoder_hidden_states": enc_out,
                "use_cache_branch": np.array([True], dtype=np.bool_),
                **past_kv,
            },
        )
        p_map = dict(zip(out_names, p_out))
        next_token = pick_next(p_map["logits"][0, -1, :])
        generated.append(next_token)
        if next_token == EOS_ID:
            break
        for i in range(NUM_LAYERS):
            past_kv[f"past_key_values.{i}.decoder.key"] = p_map[f"present.{i}.decoder.key"]
            past_kv[f"past_key_values.{i}.decoder.value"] = p_map[f"present.{i}.decoder.value"]

    return generated


def has_repetition_loop(text: str) -> bool:
    words = text.strip().split()
    if len(words) < 6:
        return False
    # Flag if any 2-word bigram repeats 3+ times consecutively
    for i in range(len(words) - 5):
        if words[i : i + 2] == words[i + 2 : i + 4] == words[i + 4 : i + 6]:
            return True
    return False


def decode_m4a_to_wav16k(src_m4a: Path, dst_wav: Path, ffmpeg_exe: str) -> tuple[np.ndarray, float]:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if not dst_wav.exists() or dst_wav.stat().st_mtime < src_m4a.stat().st_mtime:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_m4a),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-sample_fmt",
            "s16",
            str(dst_wav),
        ]
        subprocess.run(cmd, check=True)
    samples, sr = sf.read(str(dst_wav), dtype="float32")
    if sr != 16000:
        raise RuntimeError(f"Expected 16000 Hz, got {sr} for {dst_wav}")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples.astype(np.float32), len(samples) / 16000.0


def segment_with_silero_vad(
    samples: np.ndarray,
    vad_model: Path,
    threshold: float = 0.30,
    min_speech_s: float = 0.25,
    min_silence_s: float = 0.45,
    max_speech_s: float = 8.0,
) -> list[dict[str, Any]]:
    cfg = sherpa_onnx.VadModelConfig(
        silero_vad=sherpa_onnx.SileroVadModelConfig(
            model=str(vad_model),
            threshold=threshold,
            min_silence_duration=min_silence_s,
            min_speech_duration=min_speech_s,
            max_speech_duration=max_speech_s,
            window_size=512,
        ),
        sample_rate=16000,
        num_threads=2,
        provider="cpu",
        debug=False,
    )
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60.0)
    window = 512
    for offset in range(0, len(samples), window):
        chunk = samples[offset : offset + window]
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        vad.accept_waveform(chunk)
    vad.flush()

    segments: list[dict[str, Any]] = []
    while not vad.empty():
        seg = vad.front
        seg_samples = np.asarray(seg.samples, dtype=np.float32)
        start_s = seg.start / 16000.0
        for sub_start, sub_samples in split_long_segment(seg_samples, start_s, max_speech_s):
            dur_s = len(sub_samples) / 16000.0
            segments.append({
                "start_s": round(sub_start, 3),
                "end_s": round(sub_start + dur_s, 3),
                "duration_s": round(dur_s, 3),
                "rms_db": compute_rms_db(sub_samples),
                "vad_fallback": False,
                "samples": sub_samples,
            })
        vad.pop()

    # Fallback if a short clip had speech below VAD threshold
    if not segments and len(samples) > 0:
        capped = samples[: int(max_speech_s * 16000)]
        dur_s = len(capped) / 16000.0
        segments.append({
            "start_s": 0.0,
            "end_s": round(dur_s, 3),
            "duration_s": round(dur_s, 3),
            "rms_db": compute_rms_db(capped),
            "vad_fallback": True,
            "samples": capped,
        })
    return segments


def build_whisper_recognizer(threads: int = 4) -> sherpa_onnx.OfflineRecognizer:
    enc = WHISPER_DIR / "sinhaspeech-small-encoder.int8.onnx"
    dec = WHISPER_DIR / "sinhaspeech-small-decoder.int8.onnx"
    tok = WHISPER_DIR / "sinhaspeech-small-tokens.txt"
    for p in (enc, dec, tok):
        if not p.exists():
            raise FileNotFoundError(f"Missing Whisper asset: {p}")
    return sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=str(enc),
        decoder=str(dec),
        tokens=str(tok),
        language="si",
        task="transcribe",
        num_threads=threads,
        provider="cpu",
        debug=False,
    )


def build_nllb_sessions(threads: int = 4) -> tuple[ort.InferenceSession, ort.InferenceSession, Any]:
    for p in (NLLB_ENC_PATH, NLLB_DEC_PATH):
        if not p.exists():
            raise FileNotFoundError(f"Missing NLLB asset: {p}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    enc = ort.InferenceSession(str(NLLB_ENC_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(NLLB_DEC_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    tok = load_tokenizer()
    return enc, dec, tok


def select_hard_segments(all_segments: list[dict[str, Any]], count: int = 5) -> list[dict[str, Any]]:
    """Pick up to `count` diverse, challenging segments for live S24 parity replay."""
    scored: list[tuple[float, dict[str, Any]]] = []
    for seg in all_segments:
        if not seg.get("stt_text"):
            continue
        score = 0.0
        flags = set(seg.get("flags", []))
        if "LATIN/EN" in flags:
            score += 4.0
        if "REPETITION" in flags:
            score += 4.0
        if "QUIET_BG" in flags:
            score += 3.0
        if "LONG_CHUNK" in flags:
            score += 2.5
        if 3.0 <= seg["duration_s"] <= 11.5:
            score += 1.5
        # Slight bonus for longer transcripts with mixed content
        score += min(len(seg["stt_text"]) / 60.0, 2.0)
        scored.append((score, seg))
    scored.sort(key=lambda x: x[0], reverse=True)

    picked: list[dict[str, Any]] = []
    seen_files: dict[str, int] = {}
    for _, seg in scored:
        fn = seg["source_file"]
        if seen_files.get(fn, 0) >= 2:
            continue
        picked.append(seg)
        seen_files[fn] = seen_files.get(fn, 0) + 1
        if len(picked) >= count:
            break
    return picked


def write_markdown_report(report: dict[str, Any], out_md: Path) -> None:
    lines: list[str] = []
    s = report["summary"]
    lines.append(f"# Authentic Conversation Offline Evaluation (`voices dec_15` — {report['tier']})")
    lines.append("")
    lines.append(f"- **Timestamp:** `{report['timestamp']}`")
    lines.append("- **Pipeline:** `Silero VAD v5` → `SinhaSpeech-small INT8 (sherpa-onnx, max_tokens_per_second=40)` → `NLLB-200 distilled 600M INT8 (sin_Sinh → eng_Latn)`")
    lines.append("- **Mode:** 100% local/offline (zero cloud uploads)")
    lines.append(f"- **Files:** {s['file_count']} recordings ({s['total_audio_s']:.1f} s / {s['total_audio_s']/60:.2f} min total)")
    lines.append(f"- **VAD Segments:** {s['segment_count']} speech segments ({s['total_speech_s']:.1f} s speech, {s['speech_ratio_pct']:.1f}% of audio)")
    lines.append(f"- **STT Performance:** mean `{s['mean_stt_ms']:.0f} ms` / segment, overall RTF `{s['overall_stt_rtf']:.2f}x`")
    lines.append(f"- **Translate Performance:** mean `{s['mean_nllb_ms']:.0f} ms` / segment")
    lines.append(
        f"- **Diagnostic Flags:** `QUIET_BG={s['flag_counts'].get('QUIET_BG', 0)}`, "
        f"`LATIN/EN={s['flag_counts'].get('LATIN/EN', 0)}`, "
        f"`LONG_CHUNK={s['flag_counts'].get('LONG_CHUNK', 0)}`, "
        f"`REPETITION={s['flag_counts'].get('REPETITION', 0)}`, "
        f"`EMPTY_STT={s['flag_counts'].get('EMPTY_STT', 0)}`"
    )
    lines.append("")
    lines.append("## Per-Recording Summary")
    lines.append("")
    lines.append("| Recording | Duration | Segments | Speech % | Median RMS dB | Mean STT (ms) | Mean NLLB (ms) | Flags |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for rec in report["recordings"]:
        flag_str = ", ".join(f"{k}:{v}" for k, v in sorted(rec["flag_counts"].items())) or "—"
        lines.append(
            f"| `{rec['source_file']}` | {rec['duration_s']:.1f}s | {rec['segment_count']} | "
            f"{rec['speech_ratio_pct']:.0f}% | {rec['median_rms_db']:.1f} | "
            f"{rec['mean_stt_ms']:.0f} | {rec['mean_nllb_ms']:.0f} | {flag_str} |"
        )
    lines.append("")
    lines.append("## Segment-by-Segment Human Review Sheet")
    lines.append("")
    lines.append("> Score **Meaning (1–5)** per `docs/TEST_PLAN.md`: `5`=Exact, `4`=Clear minor diff, `3`=Partial/BG mixed, `2`=Key word/EN mangled, `1`=Hallucination/wrong.")
    lines.append("")

    for rec in report["recordings"]:
        lines.append(f"### `{rec['source_file']}` ({rec['duration_s']:.1f}s, {rec['segment_count']} segments)")
        lines.append("")
        lines.append("| Seg | Time | Dur | RMS dB | Flags | Sinhala STT (`SinhaSpeech-small`) | English Translation (`NLLB-200`) | Meaning (1-5) | Notes |")
        lines.append("| :--- | :--- | ---: | ---: | :--- | :--- | :--- | :---: | :--- |")
        for seg in rec["segments"]:
            ts = f"{fmt_ts(seg['start_s'])}–{fmt_ts(seg['end_s'])}"
            flags = ", ".join(seg["flags"]) if seg["flags"] else "—"
            stt = (seg["stt_text"] or "*(empty)*").replace("|", "\\|").replace("\n", " ")
            tr = (seg["nllb_en"] or "*(skipped)*").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{seg['seg_id']}` | `{ts}` | {seg['duration_s']:.1f}s | {seg['rms_db']:.1f} | {flags} | {stt} | {tr} | | |"
            )
        lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline evaluation of authentic voices dec_15 recordings.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--tier", choices=["pilot", "all"], default="pilot")
    parser.add_argument("--vad-threshold", type=float, default=0.30)
    parser.add_argument("--max-segment-sec", type=float, default=8.0)
    parser.add_argument("--min-silence-sec", type=float, default=0.45)
    parser.add_argument("--no-agc", action="store_true", help="Disable loudness normalization before VAD/STT.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true", help="Decode + Silero VAD only; skip STT/NLLB inference.")
    args = parser.parse_args()

    if not args.source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {args.source_dir}")
    if not VAD_MODEL_PATH.exists():
        raise FileNotFoundError(f"Silero VAD model not found: {VAD_MODEL_PATH}")

    all_m4a = sorted(args.source_dir.glob("*.m4a"))
    if args.tier == "pilot":
        wanted = set(PILOT_FILES)
        selected = [p for p in all_m4a if p.name in wanted]
        # Preserve PILOT_FILES ordering
        order = {name: i for i, name in enumerate(PILOT_FILES)}
        selected.sort(key=lambda p: order.get(p.name, 999))
    else:
        selected = all_m4a

    if not selected:
        raise RuntimeError(f"No .m4a files matched tier={args.tier} in {args.source_dir}")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    wav_dir = ROOT / "bench" / "clips" / "dec15" / "wav"
    seg_dir = ROOT / "bench" / "clips" / "dec15" / "segments"
    results_dir = ROOT / "bench" / "results"
    seg_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Decode & Silero VAD v5 ({args.tier}: {len(selected)} files) ===")
    decoded_files: list[dict[str, Any]] = []
    total_audio_s = 0.0
    total_speech_s = 0.0
    total_segs = 0

    for m4a in selected:
        stem = m4a.stem.replace(" ", "_")
        wav_path = wav_dir / f"{stem}.wav"
        samples, dur_s = decode_m4a_to_wav16k(m4a, wav_path, ffmpeg_exe)
        raw_rms = compute_rms_db(samples)
        agc_gain = 0.0
        if not args.no_agc:
            samples, agc_gain = normalize_audio_agc(samples)
        segs = segment_with_silero_vad(
            samples,
            VAD_MODEL_PATH,
            threshold=args.vad_threshold,
            min_silence_s=args.min_silence_sec,
            max_speech_s=args.max_segment_sec,
        )
        speech_s = sum(s["duration_s"] for s in segs)
        total_audio_s += dur_s
        total_speech_s += speech_s
        total_segs += len(segs)
        max_seg_s = max((s["duration_s"] for s in segs), default=0.0)
        print(
            f"  {m4a.name:25s}  dur={dur_s:6.1f}s  rms={raw_rms:5.1f}dB (+{agc_gain:4.1f}dB)  "
            f"segs={len(segs):3d} (max={max_seg_s:4.1f}s)  speech={speech_s:5.1f}s ({(100.0*speech_s/dur_s if dur_s else 0):4.1f}%)"
        )
        decoded_files.append({
            "source_file": m4a.name,
            "stem": stem,
            "duration_s": round(dur_s, 3),
            "segments": segs,
        })

    print(
        f"TOTAL: {len(selected)} files | audio={total_audio_s:.1f}s ({total_audio_s/60:.2f} min) | "
        f"segments={total_segs} | speech={total_speech_s:.1f}s ({100.0*total_speech_s/total_audio_s:.1f}%)"
    )

    if args.dry_run:
        print("Dry-run complete (skipped STT and NLLB inference).")
        return

    print("\n=== Loading SinhaSpeech-small INT8 (sherpa-onnx) ===")
    t0 = time.perf_counter()
    recognizer = build_whisper_recognizer(threads=args.threads)
    print(f"  Whisper loaded in {time.perf_counter() - t0:.2f}s")

    print("=== Loading NLLB-200 INT8 merged (onnxruntime) ===")
    t0 = time.perf_counter()
    nllb_enc, nllb_dec, nllb_tok = build_nllb_sessions(threads=args.threads)
    print(f"  NLLB loaded in {time.perf_counter() - t0:.2f}s")

    recordings_out: list[dict[str, Any]] = []
    flat_segments: list[dict[str, Any]] = []
    global_flags: dict[str, int] = {}
    stt_latencies: list[float] = []
    nllb_latencies: list[float] = []

    for rec in decoded_files:
        print(f"\n--- Processing {rec['source_file']} ({len(rec['segments'])} segments) ---")
        rec_segs_out: list[dict[str, Any]] = []
        rec_flags: dict[str, int] = {}
        rec_rms: list[float] = []
        rec_stt_ms: list[float] = []
        rec_nllb_ms: list[float] = []

        for idx, seg in enumerate(rec["segments"], start=1):
            seg_id = f"{rec['stem']}_seg{idx:03d}"
            seg_wav_path = seg_dir / f"{seg_id}.wav"
            samples = seg["samples"]
            sf.write(str(seg_wav_path), samples, 16000, subtype="PCM_16")

            # 1. STT
            t_s = time.perf_counter()
            stream = recognizer.create_stream()
            try:
                stream.set_option("max_tokens_per_second", "40")
                stream.set_option("max_context_tokens", "448")
            except Exception:
                pass
            stream.accept_waveform(16000, samples)
            recognizer.decode_stream(stream)
            stt_text = collapse_stt_repetitions(unicodedata.normalize("NFC", stream.result.text.strip()))
            stt_ms = (time.perf_counter() - t_s) * 1000.0
            stt_latencies.append(stt_ms)
            rec_stt_ms.append(stt_ms)

            stats = script_stats(stt_text)

            # 2. NLLB SI -> EN
            nllb_en = ""
            nllb_ms = 0.0
            if stt_text:
                t_n = time.perf_counter()
                input_ids, attn_mask = encode_input(nllb_tok, stt_text, "sin_Sinh")
                gen_ids = run_merged_guarded(nllb_enc, nllb_dec, input_ids, attn_mask, LANG_IDS["eng_Latn"])
                nllb_en = decode_tokens(nllb_tok, gen_ids)
                nllb_ms = (time.perf_counter() - t_n) * 1000.0
                nllb_latencies.append(nllb_ms)
                rec_nllb_ms.append(nllb_ms)

            # Diagnostic flags
            flags: list[str] = []
            if seg["vad_fallback"]:
                flags.append("VAD_FALLBACK")
            if seg["duration_s"] < 1.0:
                flags.append("SHORT<1s")
            if seg["duration_s"] >= args.max_segment_sec - 0.15:
                flags.append("LONG_CHUNK")
            if seg["rms_db"] <= -30.0:
                flags.append("QUIET_BG")
            if not stt_text:
                flags.append("EMPTY_STT")
            elif stats["latin_ratio"] >= 0.25:
                flags.append("LATIN/EN")
            if has_repetition_loop(stt_text):
                flags.append("REPETITION")

            for fl in flags:
                rec_flags[fl] = rec_flags.get(fl, 0) + 1
                global_flags[fl] = global_flags.get(fl, 0) + 1

            rec_rms.append(seg["rms_db"])
            seg_out = {
                "seg_id": seg_id,
                "source_file": rec["source_file"],
                "wav_path": str(seg_wav_path),
                "start_s": seg["start_s"],
                "end_s": seg["end_s"],
                "duration_s": seg["duration_s"],
                "rms_db": seg["rms_db"],
                "stt_text": stt_text,
                "stt_ms": round(stt_ms, 1),
                "stt_rtf": round((stt_ms / 1000.0) / max(seg["duration_s"], 0.01), 2),
                "script": stats,
                "nllb_en": nllb_en,
                "nllb_ms": round(nllb_ms, 1),
                "flags": flags,
            }
            rec_segs_out.append(seg_out)
            flat_segments.append(seg_out)
            print(
                f"  [{seg_id}] {fmt_ts(seg['start_s'])}-{fmt_ts(seg['end_s'])} ({seg['duration_s']:.1f}s, {seg['rms_db']:.1f}dB) "
                f"STT={stt_ms:.0f}ms TR={nllb_ms:.0f}ms {flags}"
            )
            print(f"    SI: {stt_text}")
            print(f"    EN: {nllb_en}")

        speech_s = sum(s["duration_s"] for s in rec_segs_out)
        recordings_out.append({
            "source_file": rec["source_file"],
            "duration_s": rec["duration_s"],
            "segment_count": len(rec_segs_out),
            "speech_s": round(speech_s, 3),
            "speech_ratio_pct": round(100.0 * speech_s / max(rec["duration_s"], 0.01), 1),
            "median_rms_db": round(float(np.median(rec_rms)), 1) if rec_rms else -100.0,
            "mean_stt_ms": round(float(np.mean(rec_stt_ms)), 1) if rec_stt_ms else 0.0,
            "mean_nllb_ms": round(float(np.mean(rec_nllb_ms)), 1) if rec_nllb_ms else 0.0,
            "flag_counts": rec_flags,
            "segments": rec_segs_out,
        })

    ts_tag = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    report = {
        "timestamp": ts_tag,
        "tier": args.tier,
        "source_dir": str(args.source_dir),
        "summary": {
            "file_count": len(recordings_out),
            "total_audio_s": round(total_audio_s, 3),
            "segment_count": len(flat_segments),
            "total_speech_s": round(total_speech_s, 3),
            "speech_ratio_pct": round(100.0 * total_speech_s / max(total_audio_s, 0.01), 1),
            "mean_stt_ms": round(float(np.mean(stt_latencies)), 1) if stt_latencies else 0.0,
            "overall_stt_rtf": round((sum(stt_latencies) / 1000.0) / max(total_speech_s, 0.01), 3),
            "mean_nllb_ms": round(float(np.mean(nllb_latencies)), 1) if nllb_latencies else 0.0,
            "flag_counts": global_flags,
        },
        "recordings": recordings_out,
    }

    out_json = results_dir / f"dec15_{args.tier}_{ts_tag}.json"
    out_md = results_dir / f"dec15_{args.tier}_{ts_tag}.md"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report, out_md)
    print(f"\nWrote JSON report: {out_json}")
    print(f"Wrote Markdown report: {out_md}")

    # Export top 5 hardest segments for S24 live replay
    hard5 = select_hard_segments(flat_segments, count=5)
    hard5_manifest = []
    for seg in hard5:
        wav_bytes = Path(seg["wav_path"]).read_bytes()
        hard5_manifest.append({
            "seg_id": seg["seg_id"],
            "source_file": seg["source_file"],
            "start_s": seg["start_s"],
            "end_s": seg["end_s"],
            "duration_s": seg["duration_s"],
            "rms_db": seg["rms_db"],
            "flags": seg["flags"],
            "pc_stt_text": seg["stt_text"],
            "pc_nllb_en": seg["nllb_en"],
            "wav_base64": base64.b64encode(wav_bytes).decode("ascii"),
        })
    hard5_path = results_dir / "dec15_s24_hard5.json"
    hard5_path.write_text(json.dumps(hard5_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote S24 hard-5 replay manifest ({len(hard5_manifest)} segments): {hard5_path}")


if __name__ == "__main__":
    main()
