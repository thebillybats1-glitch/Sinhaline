# Sinhaline

Mobile-first Sinhala ↔ English live conversation translator (Capacitor Android app & PWA) for spoken Sinhala and Singlish.

## Features

- **Hold-to-Record & Live Listen:** Single primary mic with slide-to-cancel, live waveform, haptics, and hands-free Silero VAD mode.
- **Chat-Bubble Translation:** High-contrast English translations with Sinhala transcripts, per-bubble TTS read-aloud, copy, and full-screen **"Show to other person"** display (with screen wake lock).
- **Quick Replies & Offline Phrasebook:** Suggested English replies translated to Sinhala/Singlish (casual, polite, formal), scenario phrasebook categories, and personal slang memory.
- **Online + On-Device Offline:** Routes to hosted SinhaSpeech / Gemini when online, with on-device `sherpa-onnx` (`SinhaSpeech-small` INT8) STT + `NLLB-200` INT8 / LiteRT-LM translation running co-resident on Android.
- **Dark-Default Layered UI:** Calm dark and light themes (switchable in Settings), 48px touch targets, and Android safe-area support.

## Project Phases

- **Phase 1 — Core Platform & Hybrid Pipeline:** Speech benchmark CLI, React + Tailwind PWA, serverless API with swappable STT/LLM providers (hosted SinhaSpeech Whisper on Modal + Gemini fallback), hands-free Silero ONNX VAD Live Listen, Capacitor Android shell, and hybrid online/offline STT + two-layer offline translation architecture.
- **Phase 2 — Resilience, Offline Native Hardening & UI/UX Redesign:** Request cancellation, one-tap turn retry, storage quota pruning, installed-model switching, searchable offline phrasebook with FTS5/FTS4 Colombo slang memory, native Android Sinhala TTS & resumable model downloads, full mobile-first dark/light UI/UX redesign (single primary mic, chat bubbles, scenario cards, full-screen show mode), and verified Android debug APK builds.
- **Phase 3 — Verified Galaxy S24 Offline Pipeline (`SinhaSpeech-small` + `NLLB-200`):** Exported & wired `SinhaSpeech-small` sherpa-onnx INT8 (`358 MB`, `3.34% CER` on OpenSLR Sinhala, `max_tokens_per_second=40`, `max_context_tokens=448`, soft-AGC, STT loop collapse), optimized `NLLB-200-distilled-600M` INT8 via tied `lm_head` + shared `embed_tokens` (`611 MB` pack, `1.7 s` cold load, no-repeat 4-gram decoder guard), added memory-aware `OfflineModelCoordinator` co-residency (`~1.5 GB` S24 PSS, `0 ms` per-turn reload, `90 s` idle unload), tuned Silero VAD (`0.35`, `8 s` cap), and built the local `tools/eval/` authentic conversation benchmark + S24 CDP replay harness.

## Quick Start

```bash
npm install
cp .env.example .env.local   # Add GEMINI_API_KEY (and optional SINHASPEECH_API_URL / APP_ACCESS_CODE)
npm run dev
```

### Verify & Build

```bash
npm run typecheck
npm test
npm run build
```

### Android APK

```bash
npm run cap:sync
cd android && ./gradlew assembleDebug
```

Prebuilt debug APKs are placed in [`releases/`](releases/). Release builds target `arm64-v8a` only.

## Pinned Native & Runtime Versions

| Component | Version / Status |
| :--- | :--- |
| `com.microsoft.onnxruntime:onnxruntime-android` | `1.20.0` *(NLLB-200 tied+shared INT8: 611 MB pack, 907 MB S24 PSS, 1.7 s load, no-repeat 4-gram guard)* |
| `com.google.ai.edge.litertlm:litertlm-android` | `0.20.1` *(linked via Maven; ready for Gemma 4 E2B `.litertlm`)* |
| `google/sentencepiece` (SentencePiece Lite amalgamated) | `v0.2.3` (`flatc v25.12.19`) |
| `sherpa-onnx.aar` | Bundled in `android/app/libs/` *(`SinhaSpeech-small` INT8: 358 MB, 3.34% CER + Silero VAD `0.35` + 3D-Speaker; co-resident with NLLB at ~1.5 GB S24 PSS)* |
| `whisper.cpp` | *Optional fallback — superseded on S24 by `sherpa-onnx` `SinhaSpeech-small` INT8* |
| Android NDK | `28.0.13004108` |
| CMake | `3.22.1` |

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Hosted STT](docs/PHASE3_HOSTED_STT.md) · [PWA](docs/PHASE4_PWA.md) · [Live Listen](docs/PHASE5_LIVE_LISTEN.md) · [Android Offline STT](docs/ANDROID_OFFLINE_STT.md) · [Android Offline Translation](docs/ANDROID_OFFLINE_TRANSLATION.md)
