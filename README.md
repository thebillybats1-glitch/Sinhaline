# Sinhaline

Mobile-first Sinhala ↔ English live conversation translator (Capacitor Android app & PWA) for spoken Sinhala and Singlish.

## Features

- **Hold-to-Record & Live Listen:** Single primary mic with slide-to-cancel, live waveform, haptics, and hands-free Silero VAD mode.
- **Chat-Bubble Translation:** High-contrast English translations with Sinhala transcripts, per-bubble TTS read-aloud, copy, and full-screen **"Show to other person"** display (with screen wake lock).
- **Quick Replies & Offline Phrasebook:** Suggested English replies translated to Sinhala/Singlish (casual, polite, formal), scenario phrasebook categories, and personal slang memory.
- **Online + On-Device Offline:** Routes to hosted SinhaSpeech / Gemini when online, with on-device `whisper.cpp` / ONNX STT and offline phrasebook + NLLB/GGUF/LiteRT-LM translation on Android.
- **Dark-Default Layered UI:** Calm dark and light themes (switchable in Settings), 48px touch targets, and Android safe-area support.

## Project Phases

- **Phase 1 — Core Platform & Hybrid Pipeline:** Speech benchmark CLI, React + Tailwind PWA, serverless API with swappable STT/LLM providers (hosted SinhaSpeech Whisper on Modal + Gemini fallback), hands-free Silero ONNX VAD Live Listen, Capacitor Android shell, and hybrid online/offline STT + two-layer offline translation architecture.
- **Phase 2 — Resilience, Offline Native Hardening & UI/UX Redesign:** Request cancellation, one-tap turn retry, storage quota pruning, installed-model switching, searchable offline phrasebook with FTS5 Colombo slang memory, native Android Sinhala TTS & resumable model downloads, full mobile-first dark/light UI/UX redesign (single primary mic, chat bubbles, scenario cards, full-screen show mode), and verified Android debug APK builds.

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
| `com.microsoft.onnxruntime:onnxruntime-android` | `1.20.0` *(NLLB-200 tied+shared INT8: 611 MB pack, 907 MB S24 PSS, 1.7 s load)* |
| `com.google.ai.edge.litertlm:litertlm-android` | `0.20.1` *(optional / experimental)* |
| `google/sentencepiece` (SentencePiece Lite amalgamated) | `v0.2.3` (`flatc v25.12.19`) |
| `sherpa-onnx.aar` | Bundled in `android/app/libs/` *(live VAD/diarization + Whisper ONNX)* |
| `whisper.cpp` | *Validated — Phase D proved `SinhaSpeech-small` (3.01% CER) vs `whisper-base` (188.96% CER)* |
| Android NDK | `28.0.13004108` |
| CMake | `3.22.1` |

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Hosted STT](docs/PHASE3_HOSTED_STT.md) · [PWA](docs/PHASE4_PWA.md) · [Live Listen](docs/PHASE5_LIVE_LISTEN.md) · [Android Offline STT](docs/ANDROID_OFFLINE_STT.md) · [Android Offline Translation](docs/ANDROID_OFFLINE_TRANSLATION.md)
