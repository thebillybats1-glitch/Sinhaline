# Sinhaline

Mobile-first Sinhala ↔ English live conversation translator (Capacitor Android app & PWA) for spoken Sinhala and Singlish.

## Features

- **Hold-to-Record & Live Listen:** Single primary mic with slide-to-cancel, live waveform, haptics, and hands-free Silero VAD mode.
- **Chat-Bubble Translation:** High-contrast English translations with Sinhala transcripts, per-bubble TTS read-aloud, copy, and full-screen **"Show to other person"** display (with screen wake lock).
- **Quick Replies & Offline Phrasebook:** Suggested English replies translated to Sinhala/Singlish (casual, polite, formal), scenario phrasebook categories, and personal slang memory.
- **Online + On-Device Offline:** Routes to hosted SinhaSpeech / Gemini when online, with on-device `whisper.cpp` / ONNX STT and offline phrasebook + NLLB/GGUF/LiteRT-LM translation on Android.
- **Dark-Default Layered UI:** Calm dark and light themes (switchable in Settings), 48px touch targets, and Android safe-area support.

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

Prebuilt debug APKs are placed in [`releases/`](releases/).

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [Hosted STT](docs/PHASE3_HOSTED_STT.md) · [PWA](docs/PHASE4_PWA.md) · [Live Listen](docs/PHASE5_LIVE_LISTEN.md) · [Android Offline STT](docs/ANDROID_OFFLINE_STT.md) · [Android Offline Translation](docs/ANDROID_OFFLINE_TRANSLATION.md)
