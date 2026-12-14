# Sinhaline — Sinhala Conversation Translator

A mobile-first PWA and Android app that helps English speakers follow and participate in spoken Sinhala and Singlish conversations:

1. Hold to record spoken Sinhala (or mixed Sinhala–English / Singlish).
2. View the **Sinhala transcript** and **natural English translation** with conversation context.
3. Choose from **2–3 short suggested English replies** or write your own.
4. Show or read aloud the reply in **large Sinhala script** with an optional **Singlish** guide.

## Project Status

- **Phases 0–2 (Complete):** Architecture, speech benchmark CLI (`npm run bench`) with Sinhala NFC CER/WER metrics, React + Tailwind frontend (`src/`), and serverless API (`api/`, `lib/api/`, `lib/llm/`, `lib/stt/`) with swappable STT/LLM providers deployed on Vercel.
- **Phase 3 (Complete):** Hosted `SinhaSpeech` Whisper on Modal T4 GPU (`services/sinhaspeech-modal/README.md`) wired to `SINHASPEECH_API_URL`, with automatic fallback to `gemini-flash-audio` and `/api/warmup` pre-warming.
- **Phase 4 (Complete):** Installable Android PWA (`vite-plugin-pwa`, offline Workbox shell), haptic hold-to-record, conversation scenario presets, and `si-LK` `speechSynthesis` read-aloud.
- **Phase 5 (Complete):** Hands-free **Live Listen** mode with Silero ONNX VAD (`@ricky0123/vad-web`) and adaptive fallback routed to `gemini-flash-audio`.
- **Phase 6 (Complete):** Capacitor 9 Android shell (`android/`), hybrid online/offline router, `whisper.cpp` NDK STT plugin, and two-layer offline translation (rule-based phrasebook + pluggable NLLB-200 / GGUF / LiteRT-LM runtime slots).
- **Phase 7 (In Progress — 7a–7d Complete, 7e Debug APK Built / Device QA Pending):**
  - **7a–7b (Resilience):** Composed `AbortSignal` request cancellation, one-tap turn **Retry**, `QuotaExceededError` pruning in `src/lib/storage.ts`, and interrupted-turn recovery.
  - **7c–7d (Offline UX & Native Hardening):** Installed-model switcher in `SettingsScreen.tsx`, searchable `PhrasebookDrawer` with exact phrasebook + FTS5 Colombo slang retrieval (`lib/llm/offline/colombo-slang.ts`, `ColomboSlangFtsStore.kt`), `LiteRtLmTranslateBackend.kt` wiring, `AtomicBoolean` download cancellation, HTTP `Range` resume with SHA-256 verification, `onTrimMemory` unloading, `SinhalineTtsPlugin` (`si-LK`), and Light + AMOLED Dark One UI shell (`src/index.css`, `android/app/src/main/res/`).
  - **7e (Android Build & Device QA):** `npm run cap:sync` and `.\gradlew.bat assembleDebug` verified (`app-debug.apk`); on-device/emulator QA pending.

## Documentation

- [Architecture & Cost Estimates](docs/ARCHITECTURE.md)
- [Phase 1 Speech Test Plan](docs/TEST_PLAN.md)
- [Phase 1 Benchmark Results](docs/PHASE1_RESULTS.md)
- [Phase 3 Hosted SinhaSpeech STT](docs/PHASE3_HOSTED_STT.md)
- [Phase 4 PWA & Mobile Polish](docs/PHASE4_PWA.md)
- [Phase 5 Hands-Free Live Listen](docs/PHASE5_LIVE_LISTEN.md)
- [Android Offline STT (`whisper.cpp` + Model Manifest)](docs/ANDROID_OFFLINE_STT.md)
- [Android Offline Translation (Phrasebook + NLLB/GGUF)](docs/ANDROID_OFFLINE_TRANSLATION.md)
- [Modal SinhaSpeech Service](services/sinhaspeech-modal/README.md)
- [Colab Whisper Benchmark Notebook](bench/colab_sinhaspeech_bench.ipynb)
- [Environment Template](.env.example)

## Quick Start

1. **Install dependencies** (requires Node.js LTS):

   ```bash
   npm install
   ```

2. **Configure environment variables** in `.env.local` (copy `.env.example` → `.env.local`; never commit `.env.local` to git):
   - `GEMINI_API_KEY` (supports comma-separated keys for round-robin rotation + automatic retry)
   - *(Optional)* `SINHASPEECH_API_URL` if running a hosted `SinhaSpeech` Whisper endpoint
   - *(Optional)* `ANTHROPIC_API_KEY` + `LLM_PROVIDER=anthropic` to use Claude instead of Gemini for translation
   - *(Optional)* `APP_ACCESS_CODE` to lock `/api/*` routes on a public deployment

3. **Run the mobile web app locally** (frontend + `/api/*` dev middleware):

   ```bash
   npm run dev
   ```

4. **Typecheck, unit tests, and production build:**

   ```bash
   npm run typecheck
   npm test
   npm run build
   ```

5. **Speech Benchmark CLI (Phase 1):**

   ```bash
   npm run bench:fetch-samples -- --count 15
   npm run bench -- --dry-run
   npm run bench
   ```
