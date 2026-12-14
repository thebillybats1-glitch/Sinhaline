# Sinhaline — Sinhala Conversation Translator (v1)

A mobile-first web app (PWA) for **Android (Chromium-based browsers)** that helps an English speaker (such as an international student or tourist in Sri Lanka) follow and participate in spoken Sinhala & Singlish conversations:

1. Hold-to-record spoken Sinhala (or mixed Sinhala–English / "Singlish").
2. View the **Sinhala transcript** + **natural English translation** (with conversation context).
3. Pick from **2–3 short suggested English replies** or write your own.
4. Show or read aloud the reply in **large Sinhala script** (with optional **Singlish** guide).

## Project Status

- **Phase 0 (Complete):** Architecture & Phase 1 speech test plan approved.
- **Phase 1 (Complete):** Speech benchmark CLI (`npm run bench`), Sinhala NFC CER/WER metrics, Colab benchmark notebook, and 15-clip baseline results recorded in [Phase 1 Results](docs/PHASE1_RESULTS.md).
- **Phase 2 (Complete & Deployed):** Mobile-first React + Tailwind frontend (`src/`) + backend serverless API (`api/`, `lib/api/`, `lib/llm/`, `lib/stt/`) with swappable STT (`gemini-flash-audio` default, optional `sinhaspeech-http`, Groq, Azure) and swappable LLM (`gemini` default, optional `anthropic`), deployed and verified live on Vercel.
- **Phase 3 (Complete):** Hosted `SinhaSpeech/whisper-small-sinhala-run12-best` on Modal T4 GPU ([services/sinhaspeech-modal](services/sinhaspeech-modal/README.md)) wired into `SINHASPEECH_API_URL`, with automatic fallback to `gemini-flash-audio`, `/api/warmup` cold-start pre-warming, and `1.2%` CER / `1.88s` warm `p50` benchmark results in [Phase 3 Hosted STT](docs/PHASE3_HOSTED_STT.md).
- **Phase 4 (Complete & Deployed):** Installable Android PWA (`vite-plugin-pwa`, maskable icons, Workbox offline shell with `/api/*` `NetworkOnly`), Sinhaline branding/splash, safe-area insets, 80px haptic hold-to-record, `Gemini fallback` turn badges, 5 conversation scenario presets with starter chips, and optional `si-LK` `speechSynthesis` read-aloud ([Phase 4 PWA & Mobile Polish](docs/PHASE4_PWA.md)).
- **Phase 5 (Complete):** Hands-free **Live Listen** toggle in `src/` with Silero ONNX VAD (`@ricky0123/vad-web`, locally bundled `/vad/*` assets, automatic fallback to adaptive `VadSegmenter`, echo cancellation & TTS suppression) routed to `gemini-flash-audio` (`si-en-live`) while keeping `sinhaspeech-http` as the Hold-to-Record default to save Modal credits ([Phase 5 Live Listen](docs/PHASE5_LIVE_LISTEN.md)).
- **Phase 6 (Complete):** **Capacitor Android Offline Pivot** — Capacitor 9 Android shell (`android/`), CORS-enabled Vercel API routing (`https://sinhaline.vercel.app` default in Capacitor), hybrid online/offline router, swappable `whisper.cpp` NDK STT plugin + `filesDir/models/manifest.json` manager ([Android Offline STT](docs/ANDROID_OFFLINE_STT.md)), and two-layer offline translation (rule-based Sinhala → Singlish + Sri Lanka phrasebook + pluggable NLLB-200 / GGUF model slot in [Android Offline Translation](docs/ANDROID_OFFLINE_TRANSLATION.md)).
- **Phase 7 (In Progress — 7a–7d Complete, 7e Pending Android Build & QA):** End-to-end reliability, offline UX, and Android native hardening:
  - **7a (Request Cancellation):** Composed external `AbortSignal` support across `api-client.ts`, `hybrid-client.ts`, `LiveTurnQueue.dispose()`, `App.tsx`, and `ReplyComposer.tsx` so in-flight STT, translation, reply-generation, and health requests abort cleanly without triggering unintended offline fallbacks.
  - **7b (Conversation & Storage Resilience):** Inline one-tap **Retry** on failed turns retaining `sinhalaText`, `QuotaExceededError` handling in `storage.ts` with progressive oldest-turn pruning and non-blocking user warnings, plus recovery of interrupted turns on reload.
  - **7c (Settings & Offline UX):** Installed-models switcher in `SettingsScreen.tsx` (`setActiveSttModel()` / `setActiveTranslateModel()`) and a quick-access, searchable `PhrasebookDrawer` backed by `offline-phrasebook.ts`.
  - **7d (Android Native Reliability & TTS Bridge):** `AtomicBoolean` download cancellation (`cancelDownload` + UI **Cancel** controls), HTTP `Range` resume with full-file SHA-256 verification, `onTrimMemory` model unloading in `MainActivity.java`, and a Capacitor `SinhalineTtsPlugin` (`si-LK`) fallback bridge with per-invocation stop scoping in `tts.ts` (148 Vitest tests passing).
  - **7e (Android Build & Device QA — Pending):** Capacitor sync (`npm run cap:sync`) complete; Gradle `assembleDebug` APK build (requires JDK 17+ & Android SDK) and on-device/emulator verification pending.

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
