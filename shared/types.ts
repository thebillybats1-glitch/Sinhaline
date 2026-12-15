export type Speaker = "them" | "me";

export type ReplyRegister = "casual" | "polite" | "formal";

export type ReplyTone = "polite" | "casual" | "short";

export type TurnStatus = "transcribing" | "translating" | "ready" | "error";

export type PresetId =
  | "tuktuk"
  | "cafe"
  | "landlord"
  | "shop"
  | "directions";

export interface UtteranceLatencyTelemetry {
  audio_end_ms: number;
  stt_done_ms?: number;
  translate_done_ms?: number;
  stt_latency_ms?: number;
  translate_latency_ms?: number;
  total_e2e_ms?: number;
  stt_engine?: string;
  translation_engine?: string;
}

export interface UserSlangEntry {
  id: string;
  sinhala: string;
  singlish: string;
  variants: string;
  english: string;
  register: ReplyRegister;
  context: string;
  source: "user-slang" | "colombo-slang";
  score?: number;
  updatedAt?: number;
}

export interface Turn {
  id: string;
  speaker: Speaker;
  speakerLabel?: string;
  clipId?: string;
  createdAt: string;
  audioMs?: number;
  sinhalaText: string;
  singlishText?: string;
  englishText: string;
  sttEngine?: string;
  sttConfidence?: number;
  translationEngine?: string;
  latencyTelemetry?: UtteranceLatencyTelemetry;
  fallbackFrom?: string;
  fallbackReason?: string;
  isUncertain?: boolean;
  uncertaintyNote?: string;
  userEdited?: boolean;
  originalSinhalaText?: string;
  register?: ReplyRegister;
  status?: TurnStatus;
  captureMode?: InputMode;
  errorMessage?: string;
}

export interface Conversation {
  id: string;
  title: string;
  startedAt: string;
  updatedAt: string;
  defaultRegister: ReplyRegister;
  turns: Turn[];
  note?: string;
  presetId?: PresetId;
}

export interface SuggestedReply {
  english: string;
  sinhala: string;
  singlish: string;
  tone: ReplyTone;
}

export interface HistoryTurn {
  speaker: Speaker;
  speakerLabel?: string;
  sinhalaText: string;
  englishText: string;
}

export interface HealthResponse {
  ok: true;
  availableEngines: string[];
  defaultEngine: string | null;
  llmProvider: "gemini" | "anthropic" | null;
  llmModel: string | null;
  accessCodeRequired: boolean;
}

export interface TranscribeResponse {
  text: string;
  confidence?: number;
  engine: string;
  latencyMs: number;
  sttDoneMs?: number;
  fallbackFrom?: string;
  fallbackReason?: string;
}

export interface WarmupResponse {
  ok: true;
  warmed: boolean;
  reason?: string;
  latencyMs?: number;
}

export interface TranslateAndSuggestResponse {
  englishText: string;
  isUncertain: boolean;
  uncertaintyNote?: string;
  suggestedReplies: SuggestedReply[];
  translateDoneMs?: number;
}

export interface ToSinhalaResponse {
  sinhalaText: string;
  singlishText: string;
  register: ReplyRegister;
}

export type TextSize = "S" | "M" | "L";

export type VadSensitivity = "quiet" | "balanced" | "noisy";

export type VadBackend = "silero" | "energy";

export type InputMode = "ptt" | "live";

export type ConnectivityMode = "auto" | "online" | "offline";

export type ThemeMode = "system" | "light" | "dark";

export type LiveScenarioId = "cafeteria" | "quiet_1on1" | "lecture";

export type DenoiserMode = "off" | "light" | "on";

export interface LiveScenarioPreset {
  id: LiveScenarioId;
  label: string;
  shortLabel: string;
  description: string;
  denoiserMode: DenoiserMode;
  minSilenceMs: number;
  minSpeechMs: number;
  maxSegmentMs: number;
  preSpeechMs: number;
  maxSpeakers: number;
  clusterThreshold: number;
}

export interface AppSettings {
  sttEngine: string;
  showSinglish: boolean;
  textSize: TextSize;
  accessCode: string;
  defaultRegister: ReplyRegister;
  vadSensitivity: VadSensitivity;
  apiBaseUrl: string;
  connectivityMode: ConnectivityMode;
  themeMode: ThemeMode;
  liveScenario: LiveScenarioId;
}
