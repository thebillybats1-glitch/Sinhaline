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

export interface Turn {
  id: string;
  speaker: Speaker;
  createdAt: string;
  audioMs?: number;
  sinhalaText: string;
  singlishText?: string;
  englishText: string;
  sttEngine?: string;
  sttConfidence?: number;
  translationEngine?: string;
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
}
