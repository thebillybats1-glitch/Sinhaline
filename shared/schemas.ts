import { z } from "zod";

export const SpeakerSchema = z.enum(["them", "me"]);

export const ReplyRegisterSchema = z.enum(["casual", "polite", "formal"]);

export const ReplyToneSchema = z.enum(["polite", "casual", "short"]);

export const HistoryTurnSchema = z.object({
  speaker: SpeakerSchema,
  speakerLabel: z.string().max(80).optional(),
  sinhalaText: z.string().max(2000),
  englishText: z.string().max(2000)
});

export const SuggestedReplySchema = z.object({
  english: z.string().trim().min(1),
  sinhala: z.string().trim().min(1),
  singlish: z.string().trim().min(1),
  tone: ReplyToneSchema
});

export const HealthResponseSchema = z.object({
  ok: z.literal(true),
  availableEngines: z.array(z.string()),
  defaultEngine: z.string().nullable(),
  llmProvider: z.enum(["gemini", "anthropic"]).nullable(),
  llmModel: z.string().nullable(),
  accessCodeRequired: z.boolean()
});

export const TranscribeResponseSchema = z.object({
  text: z.string(),
  confidence: z.number().min(0).max(1).optional(),
  engine: z.string().min(1),
  latencyMs: z.number().nonnegative(),
  sttDoneMs: z.number().nonnegative().optional(),
  fallbackFrom: z.string().optional(),
  fallbackReason: z.string().optional()
});

export const TranslateAndSuggestRequestSchema = z.object({
  sinhalaText: z.string().trim().min(1, "Sinhala transcript cannot be empty").max(4000),
  history: z.array(HistoryTurnSchema).max(12).default([]),
  conversationNote: z.string().trim().max(300).optional()
});

export const TranslateAndSuggestResponseSchema = z.object({
  englishText: z.string().trim().min(1),
  isUncertain: z.boolean().default(false),
  uncertaintyNote: z.string().trim().optional(),
  suggestedReplies: z.array(SuggestedReplySchema).min(2).max(3),
  translateDoneMs: z.number().nonnegative().optional()
});

export const ToSinhalaRequestSchema = z.object({
  englishText: z.string().trim().min(1, "Reply text cannot be empty").max(1500),
  register: ReplyRegisterSchema.default("polite"),
  history: z.array(HistoryTurnSchema).max(12).default([]),
  conversationNote: z.string().trim().max(300).optional()
});

export const ToSinhalaResponseSchema = z.object({
  sinhalaText: z.string().trim().min(1),
  singlishText: z.string().trim().min(1),
  register: ReplyRegisterSchema
});
