import type {
  DenoiserMode,
  LiveScenarioId,
  LiveScenarioPreset,
  PresetId,
  SuggestedReply
} from "../../shared/types";

export interface ConversationPreset {
  id: PresetId;
  label: string;
  title: string;
  note: string;
  starterReplies: readonly SuggestedReply[];
}

export const CONVERSATION_PRESETS: readonly ConversationPreset[] = [
  {
    id: "tuktuk",
    label: "Tuk-tuk",
    title: "Tuk-tuk ride",
    note: "Taking a tuk-tuk in Sri Lanka: destination, meter fare, price negotiation, and drop-off instructions",
    starterReplies: [
      {
        english: "Can we go by the meter?",
        sinhala: "මීටරේට යන්න පුළුවන්ද?",
        singlish: "meetareta yanna puluwanda?",
        tone: "polite"
      },
      {
        english: "How much to get there?",
        sinhala: "එතනට කීයක් වෙනවද?",
        singlish: "ethanata keeyak wenawada?",
        tone: "polite"
      },
      {
        english: "Please stop right here.",
        sinhala: "කරුණාකරලා මෙතනින් නවත්තන්න.",
        singlish: "karunaakaralaa methanin nawaththanna.",
        tone: "short"
      }
    ]
  },
  {
    id: "cafe",
    label: "Café / Restaurant",
    title: "Café / Restaurant",
    note: "Ordering food or drinks at a café or restaurant in Sri Lanka: menu, spice level, water, and the bill",
    starterReplies: [
      {
        english: "Not too spicy, please.",
        sinhala: "මිරිස් ටිකක් අඩුවෙන් දාන්න පුළුවන්ද?",
        singlish: "miris tikak aduwen daanna puluwanda?",
        tone: "polite"
      },
      {
        english: "Could I get the bill, please?",
        sinhala: "බිල ගේන්න පුළුවන්ද?",
        singlish: "bila genna puluwanda?",
        tone: "polite"
      },
      {
        english: "Can I have one water bottle?",
        sinhala: "වතුර බෝතලයක් දෙන්න පුළුවන්ද?",
        singlish: "wathura bothalayak denna puluwanda?",
        tone: "short"
      }
    ]
  },
  {
    id: "landlord",
    label: "Landlord / Boarding",
    title: "Landlord / Boarding",
    note: "Talking with a Sri Lankan landlord or boarding host about rent, electricity/water bills, keys, or room repairs",
    starterReplies: [
      {
        english: "How much is the monthly rent?",
        sinhala: "මාසෙකට කුලිය කීයද?",
        singlish: "maasekata kuliya keeyada?",
        tone: "polite"
      },
      {
        english: "Are electricity and water included?",
        sinhala: "ලයිට් බිල් වතුර බිල් මේකට ඇතුළත්ද?",
        singlish: "light bill wathura bill mekata athulathda?",
        tone: "polite"
      },
      {
        english: "Could someone check this repair?",
        sinhala: "මේක ටිකක් බලලා හදලා දෙන්න පුළුවන්ද?",
        singlish: "meka tikak balala hadala denna puluwanda?",
        tone: "polite"
      }
    ]
  },
  {
    id: "shop",
    label: "Shop / Market",
    title: "Shop / Market",
    note: "Shopping at a Sri Lankan shop or market: asking prices, quantities, discounts, and cash or card payment",
    starterReplies: [
      {
        english: "How much is this?",
        sinhala: "මේක කීයද?",
        singlish: "meka keeyada?",
        tone: "short"
      },
      {
        english: "Can you reduce the price a little?",
        sinhala: "ගාණ ටිකක් අඩු කරන්න පුළුවන්ද?",
        singlish: "gaana tikak adu karanna puluwanda?",
        tone: "polite"
      },
      {
        english: "Can I pay by card?",
        sinhala: "කාඩ් එකෙන් ගෙවන්න පුළුවන්ද?",
        singlish: "card eken gewanna puluwanda?",
        tone: "polite"
      }
    ]
  },
  {
    id: "directions",
    label: "Directions",
    title: "Directions",
    note: "Asking for walking, bus, or train directions, nearby landmarks, and travel time in Sri Lanka",
    starterReplies: [
      {
        english: "Which way is the main road?",
        sinhala: "ප්‍රධාන පාරට යන්නේ මොන පැත්තෙන්ද?",
        singlish: "pradhaana paarata yanne mona paththenda?",
        tone: "polite"
      },
      {
        english: "Is it far from here?",
        sinhala: "මෙතන ඉඳන් ගොඩක් දුරද?",
        singlish: "methana indan godak durada?",
        tone: "short"
      },
      {
        english: "Does this bus go to Fort?",
        sinhala: "මේ බස් එක කොටුවට යනවද?",
        singlish: "me bus eka kotuwata yanawada?",
        tone: "polite"
      }
    ]
  }
];

export function getPresetById(id?: PresetId): ConversationPreset | undefined {
  if (!id) return undefined;
  return CONVERSATION_PRESETS.find((preset) => preset.id === id);
}

export const DEFAULT_LIVE_SCENARIO: LiveScenarioId = "cafeteria";

export const LIVE_SCENARIO_PRESETS: readonly LiveScenarioPreset[] = [
  {
    id: "cafeteria",
    label: "Cafeteria / Group",
    shortLabel: "Cafeteria",
    description:
      "DeepFilterNet3 on, fast 300 ms turn cutoffs, and online clustering for up to 6 speakers in noisy rooms.",
    denoiserMode: "on",
    minSilenceMs: 300,
    minSpeechMs: 320,
    maxSegmentMs: 12_000,
    preSpeechMs: 400,
    maxSpeakers: 6,
    clusterThreshold: 0.6
  },
  {
    id: "quiet_1on1",
    label: "Quiet 1-on-1",
    shortLabel: "1-on-1",
    description:
      "Denoiser off for natural fidelity, 700 ms pause tolerance, and 2-speaker clustering.",
    denoiserMode: "off",
    minSilenceMs: 700,
    minSpeechMs: 350,
    maxSegmentMs: 15_000,
    preSpeechMs: 400,
    maxSpeakers: 2,
    clusterThreshold: 0.55
  },
  {
    id: "lecture",
    label: "Lecture / Monologue",
    shortLabel: "Lecture",
    description:
      "Light denoising, 900 ms pause tolerance for longer sentences, and single-speaker tracking.",
    denoiserMode: "light",
    minSilenceMs: 900,
    minSpeechMs: 400,
    maxSegmentMs: 15_000,
    preSpeechMs: 400,
    maxSpeakers: 1,
    clusterThreshold: 0.5
  }
];

export function isLiveScenarioId(value: unknown): value is LiveScenarioId {
  return value === "cafeteria" || value === "quiet_1on1" || value === "lecture";
}

export function getLiveScenarioPreset(id?: string): LiveScenarioPreset {
  if (id) {
    const match = LIVE_SCENARIO_PRESETS.find((preset) => preset.id === id);
    if (match) return match;
  }
  return LIVE_SCENARIO_PRESETS[0]!;
}

export interface NativeScenarioSyncOptions {
  scenario: LiveScenarioId;
  denoiserMode: DenoiserMode;
  minSilenceMs: number;
  maxSpeakers: number;
  clusterThreshold: number;
}

export function toNativeScenarioOptions(id?: string): NativeScenarioSyncOptions {
  const preset = getLiveScenarioPreset(id);
  return {
    scenario: preset.id,
    denoiserMode: preset.denoiserMode,
    minSilenceMs: preset.minSilenceMs,
    maxSpeakers: preset.maxSpeakers,
    clusterThreshold: preset.clusterThreshold
  };
}
