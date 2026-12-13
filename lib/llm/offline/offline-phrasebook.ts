import type {
  PresetId,
  ReplyRegister,
  SuggestedReply
} from "../../../shared/types.js";
import { transliterateSinhalaToSinglish } from "./sinhala-transliterate.js";

export type PhraseCategory = PresetId | "general" | "numbers" | "emergency";

export interface OfflinePhraseEntry {
  id: string;
  category: PhraseCategory;
  sinhala: string;
  singlish: string;
  english: string;
  register?: ReplyRegister;
  sinhalaAliases?: readonly string[];
  englishAliases?: readonly string[];
}

export interface OfflineGlossaryTerm {
  sinhala: string;
  english: string;
  category?: PhraseCategory;
}

/**
 * Curated Sri Lankan conversational phrasebook covering all 5 Sinhaline presets
 * (tuk-tuk, cafe, landlord, shop, directions) plus everyday greetings, numbers,
 * and emergency phrases for immediate zero-model offline use.
 */
export const OFFLINE_PHRASEBOOK: readonly OfflinePhraseEntry[] = [
  // --- Tuk-tuk & Transport ---
  {
    id: "tt_meter",
    category: "tuktuk",
    sinhala: "මීටරේට යන්න පුළුවන්ද?",
    singlish: "meetareta yanna puluwanda?",
    english: "Can we go by the meter?",
    register: "polite",
    sinhalaAliases: ["මීටර් දාන්න පුළුවන්ද", "මීටරේ දාන්න"],
    englishAliases: ["use the meter", "turn on the meter", "meter please"]
  },
  {
    id: "tt_how_much_there",
    category: "tuktuk",
    sinhala: "එතනට කීයක් වෙනවද?",
    singlish: "ethanata keeyak wenawada?",
    english: "How much to get there?",
    register: "polite",
    sinhalaAliases: ["එතනට කීයද", "යන්න කීයක් වෙනවද", "කීයක් වෙනවද"],
    englishAliases: ["how much is the ride", "how much to go there", "fare"]
  },
  {
    id: "tt_stop_here",
    category: "tuktuk",
    sinhala: "කරුණාකරලා මෙතනින් නවත්තන්න.",
    singlish: "karunaakaralaa methanin nawaththanna.",
    english: "Please stop right here.",
    register: "polite",
    sinhalaAliases: ["මෙතනින් නවත්තන්න", "මෙතන නවත්තන්න", "නවත්තන්න"],
    englishAliases: ["stop here", "please stop", "drop me here"]
  },
  {
    id: "tt_where_going",
    category: "tuktuk",
    sinhala: "කොහෙද යන්නේ?",
    singlish: "koheda yanne?",
    english: "Where are you going?",
    sinhalaAliases: ["කොහාටද යන්නේ", "කොහෙටද යන්නේ"]
  },
  {
    id: "tt_turn_left",
    category: "tuktuk",
    sinhala: "වමට හරවන්න.",
    singlish: "wamata harawanna.",
    english: "Turn left.",
    register: "casual",
    englishAliases: ["go left", "left turn"]
  },
  {
    id: "tt_turn_right",
    category: "tuktuk",
    sinhala: "දකුණට හරවන්න.",
    singlish: "dakunata harawanna.",
    english: "Turn right.",
    register: "casual",
    englishAliases: ["go right", "right turn"]
  },
  {
    id: "tt_go_straight",
    category: "tuktuk",
    sinhala: "කෙළින්ම යන්න.",
    singlish: "kelinma yanna.",
    english: "Go straight ahead.",
    register: "casual",
    sinhalaAliases: ["කෙලින්ම යන්න"],
    englishAliases: ["straight ahead", "go straight"]
  },
  {
    id: "tt_stop_ahead",
    category: "tuktuk",
    sinhala: "පොඩ්ඩක් ඉස්සරහින් නවත්තන්න.",
    singlish: "poddak issarahin nawaththanna.",
    english: "Please stop a little further ahead.",
    register: "polite",
    englishAliases: ["stop ahead", "stop a bit ahead"]
  },

  // --- Cafe & Restaurant ---
  {
    id: "cafe_less_spicy",
    category: "cafe",
    sinhala: "මිරිස් ටිකක් අඩුවෙන් දාන්න පුළුවන්ද?",
    singlish: "miris tikak aduwen daanna puluwanda?",
    english: "Not too spicy, please.",
    register: "polite",
    sinhalaAliases: ["මිරිස් අඩුවෙන්", "සැර අඩුවෙන්"],
    englishAliases: ["less spicy", "not spicy", "mild please"]
  },
  {
    id: "cafe_bill",
    category: "cafe",
    sinhala: "බිල ගේන්න පුළුවන්ද?",
    singlish: "bila genna puluwanda?",
    english: "Could I get the bill, please?",
    register: "polite",
    sinhalaAliases: ["බිල දෙන්න", "බිල් එක දෙන්න"],
    englishAliases: ["bill please", "check please", "can i have the bill"]
  },
  {
    id: "cafe_water",
    category: "cafe",
    sinhala: "වතුර බෝතලයක් දෙන්න පුළුවන්ද?",
    singlish: "wathura bothalayak denna puluwanda?",
    english: "Can I have one water bottle?",
    register: "polite",
    sinhalaAliases: ["වතුර එකක් දෙන්න", "වතුර බෝතලයක්"],
    englishAliases: ["water bottle", "water please", "one water"]
  },
  {
    id: "cafe_what_eat",
    category: "cafe",
    sinhala: "මොනවද ඕනේ?",
    singlish: "monawada one?",
    english: "What would you like?",
    sinhalaAliases: ["මොනවද කන්නේ", "මොනවද බොන්නේ"]
  },
  {
    id: "cafe_delicious",
    category: "cafe",
    sinhala: "හරිම රසයි.",
    singlish: "harima rasayi.",
    english: "It is very delicious.",
    register: "polite",
    sinhalaAliases: ["ගොඩක් රසයි", "රසයි"],
    englishAliases: ["delicious", "very tasty", "tasty"]
  },
  {
    id: "cafe_no_meat",
    category: "cafe",
    sinhala: "මස් මාළු නැතුව තියෙනවද?",
    singlish: "mas maalu nathuwa thiyenawada?",
    english: "Do you have vegetarian food (without meat or fish)?",
    register: "polite",
    englishAliases: ["vegetarian", "no meat", "without meat"]
  },

  // --- Landlord & Boarding ---
  {
    id: "ll_rent",
    category: "landlord",
    sinhala: "මාසෙකට කුලිය කීයද?",
    singlish: "maasekata kuliya keeyada?",
    english: "How much is the monthly rent?",
    register: "polite",
    sinhalaAliases: ["කුලිය කීයද"],
    englishAliases: ["monthly rent", "how much is rent"]
  },
  {
    id: "ll_bills",
    category: "landlord",
    sinhala: "ලයිට් බිල් වතුර බිල් මේකට ඇතුළත්ද?",
    singlish: "light bill wathura bill mekata athulathda?",
    english: "Are electricity and water included?",
    register: "polite",
    englishAliases: ["utilities included", "electricity and water"]
  },
  {
    id: "ll_repair",
    category: "landlord",
    sinhala: "මේක ටිකක් බලලා හදලා දෙන්න පුළුවන්ද?",
    singlish: "meka tikak balala hadala denna puluwanda?",
    english: "Could someone check this repair?",
    register: "polite",
    englishAliases: ["fix this", "check this repair", "needs repair"]
  },

  // --- Shop & Market ---
  {
    id: "shop_how_much",
    category: "shop",
    sinhala: "මේක කීයද?",
    singlish: "meka keeyada?",
    english: "How much is this?",
    register: "casual",
    sinhalaAliases: ["කීයද", "මේකේ ගාණ කීයද", "ගාණ කීයද"],
    englishAliases: ["how much", "what is the price", "price"]
  },
  {
    id: "shop_discount",
    category: "shop",
    sinhala: "ගාණ ටිකක් අඩු කරන්න පුළුවන්ද?",
    singlish: "gaana tikak adu karanna puluwanda?",
    english: "Can you reduce the price a little?",
    register: "polite",
    sinhalaAliases: ["ටිකක් අඩු කරන්න පුළුවන්ද", "අඩු කරන්න බැරිද"],
    englishAliases: ["reduce the price", "discount", "lower the price", "too expensive"]
  },
  {
    id: "shop_card",
    category: "shop",
    sinhala: "කාඩ් එකෙන් ගෙවන්න පුළුවන්ද?",
    singlish: "card eken gewanna puluwanda?",
    english: "Can I pay by card?",
    register: "polite",
    sinhalaAliases: ["කාඩ් පුළුවන්ද"],
    englishAliases: ["pay by card", "accept card", "credit card"]
  },
  {
    id: "shop_change",
    category: "shop",
    sinhala: "මාරු සල්ලි තියෙනවද?",
    singlish: "maaru salli thiyenawada?",
    english: "Do you have small change?",
    register: "polite",
    sinhalaAliases: ["මාරු තියෙනවද"],
    englishAliases: ["small change", "do you have change"]
  },
  {
    id: "shop_bag",
    category: "shop",
    sinhala: "බෑග් එකක් එපා.",
    singlish: "bag ekak epaa.",
    english: "No bag needed, thanks.",
    register: "casual",
    englishAliases: ["no bag", "don't need a bag"]
  },

  // --- Directions ---
  {
    id: "dir_main_road",
    category: "directions",
    sinhala: "ප්‍රධාන පාරට යන්නේ මොන පැත්තෙන්ද?",
    singlish: "pradhaana paarata yanne mona paththenda?",
    english: "Which way is the main road?",
    register: "polite",
    englishAliases: ["main road", "where is the main road"]
  },
  {
    id: "dir_is_far",
    category: "directions",
    sinhala: "මෙතන ඉඳන් ගොඩක් දුරද?",
    singlish: "methana indan godak durada?",
    english: "Is it far from here?",
    register: "casual",
    sinhalaAliases: ["ගොඩක් දුරද", "දුරද"],
    englishAliases: ["is it far", "how far"]
  },
  {
    id: "dir_fort_bus",
    category: "directions",
    sinhala: "මේ බස් එක කොටුවට යනවද?",
    singlish: "me bus eka kotuwata yanawada?",
    english: "Does this bus go to Fort?",
    register: "polite",
    englishAliases: ["bus to fort", "does this bus go"]
  },
  {
    id: "dir_nearby",
    category: "directions",
    sinhala: "ළඟයි.",
    singlish: "langayi.",
    english: "It is nearby.",
    sinhalaAliases: ["ගොඩක් ළඟයි", "මෙතනමයි"]
  },

  // --- General / Everyday ---
  {
    id: "gen_hello",
    category: "general",
    sinhala: "ආයුබෝවන්.",
    singlish: "aayubowan.",
    english: "Hello / May you live long.",
    register: "formal",
    englishAliases: ["hello", "hi", "greetings"]
  },
  {
    id: "gen_how_are_you",
    category: "general",
    sinhala: "කොහොමද?",
    singlish: "kohomada?",
    english: "How are you?",
    register: "casual",
    sinhalaAliases: ["කොහොමද සැප දුක්", "හොඳින්ද"],
    englishAliases: ["how are you", "how is it going"]
  },
  {
    id: "gen_good",
    category: "general",
    sinhala: "හොඳයි.",
    singlish: "hondayi.",
    english: "Good / I am fine.",
    register: "polite",
    sinhalaAliases: ["හොඳින් ඉන්නවා"],
    englishAliases: ["i am good", "i am fine", "good"]
  },
  {
    id: "gen_yes_ok",
    category: "general",
    sinhala: "ඔව්, හරි.",
    singlish: "ow, hari.",
    english: "Yes, okay.",
    register: "casual",
    sinhalaAliases: ["හරි", "ඔව්", "ඔව් හරි", "හරි හරි"],
    englishAliases: ["yes", "okay", "ok", "sure", "alright"]
  },
  {
    id: "gen_no",
    category: "general",
    sinhala: "නෑ, එපා.",
    singlish: "nae, epaa.",
    english: "No, thank you / Not needed.",
    register: "casual",
    sinhalaAliases: ["නෑ", "නැහැ", "එපා"],
    englishAliases: ["no", "no thanks", "no thank you"]
  },
  {
    id: "gen_thanks",
    category: "general",
    sinhala: "බොහොම ස්තූතියි.",
    singlish: "bohoma sthuthiyi.",
    english: "Thank you very much.",
    register: "polite",
    sinhalaAliases: ["ස්තූතියි", "ගොඩක් ස්තූතියි"],
    englishAliases: ["thank you", "thanks", "thanks a lot"]
  },
  {
    id: "gen_sorry",
    category: "general",
    sinhala: "සමාවෙන්න.",
    singlish: "samaawenna.",
    english: "Excuse me / Sorry.",
    register: "polite",
    englishAliases: ["sorry", "excuse me", "pardon me"]
  },
  {
    id: "gen_wait",
    category: "general",
    sinhala: "පොඩ්ඩක් ඉන්න.",
    singlish: "poddak inna.",
    english: "Please wait a moment.",
    register: "polite",
    sinhalaAliases: ["ටිකක් ඉන්න"],
    englishAliases: ["wait a moment", "please wait", "one moment", "hold on"]
  },
  {
    id: "gen_slowly",
    category: "general",
    sinhala: "ටිකක් හිමින් කියන්න පුළුවන්ද?",
    singlish: "tikak himin kiyanna puluwanda?",
    english: "Could you speak a little more slowly?",
    register: "polite",
    sinhalaAliases: ["හිමින් කියන්න"],
    englishAliases: ["speak slowly", "more slowly", "repeat slowly"]
  },
  {
    id: "gen_didnt_understand",
    category: "general",
    sinhala: "මට තේරුණේ නෑ.",
    singlish: "mata therune nae.",
    english: "I didn't understand.",
    register: "polite",
    sinhalaAliases: ["තේරුණේ නෑ", "තේරෙන්නේ නෑ"],
    englishAliases: ["i don't understand", "didn't understand"]
  },
  {
    id: "gen_english",
    category: "general",
    sinhala: "ඉංග්‍රීසි පුළුවන්ද?",
    singlish: "ingreesi puluwanda?",
    english: "Do you speak English?",
    register: "polite",
    englishAliases: ["speak english", "do you speak english"]
  },

  // --- Emergency ---
  {
    id: "emg_help",
    category: "emergency",
    sinhala: "කරුණාකරලා උදව් කරන්න.",
    singlish: "karunaakaralaa udaw karanna.",
    english: "Please help me.",
    register: "polite",
    sinhalaAliases: ["උදව් කරන්න"],
    englishAliases: ["help", "help me", "please help"]
  },
  {
    id: "emg_hospital",
    category: "emergency",
    sinhala: "ළඟම රෝහල කොහෙද?",
    singlish: "langama rohohala koheda?",
    english: "Where is the nearest hospital?",
    register: "polite",
    englishAliases: ["nearest hospital", "hospital"]
  }
];

/**
 * High-frequency Sinhala words & numbers used to annotate unseen sentences
 * when running completely offline without a local neural translation model.
 */
export const OFFLINE_GLOSSARY: readonly OfflineGlossaryTerm[] = [
  // Numbers & Money
  { sinhala: "රුපියල්", english: "rupees", category: "numbers" },
  { sinhala: "පනහ", english: "50", category: "numbers" },
  { sinhala: "පනහයි", english: "50", category: "numbers" },
  { sinhala: "සීය", english: "100", category: "numbers" },
  { sinhala: "සීයයි", english: "100", category: "numbers" },
  { sinhala: "දෙසීය", english: "200", category: "numbers" },
  { sinhala: "දෙසීයයි", english: "200", category: "numbers" },
  { sinhala: "තුන්සීය", english: "300", category: "numbers" },
  { sinhala: "තුන්සීයයි", english: "300", category: "numbers" },
  { sinhala: "හාරසීය", english: "400", category: "numbers" },
  { sinhala: "හාරසීයයි", english: "400", category: "numbers" },
  { sinhala: "පන්සීය", english: "500", category: "numbers" },
  { sinhala: "පන්සීයයි", english: "500", category: "numbers" },
  { sinhala: "හයසීය", english: "600", category: "numbers" },
  { sinhala: "හත්සීය", english: "700", category: "numbers" },
  { sinhala: "අටසීය", english: "800", category: "numbers" },
  { sinhala: "නවසීය", english: "900", category: "numbers" },
  { sinhala: "දාහ", english: "1,000", category: "numbers" },
  { sinhala: "දාහයි", english: "1,000", category: "numbers" },
  { sinhala: "එක්දාස්", english: "1,000+", category: "numbers" },
  { sinhala: "දෙදාහ", english: "2,000", category: "numbers" },
  { sinhala: "දෙදාහයි", english: "2,000", category: "numbers" },
  { sinhala: "තුන්දාහ", english: "3,000", category: "numbers" },
  { sinhala: "පන්දාහ", english: "5,000", category: "numbers" },
  { sinhala: "කීයද", english: "how much", category: "shop" },
  { sinhala: "කීයක්", english: "how much", category: "shop" },
  { sinhala: "ගාණ", english: "price/amount", category: "shop" },
  { sinhala: "වැඩියි", english: "too much", category: "shop" },
  { sinhala: "අඩු", english: "less/lower", category: "shop" },
  { sinhala: "සල්ලි", english: "money", category: "shop" },
  // Transport & Directions
  { sinhala: "මීටර්", english: "meter", category: "tuktuk" },
  { sinhala: "මීටරේ", english: "meter", category: "tuktuk" },
  { sinhala: "මීටරේට", english: "by meter", category: "tuktuk" },
  { sinhala: "නවත්තන්න", english: "stop", category: "tuktuk" },
  { sinhala: "වමට", english: "to the left", category: "directions" },
  { sinhala: "දකුණට", english: "to the right", category: "directions" },
  { sinhala: "කෙළින්ම", english: "straight", category: "directions" },
  { sinhala: "පාර", english: "road", category: "directions" },
  { sinhala: "දුර", english: "far", category: "directions" },
  { sinhala: "දුරද", english: "is it far", category: "directions" },
  { sinhala: "ළඟ", english: "near", category: "directions" },
  { sinhala: "ළඟයි", english: "nearby", category: "directions" },
  { sinhala: "කොටුව", english: "Colombo Fort", category: "directions" },
  { sinhala: "කොටුවට", english: "to Fort", category: "directions" },
  { sinhala: "බස්", english: "bus", category: "directions" },
  { sinhala: "කෝච්චිය", english: "train", category: "directions" },
  { sinhala: "යන්න", english: "go", category: "tuktuk" },
  { sinhala: "යනවා", english: "going", category: "tuktuk" },
  { sinhala: "යමු", english: "let's go", category: "tuktuk" },
  // Food & Cafe
  { sinhala: "වතුර", english: "water", category: "cafe" },
  { sinhala: "මිරිස්", english: "chili/spicy", category: "cafe" },
  { sinhala: "බිල", english: "bill", category: "cafe" },
  { sinhala: "බත්", english: "rice", category: "cafe" },
  { sinhala: "තේ", english: "tea", category: "cafe" },
  { sinhala: "කෝපි", english: "coffee", category: "cafe" },
  { sinhala: "රසයි", english: "delicious", category: "cafe" },
  // Landlord
  { sinhala: "කුලිය", english: "rent", category: "landlord" },
  { sinhala: "කාමරේ", english: "room", category: "landlord" },
  { sinhala: "යතුර", english: "key", category: "landlord" },
  // General
  { sinhala: "පුළුවන්", english: "can / possible", category: "general" },
  { sinhala: "පුළුවන්ද", english: "is it possible?", category: "general" },
  { sinhala: "බෑ", english: "cannot", category: "general" },
  { sinhala: "ඔව්", english: "yes", category: "general" },
  { sinhala: "නෑ", english: "no", category: "general" },
  { sinhala: "හරි", english: "okay", category: "general" },
  { sinhala: "එපා", english: "don't want", category: "general" },
  { sinhala: "ඕනේ", english: "want/need", category: "general" },
  { sinhala: "දැන්", english: "now", category: "general" },
  { sinhala: "හෙට", english: "tomorrow", category: "general" },
  { sinhala: "අද", english: "today", category: "general" },
  { sinhala: "කොහෙද", english: "where", category: "directions" }
];

const CATEGORY_REPLIES: Record<PhraseCategory, readonly SuggestedReply[]> = {
  tuktuk: [
    {
      english: "Okay, let's go.",
      sinhala: "හරි, යමු.",
      singlish: "hari, yamu.",
      tone: "casual"
    },
    {
      english: "Can we go by the meter?",
      sinhala: "මීටරේට යන්න පුළුවන්ද?",
      singlish: "meetareta yanna puluwanda?",
      tone: "polite"
    },
    {
      english: "Please stop right here.",
      sinhala: "කරුණාකරලා මෙතනින් නවත්තන්න.",
      singlish: "karunaakaralaa methanin nawaththanna.",
      tone: "short"
    }
  ],
  cafe: [
    {
      english: "Not too spicy, please.",
      sinhala: "මිරිස් ටිකක් අඩුවෙන් දාන්න පුළුවන්ද?",
      singlish: "miris tikak aduwen daanna puluwanda?",
      tone: "polite"
    },
    {
      english: "Can I have one water bottle?",
      sinhala: "වතුර බෝතලයක් දෙන්න පුළුවන්ද?",
      singlish: "wathura bothalayak denna puluwanda?",
      tone: "short"
    },
    {
      english: "Could I get the bill, please?",
      sinhala: "බිල ගේන්න පුළුවන්ද?",
      singlish: "bila genna puluwanda?",
      tone: "polite"
    }
  ],
  shop: [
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
    },
    {
      english: "Okay, thank you.",
      sinhala: "හරි, බොහොම ස්තූතියි.",
      singlish: "hari, bohoma sthuthiyi.",
      tone: "short"
    }
  ],
  landlord: [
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
    },
    {
      english: "Okay, thank you.",
      sinhala: "හරි, බොහොම ස්තූතියි.",
      singlish: "hari, bohoma sthuthiyi.",
      tone: "short"
    }
  ],
  directions: [
    {
      english: "Is it far from here?",
      sinhala: "මෙතන ඉඳන් ගොඩක් දුරද?",
      singlish: "methana indan godak durada?",
      tone: "short"
    },
    {
      english: "Which way is the main road?",
      sinhala: "ප්‍රධාන පාරට යන්නේ මොන පැත්තෙන්ද?",
      singlish: "pradhaana paarata yanne mona paththenda?",
      tone: "polite"
    },
    {
      english: "Thank you very much.",
      sinhala: "බොහොම ස්තූතියි.",
      singlish: "bohoma sthuthiyi.",
      tone: "polite"
    }
  ],
  numbers: [
    {
      english: "Okay, that works.",
      sinhala: "හරි, කමක් නෑ.",
      singlish: "hari, kamak nae.",
      tone: "casual"
    },
    {
      english: "Can you reduce the price a little?",
      sinhala: "ගාණ ටිකක් අඩු කරන්න පුළුවන්ද?",
      singlish: "gaana tikak adu karanna puluwanda?",
      tone: "polite"
    },
    {
      english: "Do you have small change?",
      sinhala: "මාරු සල්ලි තියෙනවද?",
      singlish: "maaru salli thiyenawada?",
      tone: "polite"
    }
  ],
  emergency: [
    {
      english: "Please help me.",
      sinhala: "කරුණාකරලා උදව් කරන්න.",
      singlish: "karunaakaralaa udaw karanna.",
      tone: "polite"
    },
    {
      english: "Where is the nearest hospital?",
      sinhala: "ළඟම රෝහල කොහෙද?",
      singlish: "langama rohohala koheda?",
      tone: "short"
    }
  ],
  general: [
    {
      english: "Okay, thank you.",
      sinhala: "හරි, බොහොම ස්තූතියි.",
      singlish: "hari, bohoma sthuthiyi.",
      tone: "polite"
    },
    {
      english: "Could you speak a little more slowly?",
      sinhala: "ටිකක් හිමින් කියන්න පුළුවන්ද?",
      singlish: "tikak himin kiyanna puluwanda?",
      tone: "polite"
    },
    {
      english: "Please wait a moment.",
      sinhala: "පොඩ්ඩක් ඉන්න.",
      singlish: "poddak inna.",
      tone: "short"
    }
  ]
};

export function normalizeLookupText(text: string): string {
  return text
    .normalize("NFC")
    .replace(/\[(SI|EN)\]/gi, " ")
    .toLowerCase()
    .replace(/[.,!?;:'"()[\]{}\-–—…/\\|_*]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function tokenize(norm: string): string[] {
  return norm ? norm.split(" ").filter(Boolean) : [];
}

function tokenOverlapScore(
  a: readonly string[],
  b: readonly string[],
  setB?: ReadonlySet<string>
): number {
  if (a.length === 0 || b.length === 0) return 0;
  const lookup = setB ?? new Set(b);
  let shared = 0;
  for (const tok of a) {
    if (lookup.has(tok)) shared++;
  }
  return (2 * shared) / (a.length + b.length);
}

interface IndexedCandidate {
  norm: string;
  tokens: readonly string[];
  tokenSet: ReadonlySet<string>;
}

interface IndexedPhraseEntry {
  entry: OfflinePhraseEntry;
  sinhalaCandidates: readonly IndexedCandidate[];
  singlishCandidate: IndexedCandidate | null;
  englishCandidates: readonly IndexedCandidate[];
}

interface IndexedGlossaryTerm {
  term: OfflineGlossaryTerm;
  normSinhala: string;
}

function indexCandidate(raw: string): IndexedCandidate | null {
  const norm = normalizeLookupText(raw);
  if (!norm) return null;
  const tokens = tokenize(norm);
  return { norm, tokens, tokenSet: new Set(tokens) };
}

const INDEXED_PHRASEBOOK: readonly IndexedPhraseEntry[] = OFFLINE_PHRASEBOOK.map((entry) => ({
  entry,
  sinhalaCandidates: [entry.sinhala, ...(entry.sinhalaAliases ?? [])]
    .map(indexCandidate)
    .filter((c): c is IndexedCandidate => c !== null),
  singlishCandidate: indexCandidate(entry.singlish),
  englishCandidates: [entry.english, ...(entry.englishAliases ?? [])]
    .map(indexCandidate)
    .filter((c): c is IndexedCandidate => c !== null)
}));

const INDEXED_GLOSSARY: readonly IndexedGlossaryTerm[] = OFFLINE_GLOSSARY.map((term) => ({
  term,
  normSinhala: normalizeLookupText(term.sinhala)
}));

function scoreIndexedCandidate(
  queryNorm: string,
  queryTokens: readonly string[],
  cand: IndexedCandidate
): number {
  let score = tokenOverlapScore(queryTokens, cand.tokens, cand.tokenSet);

  // Substring containment boost for short clear phrases inside longer speech
  if (
    cand.norm.length >= 4 &&
    (queryNorm.includes(cand.norm) || cand.norm.includes(queryNorm))
  ) {
    const lenRatio =
      Math.min(queryNorm.length, cand.norm.length) /
      Math.max(queryNorm.length, cand.norm.length);
    score = Math.max(score, 0.55 + lenRatio * 0.4);
  }

  return score;
}

export interface PhraseMatchResult {
  entry: OfflinePhraseEntry;
  score: number;
  exact: boolean;
}

export function matchSinhalaPhrase(input: string): PhraseMatchResult | null {
  const normInput = normalizeLookupText(input);
  if (!normInput) return null;
  const inputTokens = tokenize(normInput);
  const inputSinglish = normalizeLookupText(transliterateSinhalaToSinglish(normInput));
  const inputSinglishTokens = tokenize(inputSinglish);

  let best: PhraseMatchResult | null = null;

  for (const indexed of INDEXED_PHRASEBOOK) {
    for (const cand of indexed.sinhalaCandidates) {
      if (normInput === cand.norm) {
        return { entry: indexed.entry, score: 1, exact: true };
      }

      const score = scoreIndexedCandidate(normInput, inputTokens, cand);
      if (score >= 0.68 && (!best || score > best.score)) {
        best = { entry: indexed.entry, score, exact: false };
      }
    }

    if (indexed.singlishCandidate) {
      const cand = indexed.singlishCandidate;
      if (normInput === cand.norm || (inputSinglish && inputSinglish === cand.norm)) {
        return { entry: indexed.entry, score: 1, exact: true };
      }

      const singlishQuery = inputSinglish || normInput;
      const singlishQueryTokens = inputSinglish ? inputSinglishTokens : inputTokens;
      const score = scoreIndexedCandidate(singlishQuery, singlishQueryTokens, cand);
      if (score >= 0.68 && (!best || score > best.score)) {
        best = { entry: indexed.entry, score, exact: false };
      }
    }
  }

  return best;
}

export function matchEnglishPhrase(input: string): PhraseMatchResult | null {
  const normInput = normalizeLookupText(input);
  if (!normInput) return null;
  const inputTokens = tokenize(normInput);

  let best: PhraseMatchResult | null = null;

  for (const indexed of INDEXED_PHRASEBOOK) {
    for (const cand of indexed.englishCandidates) {
      if (normInput === cand.norm) {
        return { entry: indexed.entry, score: 1, exact: true };
      }

      const score = scoreIndexedCandidate(normInput, inputTokens, cand);
      if (score >= 0.6 && (!best || score > best.score)) {
        best = { entry: indexed.entry, score, exact: false };
      }
    }
  }

  return best;
}

export function extractGlossaryHints(input: string): {
  matches: OfflineGlossaryTerm[];
  inferredCategory: PhraseCategory | null;
} {
  const norm = normalizeLookupText(input);
  if (!norm) return { matches: [], inferredCategory: null };
  const tokens = new Set(tokenize(norm));
  const found: OfflineGlossaryTerm[] = [];
  const seenEnglish = new Set<string>();
  const categoryCounts = new Map<PhraseCategory, number>();

  for (const { term, normSinhala } of INDEXED_GLOSSARY) {
    if (tokens.has(normSinhala) || (normSinhala.length >= 4 && norm.includes(normSinhala))) {
      if (!seenEnglish.has(term.english)) {
        seenEnglish.add(term.english);
        found.push(term);
        if (term.category) {
          categoryCounts.set(
            term.category,
            (categoryCounts.get(term.category) ?? 0) + 1
          );
        }
      }
    }
  }

  let inferredCategory: PhraseCategory | null = null;
  let maxCount = 0;
  for (const [cat, count] of categoryCounts.entries()) {
    if (count > maxCount) {
      maxCount = count;
      inferredCategory = cat;
    }
  }

  return { matches: found, inferredCategory };
}

export function inferCategoryFromNote(note?: string): PhraseCategory | null {
  if (!note) return null;
  const lower = note.toLowerCase();
  if (/tuk|meter|ride|fare|driver/.test(lower)) return "tuktuk";
  if (/caf|restaurant|food|spicy|bill|water|menu/.test(lower)) return "cafe";
  if (/landlord|board|rent|electricity|repair|room/.test(lower)) return "landlord";
  if (/shop|market|price|discount|card/.test(lower)) return "shop";
  if (/direction|road|bus|train|fort|walk/.test(lower)) return "directions";
  return null;
}

export function getOfflineSuggestedReplies(
  category?: PhraseCategory | null,
  conversationNote?: string
): SuggestedReply[] {
  const resolved =
    category ?? inferCategoryFromNote(conversationNote) ?? "general";
  const replies = CATEGORY_REPLIES[resolved] ?? CATEGORY_REPLIES.general;
  return replies.slice(0, 3).map((r) => ({ ...r }));
}
