const SINHALA_CHAR_RE = /[\u0D80-\u0DFF]/;

const INDEPENDENT_VOWELS: Record<string, string> = {
  "\u0D85": "a", // අ
  "\u0D86": "aa", // ආ
  "\u0D87": "ae", // ඇ
  "\u0D88": "aae", // ඈ
  "\u0D89": "i", // ඉ
  "\u0D8A": "ee", // ඊ
  "\u0D8B": "u", // උ
  "\u0D8C": "oo", // ඌ
  "\u0D8D": "ri", // ඍ
  "\u0D8E": "ree", // ඎ
  "\u0D8F": "il", // ඏ
  "\u0D90": "eel", // ඐ
  "\u0D91": "e", // එ
  "\u0D92": "ee", // ඒ
  "\u0D93": "ai", // ඓ
  "\u0D94": "o", // ඔ
  "\u0D95": "oo", // ඕ
  "\u0D96": "au" // ඖ
};

const CONSONANTS: Record<string, string> = {
  "\u0D9A": "k", // ක
  "\u0D9B": "kh", // ඛ
  "\u0D9C": "g", // ග
  "\u0D9D": "gh", // ඝ
  "\u0D9E": "ng", // ඞ
  "\u0D9F": "ng", // ඟ (sanyaka ga)
  "\u0DA0": "ch", // ච
  "\u0DA1": "chh", // ඡ
  "\u0DA2": "j", // ජ
  "\u0DA3": "jh", // ඣ
  "\u0DA4": "ny", // ඤ
  "\u0DA5": "gn", // ඥ
  "\u0DA6": "nj", // ඦ
  "\u0DA7": "t", // ට
  "\u0DA8": "th", // ඨ
  "\u0DA9": "d", // ඩ
  "\u0DAA": "dh", // ඪ
  "\u0DAB": "n", // ණ
  "\u0DAC": "nd", // ඬ (sanyaka da)
  "\u0DAD": "th", // ත
  "\u0DAE": "th", // ථ
  "\u0DAF": "d", // ද
  "\u0DB0": "dh", // ධ
  "\u0DB1": "n", // න
  "\u0DB3": "nd", // ඳ (sanyaka dental da)
  "\u0DB4": "p", // ප
  "\u0DB5": "ph", // ඵ
  "\u0DB6": "b", // බ
  "\u0DB7": "bh", // භ
  "\u0DB8": "m", // ම
  "\u0DB9": "mb", // ඹ (sanyaka ba)
  "\u0DBA": "y", // ය
  "\u0DBB": "r", // ර
  "\u0DBD": "l", // ල
  "\u0DC0": "w", // ව
  "\u0DC1": "sh", // ශ
  "\u0DC2": "sh", // ෂ
  "\u0DC3": "s", // ස
  "\u0DC4": "h", // හ
  "\u0DC5": "l", // ළ
  "\u0DC6": "f" // ෆ
};

const VOWEL_SIGNS: Record<string, string> = {
  "\u0DCF": "aa", // ා
  "\u0DD0": "ae", // ැ
  "\u0DD1": "aae", // ෑ
  "\u0DD2": "i", // ි
  "\u0DD3": "ee", // ී
  "\u0DD4": "u", // ු
  "\u0DD6": "oo", // ූ
  "\u0DD8": "ru", // ෘ
  "\u0DD9": "e", // ෙ
  "\u0DDA": "ee", // ේ
  "\u0DDB": "ai", // ෛ
  "\u0DDC": "o", // ො
  "\u0DDD": "oo", // ෝ
  "\u0DDE": "au", // ෞ
  "\u0DDF": "lu", // ෟ
  "\u0DF2": "roo", // ෲ
  "\u0DF3": "loo" // ෳ
};

const HAL_KIRIMA = "\u0DCA"; // ්
const ANUSVARA = "\u0D82"; // ං
const VISARGA = "\u0D83"; // ඃ
const ZWJ = "\u200D";
const ZWNJ = "\u200C";

export function containsSinhalaScript(text: string): boolean {
  return SINHALA_CHAR_RE.test(text);
}

/**
 * Deterministic rule-based Sinhala Unicode (U+0D80–U+0DFF) to readable Sri Lankan
 * Singlish romanization. Preserves English loanwords, digits, punctuation, and
 * `[SI]` / `[EN]` tags cleanly.
 */
export function transliterateSinhalaToSinglish(input: string): string {
  if (!input) return "";
  const normalized = input.normalize("NFC");
  const chars = Array.from(normalized);
  const out: string[] = [];

  let i = 0;
  while (i < chars.length) {
    const ch = chars[i]!;

    if (ch === ZWJ || ch === ZWNJ) {
      i++;
      continue;
    }

    if (ch === ANUSVARA) {
      out.push("n");
      i++;
      continue;
    }

    if (ch === VISARGA) {
      out.push("h");
      i++;
      continue;
    }

    const indep = INDEPENDENT_VOWELS[ch];
    if (indep !== undefined) {
      out.push(indep);
      i++;
      continue;
    }

    // Handle rephaya: ර (\u0DBB) + ් (\u0DCA) + ZWJ (\u200D) before a consonant
    if (
      ch === "\u0DBB" &&
      i + 3 < chars.length &&
      chars[i + 1] === HAL_KIRIMA &&
      chars[i + 2] === ZWJ &&
      CONSONANTS[chars[i + 3]!] !== undefined
    ) {
      out.push("r");
      i += 3;
      continue;
    }

    const baseConsonant = CONSONANTS[ch];
    if (baseConsonant !== undefined) {
      let cluster = baseConsonant;
      i++;

      // Handle conjuncts: consonant + ් + ZWJ + ර (rakaransaya) or ය (yansaya)
      while (
        i + 2 < chars.length &&
        chars[i] === HAL_KIRIMA &&
        chars[i + 1] === ZWJ &&
        (chars[i + 2] === "\u0DBB" || chars[i + 2] === "\u0DBA")
      ) {
        cluster += chars[i + 2] === "\u0DBB" ? "r" : "y";
        i += 3;
      }

      const next = chars[i];
      if (next === HAL_KIRIMA) {
        // Explicit virama suppresses inherent 'a'
        out.push(cluster);
        i++;
        continue;
      }

      if (next !== undefined && VOWEL_SIGNS[next] !== undefined) {
        out.push(cluster + VOWEL_SIGNS[next]!);
        i++;
        continue;
      }

      // Default inherent 'a' vowel
      out.push(`${cluster}a`);
      continue;
    }

    // Stray vowel sign or non-Sinhala character (Latin, digits, punctuation, spaces)
    if (VOWEL_SIGNS[ch] !== undefined) {
      out.push(VOWEL_SIGNS[ch]!);
    } else if (ch !== HAL_KIRIMA) {
      out.push(ch);
    }
    i++;
  }

  return out
    .join("")
    .replace(/\u0DF4/g, ".") // Sinhala punctuation kunddaliya
    .replace(/[ \t]{2,}/g, " ")
    .trim();
}
