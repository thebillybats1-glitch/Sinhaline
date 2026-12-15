import type {
  FineTunePackExportResult,
  UtteranceClip
} from "./native-live-audio";
import {
  isNativeLiveAudioAvailable,
  LiveAudioDiarizer
} from "./native-live-audio";

export interface WhisperFineTuneRow {
  id: string;
  audio_path: string;
  text: string;
  speaker_label: string;
  scenario: string;
  duration_ms: number;
  verification_status: string;
  latency_json?: string;
}

export interface GemmaFineTuneRow {
  id: string;
  source_sinhala: string;
  target_english: string;
  speaker_label: string;
  scenario: string;
  verification_status: string;
  messages: Array<{
    role: "system" | "user" | "assistant";
    content: string;
  }>;
}

export interface FineTunePackManifest {
  formatVersion: 1;
  exportedAtMs: number;
  clipCount: number;
  whisperRows: number;
  gemmaRows: number;
  audioFilesIncluded: number;
  onlyVerifiedOrEdited: boolean;
  scenarioBreakdown: Record<string, number>;
}

export interface ZipInputEntry {
  name: string;
  data: Uint8Array;
}

const GEMMA_SYSTEM_PROMPT =
  "You are Sinhaline, an offline Colombo Sinhala/Singlish to English interpreter. Output only the final English translation.";

function getEffectiveTranscript(clip: UtteranceClip): string {
  return (clip.correctedTranscript || clip.whisperTranscript || "").trim();
}

function getEffectiveTranslation(clip: UtteranceClip): string {
  return (clip.correctedTranslation || clip.gemmaTranslation || "").trim();
}

export function filterExportableClips(
  clips: readonly UtteranceClip[],
  onlyVerifiedOrEdited = true
): UtteranceClip[] {
  if (!onlyVerifiedOrEdited) return [...clips];
  return clips.filter(
    (c) => c.verificationStatus === "verified" || c.verificationStatus === "edited"
  );
}

export function buildWhisperJsonl(
  clips: readonly UtteranceClip[],
  audioIdSet?: ReadonlySet<string>
): { jsonl: string; rows: WhisperFineTuneRow[] } {
  const rows: WhisperFineTuneRow[] = [];
  for (const clip of clips) {
    const text = getEffectiveTranscript(clip);
    if (!text) continue;
    const hasAudio = audioIdSet ? audioIdSet.has(clip.id) : Boolean(clip.rawWavPath);
    const row: WhisperFineTuneRow = {
      id: clip.id,
      audio_path: hasAudio ? `audio/${clip.id}.wav` : "",
      text,
      speaker_label: clip.speakerLabel,
      scenario: clip.scenario,
      duration_ms: clip.durationMs,
      verification_status: clip.verificationStatus,
      ...(clip.latencyJson ? { latency_json: clip.latencyJson } : {})
    };
    rows.push(row);
  }
  const jsonl = rows.map((r) => JSON.stringify(r)).join("\n") + (rows.length > 0 ? "\n" : "");
  return { jsonl, rows };
}

export function buildGemmaJsonl(
  clips: readonly UtteranceClip[]
): { jsonl: string; rows: GemmaFineTuneRow[] } {
  const rows: GemmaFineTuneRow[] = [];
  for (const clip of clips) {
    const source = getEffectiveTranscript(clip);
    const target = getEffectiveTranslation(clip);
    if (!source || !target) continue;
    rows.push({
      id: clip.id,
      source_sinhala: source,
      target_english: target,
      speaker_label: clip.speakerLabel,
      scenario: clip.scenario,
      verification_status: clip.verificationStatus,
      messages: [
        { role: "system", content: GEMMA_SYSTEM_PROMPT },
        {
          role: "user",
          content: `Speaker (${clip.speakerLabel}, ${clip.scenario}): ${source}`
        },
        { role: "assistant", content: target }
      ]
    });
  }
  const jsonl = rows.map((r) => JSON.stringify(r)).join("\n") + (rows.length > 0 ? "\n" : "");
  return { jsonl, rows };
}

// IEEE 802.3 CRC-32 lookup table for standard ZIP archives
const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]!) & 0xff]! ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

/**
 * Builds a valid, standard uncompressed (STORE, method 0) `.zip` archive in pure JS/TS
 * with CRC-32 checksums, local file headers, central directory, and EOCD record.
 */
export function buildZipArchive(entries: readonly ZipInputEntry[]): Uint8Array {
  const encoder = new TextEncoder();
  const localParts: Uint8Array[] = [];
  const centralParts: Uint8Array[] = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBytes = encoder.encode(entry.name);
    const data = entry.data;
    const checksum = crc32(data);

    // Local File Header (30 bytes + name)
    const localHeader = new Uint8Array(30 + nameBytes.length);
    const lv = new DataView(localHeader.buffer);
    lv.setUint32(0, 0x04034b50, true); // Local file header signature
    lv.setUint16(4, 20, true); // Version needed to extract (2.0)
    lv.setUint16(6, 0x0800, true); // UTF-8 filename flag
    lv.setUint16(8, 0, true); // Compression method: 0 (STORE)
    lv.setUint16(10, 0, true); // Mod time
    lv.setUint16(12, 0, true); // Mod date
    lv.setUint32(14, checksum, true);
    lv.setUint32(18, data.length, true); // Compressed size
    lv.setUint32(22, data.length, true); // Uncompressed size
    lv.setUint16(26, nameBytes.length, true);
    lv.setUint16(28, 0, true); // Extra field length
    localHeader.set(nameBytes, 30);

    // Central Directory Header (46 bytes + name)
    const centralHeader = new Uint8Array(46 + nameBytes.length);
    const cv = new DataView(centralHeader.buffer);
    cv.setUint32(0, 0x02014b50, true); // Central directory signature
    cv.setUint16(4, 20, true); // Version made by
    cv.setUint16(6, 20, true); // Version needed
    cv.setUint16(8, 0x0800, true); // UTF-8 flag
    cv.setUint16(10, 0, true); // STORE
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0, true);
    cv.setUint32(16, checksum, true);
    cv.setUint32(20, data.length, true);
    cv.setUint32(24, data.length, true);
    cv.setUint16(28, nameBytes.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true); // Relative offset of local header
    centralHeader.set(nameBytes, 46);

    localParts.push(localHeader, data);
    centralParts.push(centralHeader);
    offset += localHeader.length + data.length;
  }

  const centralDirOffset = offset;
  let centralDirSize = 0;
  for (const part of centralParts) {
    centralDirSize += part.length;
  }

  // End of Central Directory Record (22 bytes)
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true); // EOCD signature
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, centralDirSize, true);
  ev.setUint32(16, centralDirOffset, true);
  ev.setUint16(20, 0, true);

  const totalSize = offset + centralDirSize + eocd.length;
  const out = new Uint8Array(totalSize);
  let cursor = 0;
  for (const part of localParts) {
    out.set(part, cursor);
    cursor += part.length;
  }
  for (const part of centralParts) {
    out.set(part, cursor);
    cursor += part.length;
  }
  out.set(eocd, cursor);
  return out;
}

export function buildFineTunePackZip(params: {
  clips: readonly UtteranceClip[];
  audioByClipId?: ReadonlyMap<string, Uint8Array>;
  onlyVerifiedOrEdited?: boolean;
  exportedAtMs?: number;
}): {
  zipBytes: Uint8Array;
  manifest: FineTunePackManifest;
  whisperJsonl: string;
  gemmaJsonl: string;
} {
  const onlyVerifiedOrEdited = params.onlyVerifiedOrEdited ?? true;
  const selected = filterExportableClips(params.clips, onlyVerifiedOrEdited);
  const audioMap = params.audioByClipId ?? new Map<string, Uint8Array>();
  const audioIdSet = new Set<string>(audioMap.keys());

  const { jsonl: whisperJsonl, rows: whisperRows } = buildWhisperJsonl(
    selected,
    audioMap.size > 0 ? audioIdSet : undefined
  );
  const { jsonl: gemmaJsonl, rows: gemmaRows } = buildGemmaJsonl(selected);

  const scenarioBreakdown: Record<string, number> = {};
  for (const clip of selected) {
    scenarioBreakdown[clip.scenario] = (scenarioBreakdown[clip.scenario] ?? 0) + 1;
  }

  const encoder = new TextEncoder();
  const entries: ZipInputEntry[] = [];
  let audioFilesIncluded = 0;

  for (const clip of selected) {
    const wavBytes = audioMap.get(clip.id);
    if (wavBytes && wavBytes.length > 0) {
      entries.push({ name: `audio/${clip.id}.wav`, data: wavBytes });
      audioFilesIncluded++;
    }
  }

  const manifest: FineTunePackManifest = {
    formatVersion: 1,
    exportedAtMs: params.exportedAtMs ?? Date.now(),
    clipCount: selected.length,
    whisperRows: whisperRows.length,
    gemmaRows: gemmaRows.length,
    audioFilesIncluded,
    onlyVerifiedOrEdited,
    scenarioBreakdown
  };

  entries.push(
    { name: "manifest.json", data: encoder.encode(JSON.stringify(manifest, null, 2)) },
    { name: "whisper_finetune.jsonl", data: encoder.encode(whisperJsonl) },
    { name: "gemma_finetune.jsonl", data: encoder.encode(gemmaJsonl) }
  );

  return {
    zipBytes: buildZipArchive(entries),
    manifest,
    whisperJsonl,
    gemmaJsonl
  };
}

/**
 * Exports a `.zip` JSONL Fine-Tune Pack via `LiveAudioDiarizer` on Android
 * (or builds a downloadable Blob pack on web).
 */
export async function exportFineTunePack(options?: {
  clipIds?: string[];
  onlyVerifiedOrEdited?: boolean;
  share?: boolean;
}): Promise<FineTunePackExportResult | null> {
  if (!isNativeLiveAudioAvailable()) {
    return null;
  }
  const result = await LiveAudioDiarizer.exportFineTunePack({
    clipIds: options?.clipIds,
    onlyVerifiedOrEdited: options?.onlyVerifiedOrEdited ?? true
  });
  if (options?.share && result.path) {
    await LiveAudioDiarizer.shareFineTunePack({ path: result.path });
  }
  return result;
}
