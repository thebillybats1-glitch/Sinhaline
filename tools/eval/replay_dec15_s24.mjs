#!/usr/bin/env node
/**
 * Replay the 5 hardest segments from bench/results/dec15_s24_hard5.json
 * live on a connected Galaxy S24 running lk.sinhaline.app via WebView CDP,
 * verifying PC <-> S24 transcript/translation parity and OfflineModelCoordinator
 * RAM handoff across 5 back-to-back offline voice turns.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..", "..");
const MANIFEST_PATH = path.join(ROOT, "bench", "results", "dec15_s24_hard5.json");
const OUT_PATH = path.join(ROOT, "bench", "results", "dec15_s24_parity.json");

function adb(...args) {
  return execFileSync("adb", args, { encoding: "utf8", maxBuffer: 10 * 1024 * 1024 });
}

function parseMeminfo(pid) {
  const out = adb("shell", `dumpsys meminfo ${pid}`);
  const row = (label) => {
    const m = out.match(new RegExp(`^\\s*${label}\\s+(\\d+)\\s+(\\d+)\\s+(\\d+)\\s+(\\d+)\\s+(\\d+)`, "m"));
    if (!m) return null;
    return {
      pss_mb: +(Number(m[1]) / 1024).toFixed(1),
      swap_pss_mb: +(Number(m[4]) / 1024).toFixed(1),
      rss_mb: +(Number(m[5]) / 1024).toFixed(1),
    };
  };
  return {
    native_heap: row("Native Heap"),
    total: row("TOTAL"),
  };
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function main() {
  if (!fs.existsSync(MANIFEST_PATH)) {
    throw new Error(`Missing hard-5 manifest: ${MANIFEST_PATH}. Run eval_dec15_conversations.py first.`);
  }
  const hard5 = JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8"));
  if (!hard5.length) {
    throw new Error("Hard-5 manifest is empty.");
  }

  // Keep S24 awake over USB and bring Sinhaline to foreground so Android does not freeze WebView CDP
  adb("shell", "svc power stayon usb");
  adb("shell", "input keyevent KEYCODE_WAKEUP");
  adb("shell", "am start -n lk.sinhaline.app/.MainActivity");
  await sleep(1500);

  const pid = adb("shell", "pidof lk.sinhaline.app").trim().split(/\s+/)[0];
  if (!pid) throw new Error("lk.sinhaline.app is not running on S24");
  console.log(`Target S24 PID: ${pid} | Replaying ${hard5.length} hardest segments`);

  const port = 9223;
  adb("forward", `tcp:${port}`, `localabstract:webview_devtools_remote_${pid}`);
  const results = {
    timestamp: new Date().toISOString(),
    pid,
    peak_pss_mb: 0,
    turns: [],
  };

  try {
    const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const page = pages.find((p) => p.type === "page") || pages[0];
    if (!page?.webSocketDebuggerUrl) throw new Error("No WebView page found");

    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((res, rej) => {
      ws.addEventListener("open", res, { once: true });
      ws.addEventListener("error", rej, { once: true });
    });

    let seq = 1;
    const pending = new Map();
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && pending.has(msg.id)) {
        const { resolve, reject } = pending.get(msg.id);
        pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      }
    });

    const evalJs = async (expression) => {
      const id = seq++;
      const p = new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
      ws.send(
        JSON.stringify({
          id,
          method: "Runtime.evaluate",
          params: { expression, awaitPromise: true, returnByValue: true },
        })
      );
      const res = await p;
      if (res.exceptionDetails) {
        throw new Error(res.exceptionDetails.exception?.description || JSON.stringify(res.exceptionDetails));
      }
      return res.result?.value;
    };

    // Start from clean unloaded state
    await evalJs("window.Capacitor.Plugins.SinhalineOfflineStt.unloadModel()");
    await evalJs("window.Capacitor.Plugins.SinhalineOfflineTranslate.unloadModel()");
    await evalJs(
      `window.Capacitor.Plugins.SinhalineOfflineStt.loadModel({ filename: "sinhaspeech-whisper-small-int8", modelId: "sinhaspeech-whisper-small-int8" })`
    );

    for (let i = 0; i < hard5.length; i++) {
      const seg = hard5[i];
      console.log(`\n=== Turn ${i + 1}/${hard5.length}: ${seg.seg_id} (${seg.duration_s}s, ${seg.rms_db}dB, ${JSON.stringify(seg.flags)}) ===`);

      const tStt0 = Date.now();
      const sttRes = await evalJs(
        `window.Capacitor.Plugins.SinhalineOfflineStt.transcribeWav({ audioBase64: ${JSON.stringify(seg.wav_base64)}, language: "si", threads: 4 })`
      );
      const sttWallMs = Date.now() - tStt0;
      const sttMem = parseMeminfo(pid);
      const sttStatus = await evalJs("window.Capacitor.Plugins.SinhalineOfflineStt.getStatus()");
      const trStatusAfterStt = await evalJs("window.Capacitor.Plugins.SinhalineOfflineTranslate.getStatus()");

      if (i === 0) {
        await evalJs(
          `window.Capacitor.Plugins.SinhalineOfflineTranslate.loadModel({ filename: "nllb-200-distilled-600m-int8", modelId: "nllb-200-distilled-600m", runtime: "nllb-onnx" })`
        );
      }

      const s24Text = (sttRes.text || "").normalize("NFC").trim();
      const tTr0 = Date.now();
      let trRes = { translatedText: "", latencyMs: 0 };
      if (s24Text) {
        trRes = await evalJs(
          `window.Capacitor.Plugins.SinhalineOfflineTranslate.translate({ text: ${JSON.stringify(s24Text)}, sourceLang: "sin_Sinh", targetLang: "eng_Latn" })`
        );
      }
      const trWallMs = Date.now() - tTr0;
      const trMem = parseMeminfo(pid);
      const sttStatusAfterTr = await evalJs("window.Capacitor.Plugins.SinhalineOfflineStt.getStatus()");
      const trStatusAfterTr = await evalJs("window.Capacitor.Plugins.SinhalineOfflineTranslate.getStatus()");

      const peakTurn = Math.max(sttMem.total?.pss_mb || 0, trMem.total?.pss_mb || 0);
      if (peakTurn > results.peak_pss_mb) results.peak_pss_mb = peakTurn;

      const s24En = (trRes.translatedText || "").trim();
      const sttExact = s24Text === seg.pc_stt_text;
      const trExact = s24En === seg.pc_nllb_en;

      console.log(`  PC  STT: ${seg.pc_stt_text}`);
      console.log(`  S24 STT: ${s24Text} (exact=${sttExact}, infer=${sttRes.latencyMs}ms, wall=${sttWallMs}ms, PSS=${sttMem.total?.pss_mb}MB, TR_evicted=${!trStatusAfterStt.loadedModelId})`);
      console.log(`  PC  EN : ${seg.pc_nllb_en}`);
      console.log(`  S24 EN : ${s24En} (exact=${trExact}, infer=${trRes.latencyMs}ms, wall=${trWallMs}ms, PSS=${trMem.total?.pss_mb}MB, STT_evicted=${!sttStatusAfterTr.loadedModelId})`);

      results.turns.push({
        seg_id: seg.seg_id,
        source_file: seg.source_file,
        duration_s: seg.duration_s,
        flags: seg.flags,
        pc_stt_text: seg.pc_stt_text,
        s24_stt_text: s24Text,
        stt_exact_match: sttExact,
        stt_infer_ms: sttRes.latencyMs,
        stt_wall_ms: sttWallMs,
        stt_pss_mb: sttMem.total?.pss_mb,
        tr_evicted_during_stt: !trStatusAfterStt.loadedModelId,
        pc_nllb_en: seg.pc_nllb_en,
        s24_nllb_en: s24En,
        tr_exact_match: trExact,
        tr_infer_ms: trRes.latencyMs,
        tr_wall_ms: trWallMs,
        tr_pss_mb: trMem.total?.pss_mb,
        stt_evicted_during_tr: !sttStatusAfterTr.loadedModelId,
        stt_active_after_stt: sttStatus.loadedModelId,
        tr_active_after_tr: trStatusAfterTr.loadedModelId,
      });
    }

    await evalJs("window.Capacitor.Plugins.SinhalineOfflineStt.unloadModel()");
    await evalJs("window.Capacitor.Plugins.SinhalineOfflineTranslate.unloadModel()");
    ws.close();
  } finally {
    try {
      adb("forward", "--remove", `tcp:${port}`);
    } catch {}
    try {
      adb("shell", "svc power stayon false");
    } catch {}
  }

  fs.writeFileSync(OUT_PATH, JSON.stringify(results, null, 2), "utf8");
  console.log(`\nSaved S24 parity report to ${OUT_PATH} | Peak PSS: ${results.peak_pss_mb} MB`);
}

main().catch((err) => {
  console.error("ERROR:", err);
  process.exit(1);
});
