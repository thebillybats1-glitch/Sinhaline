package lk.sinhaline.app.live

import android.content.Context
import com.getcapacitor.JSArray
import com.getcapacitor.JSObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

data class FineTunePackResult(
    val zipFile: File,
    val clipCount: Int,
    val whisperRows: Int,
    val gemmaRows: Int,
    val audioFilesIncluded: Int,
    val sizeBytes: Long
) {
    fun toJSObject(): JSObject {
        val obj = JSObject()
        obj.put("path", zipFile.absolutePath)
        obj.put("filename", zipFile.name)
        obj.put("clipCount", clipCount)
        obj.put("whisperRows", whisperRows)
        obj.put("gemmaRows", gemmaRows)
        obj.put("audioFilesIncluded", audioFilesIncluded)
        obj.put("sizeBytes", sizeBytes)
        return obj
    }
}

/**
 * Exports verified/edited (or selected) utterance clips from [UtteranceVaultStore]
 * together with their raw pre-denoised WAVs into a self-contained `.zip` Fine-Tune Pack
 * under `context.filesDir/exports/` (exposed via FileProvider `exports/`).
 *
 * Pack layout:
 * - `manifest.json`
 * - `whisper_finetune.jsonl`
 * - `gemma_finetune.jsonl`
 * - `audio/<clipId>.wav`
 */
class FineTunePackExporter(private val context: Context) {

    fun getExportsDir(): File {
        val dir = File(context.filesDir, EXPORTS_SUBDIR)
        if (!dir.exists()) {
            dir.mkdirs()
        }
        return dir
    }

    fun exportPack(
        store: UtteranceVaultStore,
        clipIds: List<String>? = null,
        onlyVerifiedOrEdited: Boolean = true
    ): FineTunePackResult {
        val clips = store.listClipsChronological(
            ids = clipIds,
            onlyVerifiedOrEdited = onlyVerifiedOrEdited
        )
        val exportsDir = getExportsDir()
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }.format(Date())
        val zipFile = File(exportsDir, "sinhaline-finetune-pack-$stamp.zip")

        val whisperLines = StringBuilder()
        val gemmaLines = StringBuilder()
        val scenarioCounts = mutableMapOf<String, Int>()
        var whisperRows = 0
        var gemmaRows = 0
        var audioFilesIncluded = 0

        ZipOutputStream(BufferedOutputStream(FileOutputStream(zipFile))).use { zos ->
            for (clip in clips) {
                scenarioCounts[clip.scenario] = (scenarioCounts[clip.scenario] ?: 0) + 1
                val transcript = clip.correctedTranscript?.trim().takeUnless { it.isNullOrEmpty() }
                    ?: clip.whisperTranscript?.trim().orEmpty()
                val translation = clip.correctedTranslation?.trim().takeUnless { it.isNullOrEmpty() }
                    ?: clip.gemmaTranslation?.trim().orEmpty()
                val audioEntryPath = "audio/${clip.id}.wav"

                val rawFile = File(clip.rawWavPath)
                val hasAudio = rawFile.exists() && rawFile.isFile && rawFile.length() > 0L
                if (hasAudio) {
                    zos.putNextEntry(ZipEntry(audioEntryPath))
                    FileInputStream(rawFile).use { input ->
                        val buffer = ByteArray(64 * 1024)
                        while (true) {
                            val read = input.read(buffer)
                            if (read < 0) break
                            if (read > 0) zos.write(buffer, 0, read)
                        }
                    }
                    zos.closeEntry()
                    audioFilesIncluded++
                }

                if (transcript.isNotEmpty()) {
                    val wRow = JSObject()
                    wRow.put("id", clip.id)
                    wRow.put("audio_path", if (hasAudio) audioEntryPath else "")
                    wRow.put("text", transcript)
                    wRow.put("speaker_label", clip.speakerLabel)
                    wRow.put("scenario", clip.scenario)
                    wRow.put("duration_ms", clip.durationMs)
                    wRow.put("verification_status", clip.verificationStatus)
                    if (!clip.latencyJson.isNullOrBlank()) {
                        wRow.put("latency_json", clip.latencyJson)
                    }
                    whisperLines.append(wRow.toString()).append('\n')
                    whisperRows++
                }

                if (transcript.isNotEmpty() && translation.isNotEmpty()) {
                    val messages = JSArray()
                    val sysMsg = JSObject()
                    sysMsg.put("role", "system")
                    sysMsg.put(
                        "content",
                        "You are Sinhaline, an offline Colombo Sinhala/Singlish to English interpreter. Output only the final English translation."
                    )
                    messages.put(sysMsg)

                    val userMsg = JSObject()
                    userMsg.put("role", "user")
                    userMsg.put("content", "Speaker (${clip.speakerLabel}, ${clip.scenario}): $transcript")
                    messages.put(userMsg)

                    val assistantMsg = JSObject()
                    assistantMsg.put("role", "assistant")
                    assistantMsg.put("content", translation)
                    messages.put(assistantMsg)

                    val gRow = JSObject()
                    gRow.put("id", clip.id)
                    gRow.put("source_sinhala", transcript)
                    gRow.put("target_english", translation)
                    gRow.put("speaker_label", clip.speakerLabel)
                    gRow.put("scenario", clip.scenario)
                    gRow.put("verification_status", clip.verificationStatus)
                    gRow.put("messages", messages)
                    gemmaLines.append(gRow.toString()).append('\n')
                    gemmaRows++
                }
            }

            val manifest = JSObject()
            manifest.put("formatVersion", 1)
            manifest.put("exportedAtMs", System.currentTimeMillis())
            manifest.put("clipCount", clips.size)
            manifest.put("whisperRows", whisperRows)
            manifest.put("gemmaRows", gemmaRows)
            manifest.put("audioFilesIncluded", audioFilesIncluded)
            manifest.put("onlyVerifiedOrEdited", onlyVerifiedOrEdited)
            val scenariosObj = JSObject()
            for ((k, v) in scenarioCounts) {
                scenariosObj.put(k, v)
            }
            manifest.put("scenarioBreakdown", scenariosObj)

            writeTextEntry(zos, "manifest.json", manifest.toString())
            writeTextEntry(zos, "whisper_finetune.jsonl", whisperLines.toString())
            writeTextEntry(zos, "gemma_finetune.jsonl", gemmaLines.toString())
        }

        return FineTunePackResult(
            zipFile = zipFile,
            clipCount = clips.size,
            whisperRows = whisperRows,
            gemmaRows = gemmaRows,
            audioFilesIncluded = audioFilesIncluded,
            sizeBytes = zipFile.length()
        )
    }

    private fun writeTextEntry(zos: ZipOutputStream, name: String, content: String) {
        zos.putNextEntry(ZipEntry(name))
        zos.write(content.toByteArray(Charsets.UTF_8))
        zos.closeEntry()
    }

    companion object {
        private const val EXPORTS_SUBDIR = "exports"
    }
}
