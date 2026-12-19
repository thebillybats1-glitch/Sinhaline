package lk.sinhaline.app.stt

import android.content.res.AssetManager
import java.io.File

/**
 * Reflection-based `sherpa-onnx` (`arm64-v8a` prebuilt AAR) Whisper ONNX STT backend.
 *
 * Allows running quantized INT8 Whisper ONNX models (`*encoder*.onnx`, `*decoder*.onnx`, `*tokens.txt`)
 * directly on Android (Samsung Galaxy S24) with zero C++ NDK compilation, while keeping full
 * compatibility with `OfflineModelCoordinator` exclusive RAM serialization against Gemma 4 E2B.
 */
class SherpaOnnxWhisperBackend {

    data class WhisperOnnxPack(
        val id: String,
        val encoderPath: String,
        val decoderPath: String,
        val tokensPath: String
    )

    private val lock = Any()
    private var recognizerInstance: Any? = null
    private var loadedPack: WhisperOnnxPack? = null
    private var loadedLanguage: String = "si"
    private var loadedThreads: Int = 4

    fun isLinked(): Boolean {
        return try {
            Class.forName("com.k2fsa.sherpa.onnx.OfflineRecognizer")
            Class.forName("com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig")
            true
        } catch (_: Throwable) {
            false
        }
    }

    fun isLoaded(): Boolean = synchronized(lock) { recognizerInstance != null }

    fun getLoadedPackId(): String? = synchronized(lock) { loadedPack?.id }

    /**
     * Resolves a Whisper ONNX triad (`*encoder*.onnx`, `*decoder*.onnx`, `*tokens.txt`)
     * from a target path inside `modelsDir` (either a subdirectory, an encoder `.onnx` file,
     * or auto-discovery inside `modelsDir/whisper*` or `modelsDir`).
     */
    fun resolvePack(modelsDir: File, requestedName: String? = null): WhisperOnnxPack? {
        val candidates = mutableListOf<File>()
        if (!requestedName.isNullOrBlank()) {
            val target = File(modelsDir, requestedName)
            if (target.isDirectory) {
                candidates.add(target)
            } else if (target.isFile && target.parentFile != null) {
                candidates.add(target.parentFile!!)
            }
        }
        // Auto-discover conventional Whisper ONNX directories under modelsDir (prefer SinhaSpeech)
        modelsDir.listFiles()
            ?.filter {
                it.isDirectory && (
                    it.name.contains("sinhaspeech", ignoreCase = true) ||
                        it.name.contains("whisper", ignoreCase = true) ||
                        it.name.contains("stt", ignoreCase = true)
                    )
            }
            ?.sortedWith(
                compareByDescending<File> { it.name.contains("sinhaspeech", ignoreCase = true) }
                    .thenBy { it.name }
            )
            ?.forEach { candidates.add(it) }
        candidates.add(modelsDir)

        for (dir in candidates.distinctBy { it.absolutePath }) {
            val pack = inspectDirectoryForWhisperPack(dir, modelsDir)
            if (pack != null) return pack
        }
        return null
    }

    private fun inspectDirectoryForWhisperPack(dir: File, modelsDir: File): WhisperOnnxPack? {
        val files = dir.listFiles()?.filter { it.isFile && it.length() > 0L } ?: return null
        val encoder = files.firstOrNull {
            it.name.endsWith(".onnx", ignoreCase = true) && it.name.contains("encoder", ignoreCase = true)
        } ?: return null
        val decoder = files.firstOrNull {
            it.name.endsWith(".onnx", ignoreCase = true) && it.name.contains("decoder", ignoreCase = true)
        } ?: return null
        val tokens = files.firstOrNull {
            it.name.endsWith("tokens.txt", ignoreCase = true)
        } ?: return null

        val id = if (dir.absolutePath == modelsDir.absolutePath) {
            encoder.name
        } else {
            dir.name
        }
        return WhisperOnnxPack(
            id = id,
            encoderPath = encoder.absolutePath,
            decoderPath = decoder.absolutePath,
            tokensPath = tokens.absolutePath
        )
    }

    fun load(pack: WhisperOnnxPack, language: String = "si", threads: Int = 4): Boolean {
        val normalizedLang = normalizeWhisperLanguage(language)
        val clampedThreads = threads.coerceIn(1, 6)
        return synchronized(lock) {
            if (!isLinked()) return@synchronized false
            if (
                recognizerInstance != null &&
                loadedPack == pack &&
                loadedLanguage == normalizedLang &&
                loadedThreads == clampedThreads
            ) {
                return@synchronized true
            }
            unloadLocked()
            val instance = createRecognizer(pack, normalizedLang, clampedThreads) ?: return@synchronized false
            recognizerInstance = instance
            loadedPack = pack
            loadedLanguage = normalizedLang
            loadedThreads = clampedThreads
            true
        }
    }

    fun unload(): Boolean {
        return synchronized(lock) {
            unloadLocked()
        }
    }

    fun transcribePcm16k(
        pcm16k: FloatArray,
        language: String = "si",
        threads: Int = 4
    ): String {
        val normalizedLang = normalizeWhisperLanguage(language)
        synchronized(lock) {
            val pack = loadedPack
                ?: throw IllegalStateException("No sherpa-onnx Whisper pack is loaded.")
            // If language changed (e.g. si <-> en), recreate recognizer with the requested language
            if (recognizerInstance == null || loadedLanguage != normalizedLang) {
                unloadLocked()
                val created = createRecognizer(pack, normalizedLang, threads.coerceIn(1, 6))
                    ?: throw IllegalStateException("Failed to initialize sherpa-onnx Whisper recognizer.")
                recognizerInstance = created
                loadedPack = pack
                loadedLanguage = normalizedLang
                loadedThreads = threads.coerceIn(1, 6)
            }

            val recognizer = recognizerInstance
                ?: throw IllegalStateException("sherpa-onnx Whisper recognizer is not loaded.")
            val recClass = recognizer.javaClass
            val createStream = recClass.getMethod("createStream")
            val stream = createStream.invoke(recognizer)
                ?: throw IllegalStateException("sherpa-onnx createStream() returned null.")
            try {
                val streamClass = stream.javaClass
                // Sinhala UTF-8 byte-BPE averages ~2-3 tokens/char (~20-35 tok/s),
                // far above sherpa-onnx's defaults (max_tokens_per_second=6, max_context_tokens=224).
                try {
                    val setOption = streamClass.getMethod("setOption", String::class.java, String::class.java)
                    setOption.invoke(stream, "max_tokens_per_second", MAX_TOKENS_PER_SECOND)
                    setOption.invoke(stream, "max_context_tokens", MAX_CONTEXT_TOKENS)
                } catch (_: Throwable) {
                    // Older sherpa-onnx AAR without per-stream setOption; continue with default.
                }
                val acceptWaveform = streamClass.getMethod(
                    "acceptWaveform",
                    FloatArray::class.java,
                    Int::class.javaPrimitiveType
                )
                acceptWaveform.invoke(stream, normalizeForWhisper(pcm16k), 16_000)

                val decode = recClass.getMethod("decode", streamClass)
                decode.invoke(recognizer, stream)

                val getResult = recClass.getMethod("getResult", streamClass)
                val result = getResult.invoke(recognizer, stream) ?: return ""
                val getText = result.javaClass.getMethod("getText")
                val raw = (getText.invoke(result) as? String)?.trim().orEmpty()
                return lk.sinhaline.app.translate.NllbOnnxTranslateBackend.collapseSttRepetitions(raw)
            } finally {
                try {
                    stream.javaClass.getMethod("release").invoke(stream)
                } catch (_: Throwable) {
                    // ignore stream release errors
                }
            }
        }
    }

    companion object {
        private const val MAX_TOKENS_PER_SECOND = "40"
        private const val MAX_CONTEXT_TOKENS = "448"
        private const val AGC_TARGET_RMS_DB = -18.0
        private const val AGC_MAX_GAIN_DB = 16.0
        private const val AGC_PEAK_LIMIT = 0.95f

        /**
         * Soft-AGC loudness normalization for quiet room recordings (-25 to -30 dBFS)
         * before Whisper mel-spectrogram extraction, capped so peaks never clip.
         */
        internal fun normalizeForWhisper(pcm: FloatArray): FloatArray {
            if (pcm.isEmpty()) return pcm
            var sumSq = 0.0
            var peak = 0f
            for (v in pcm) {
                val a = kotlin.math.abs(v)
                if (a > peak) peak = a
                sumSq += v.toDouble() * v.toDouble()
            }
            val rms = kotlin.math.sqrt(sumSq / pcm.size)
            if (rms < 1e-5) return pcm
            val curDb = 20.0 * kotlin.math.log10(rms)
            val gainDb = (AGC_TARGET_RMS_DB - curDb).coerceIn(0.0, AGC_MAX_GAIN_DB)
            if (gainDb <= 0.25) return pcm

            var gain = Math.pow(10.0, gainDb / 20.0).toFloat()
            if (peak > 1e-6f && peak * gain > AGC_PEAK_LIMIT) {
                gain = AGC_PEAK_LIMIT / peak
            }
            if (gain <= 1.01f) return pcm

            return FloatArray(pcm.size) { i ->
                (pcm[i] * gain).coerceIn(-AGC_PEAK_LIMIT, AGC_PEAK_LIMIT)
            }
        }
    }

    private fun createRecognizer(
        pack: WhisperOnnxPack,
        language: String,
        threads: Int
    ): Any? {
        return try {
            val whisperCfgClass = Class.forName("com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig")
            val whisperCfg = whisperCfgClass.getDeclaredConstructor().newInstance()
            whisperCfgClass.getMethod("setEncoder", String::class.java).invoke(whisperCfg, pack.encoderPath)
            whisperCfgClass.getMethod("setDecoder", String::class.java).invoke(whisperCfg, pack.decoderPath)
            whisperCfgClass.getMethod("setLanguage", String::class.java).invoke(whisperCfg, language)
            whisperCfgClass.getMethod("setTask", String::class.java).invoke(whisperCfg, "transcribe")

            val modelCfgClass = Class.forName("com.k2fsa.sherpa.onnx.OfflineModelConfig")
            val modelCfg = modelCfgClass.getDeclaredConstructor().newInstance()
            modelCfgClass.getMethod("setWhisper", whisperCfgClass).invoke(modelCfg, whisperCfg)
            modelCfgClass.getMethod("setTokens", String::class.java).invoke(modelCfg, pack.tokensPath)
            modelCfgClass.getMethod("setNumThreads", Int::class.javaPrimitiveType).invoke(modelCfg, threads)
            modelCfgClass.getMethod("setProvider", String::class.java).invoke(modelCfg, "cpu")
            modelCfgClass.getMethod("setDebug", Boolean::class.javaPrimitiveType).invoke(modelCfg, false)

            val recCfgClass = Class.forName("com.k2fsa.sherpa.onnx.OfflineRecognizerConfig")
            val recCfg = recCfgClass.getDeclaredConstructor().newInstance()
            recCfgClass.getMethod("setModelConfig", modelCfgClass).invoke(recCfg, modelCfg)
            recCfgClass.getMethod("setDecodingMethod", String::class.java).invoke(recCfg, "greedy_search")

            val recClass = Class.forName("com.k2fsa.sherpa.onnx.OfflineRecognizer")
            val ctor = recClass.getConstructor(AssetManager::class.java, recCfgClass)
            ctor.newInstance(null, recCfg)
        } catch (_: Throwable) {
            null
        }
    }

    private fun unloadLocked(): Boolean {
        val current = recognizerInstance ?: return false
        recognizerInstance = null
        try {
            current.javaClass.getMethod("release").invoke(current)
        } catch (_: Throwable) {
            // ignore teardown errors
        }
        return true
    }

    private fun normalizeWhisperLanguage(raw: String): String {
        val cleaned = raw.trim().lowercase()
        return when {
            cleaned.isEmpty() || cleaned == "auto" -> ""
            cleaned.startsWith("si") -> "si"
            cleaned.startsWith("en") -> "en"
            cleaned.startsWith("ta") -> "ta"
            else -> cleaned.substringBefore("-")
        }
    }
}
