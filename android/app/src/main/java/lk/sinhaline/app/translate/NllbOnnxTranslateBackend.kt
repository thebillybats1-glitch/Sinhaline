package lk.sinhaline.app.translate

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * Native ONNX Runtime backend for NLLB-200-distilled-600M (`runtimeId = "nllb-onnx"`),
 * targeting the Phase B.5 Approach A merged INT8 decoder (`decoder_model_merged_int8.onnx`).
 *
 * Key runtime guarantees:
 * - Loads ONNX graphs by **file path** (`createSession(path, opts)`) — never JVM `ByteArray`.
 * - Reports `isLinked() == true` ONLY when BOTH `onnxruntime-android` AND the native
 *   SentencePiece Lite tokenizer (`libsinhaline_nllb_tok.so`) are linked and ready.
 * - Closes replaced KV-cache `OnnxTensor`s on every autoregressive step to prevent native leaks.
 * - Uses `Log.e` on every failure; never swallows exceptions silently.
 */
class NllbOnnxTranslateBackend : NativeTranslateBackend {

    override val runtimeId: String = RUNTIME_ID

    private val lock = Any()

    @Volatile
    private var loadedPackPath: String? = null

    private var ortEnv: OrtEnvironment? = null
    private var encoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var tokenizer: NllbTokenizerBridge? = null

    override fun isLinked(): Boolean {
        val ortAvailable = try {
            Class.forName("ai.onnxruntime.OrtEnvironment")
            true
        } catch (t: Throwable) {
            Log.e(TAG, "onnxruntime-android is not linked: ${t.message}", t)
            false
        }
        return ortAvailable && NllbTokenizerBridge.isNativeLinked()
    }

    override fun load(modelPath: String): Boolean {
        val trimmed = modelPath.trim()
        if (trimmed.isEmpty()) {
            Log.e(TAG, "load() called with empty modelPath")
            return false
        }

        val packDir = File(trimmed)
        val validation = NllbPackValidator.validateDirectory(packDir)
        if (!validation.valid || validation.pack == null) {
            Log.e(TAG, "NLLB pack validation failed for '$trimmed': ${validation.errorMessage}")
            return false
        }
        val pack = validation.pack

        return synchronized(lock) {
            if (!isLinked()) {
                Log.e(TAG, "Cannot load NLLB pack '${pack.name}': ONNX Runtime or SentencePiece Lite JNI is not linked.")
                return@synchronized false
            }
            if (loadedPackPath == pack.packDir.absolutePath &&
                encoderSession != null &&
                decoderSession != null &&
                tokenizer != null
            ) {
                return@synchronized true
            }

            unloadLocked()
            try {
                val env = OrtEnvironment.getEnvironment()
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(INTRA_OP_THREADS)
                    setInterOpNumThreads(INTER_OP_THREADS)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    // Reduce mobile peak RAM: disable CPU arena retention, memory pattern
                    // caching across dynamic KV-cache shapes, and duplicate weight prepacking.
                    setCPUArenaAllocator(false)
                    setMemoryPatternOptimization(false)
                    addConfigEntry("session.disable_prepacking", "1")
                }

                val enc = env.createSession(pack.encoderFile.absolutePath, opts)
                val dec = try {
                    env.createSession(pack.mergedDecoderFile.absolutePath, opts)
                } catch (e: Exception) {
                    enc.close()
                    throw e
                }
                val tok = try {
                    NllbTokenizerBridge(pack.tokenizerFile.absolutePath)
                } catch (e: Exception) {
                    dec.close()
                    enc.close()
                    throw e
                }
                opts.close()

                ortEnv = env
                encoderSession = enc
                decoderSession = dec
                tokenizer = tok
                loadedPackPath = pack.packDir.absolutePath
                Log.i(
                    TAG,
                    "Loaded NLLB ONNX pack '${pack.name}' v${pack.version} from ${pack.packDir.absolutePath}"
                )
                true
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load NLLB ONNX pack from '$trimmed': ${e.message}", e)
                unloadLocked()
                false
            }
        }
    }

    override fun unload() {
        synchronized(lock) {
            unloadLocked()
        }
    }

    private fun unloadLocked() {
        try {
            tokenizer?.close()
        } catch (e: Exception) {
            Log.e(TAG, "Error closing NllbTokenizerBridge: ${e.message}", e)
        }
        try {
            decoderSession?.close()
        } catch (e: Exception) {
            Log.e(TAG, "Error closing NLLB decoder session: ${e.message}", e)
        }
        try {
            encoderSession?.close()
        } catch (e: Exception) {
            Log.e(TAG, "Error closing NLLB encoder session: ${e.message}", e)
        }
        tokenizer = null
        decoderSession = null
        encoderSession = null
        ortEnv = null
        loadedPackPath = null
    }

    override fun translate(
        text: String,
        sourceLang: String,
        targetLang: String,
        register: String?,
        contextPrompt: String?
    ): String {
        val cleanText = collapseSttRepetitions(text.trim())
        if (cleanText.isEmpty()) return ""

        val srcLangCode = normalizeNllbLang(sourceLang)
        val tgtLangCode = normalizeNllbLang(targetLang)
        val tgtLangId = langCodeToTokenId(tgtLangCode)
            ?: throw IllegalArgumentException("Unsupported NLLB target language: $targetLang")

        return synchronized(lock) {
            val env = ortEnv
            val enc = encoderSession
            val dec = decoderSession
            val tok = tokenizer
            if (env == null || enc == null || dec == null || tok == null) {
                throw IllegalStateException("NLLB ONNX model is not loaded.")
            }

            try {
                val inputIdsInt = tok.encode(cleanText, srcLangCode, MAX_ENCODER_LENGTH)
                val srcLen = inputIdsInt.size.toLong()
                val inputIdsLong = LongArray(inputIdsInt.size) { inputIdsInt[it].toLong() }
                val attnMaskLong = LongArray(inputIdsInt.size) { 1L }

                val generatedIds = ArrayList<Int>(32)
                generatedIds.add(tgtLangId)

                OnnxTensor.createTensor(env, LongBuffer.wrap(inputIdsLong), longArrayOf(1L, srcLen)).use { encIdsTensor ->
                    OnnxTensor.createTensor(env, LongBuffer.wrap(attnMaskLong), longArrayOf(1L, srcLen)).use { encMaskTensor ->
                        // 1. Encoder forward pass
                        val encInputs = mapOf(
                            "input_ids" to encIdsTensor,
                            "attention_mask" to encMaskTensor
                        )
                        val encResult = enc.run(encInputs)
                        encResult.use {
                            val encHiddenState = encResult[0] as OnnxTensor

                            // 2. Decoder step 0 (use_cache_branch = false) with zero-length dummy KV
                            val step0InputIds = longArrayOf(
                                NllbTokenizerBridge.TOKEN_ID_EOS.toLong(),
                                tgtLangId.toLong()
                            )
                            val useCacheFalse = OnnxTensor.createTensor(env, booleanArrayOf(false))
                            val emptyDecKv = FloatArray(0)
                            val dummyEncKv = FloatArray((NUM_HEADS * srcLen * HEAD_DIM).toInt())

                            val dummyDecTensor = OnnxTensor.createTensor(
                                env,
                                FloatBuffer.wrap(emptyDecKv),
                                longArrayOf(1L, NUM_HEADS.toLong(), 0L, HEAD_DIM.toLong())
                            )
                            val dummyEncTensor = OnnxTensor.createTensor(
                                env,
                                FloatBuffer.wrap(dummyEncKv),
                                longArrayOf(1L, NUM_HEADS.toLong(), srcLen, HEAD_DIM.toLong())
                            )
                            val step0IdsTensor = OnnxTensor.createTensor(
                                env,
                                LongBuffer.wrap(step0InputIds),
                                longArrayOf(1L, 2L)
                            )

                            val step0Feeds = HashMap<String, OnnxTensor>(52)
                            step0Feeds["encoder_attention_mask"] = encMaskTensor
                            step0Feeds["input_ids"] = step0IdsTensor
                            step0Feeds["encoder_hidden_states"] = encHiddenState
                            step0Feeds["use_cache_branch"] = useCacheFalse
                            for (layer in 0 until NUM_LAYERS) {
                                step0Feeds["past_key_values.$layer.decoder.key"] = dummyDecTensor
                                step0Feeds["past_key_values.$layer.decoder.value"] = dummyDecTensor
                                step0Feeds["past_key_values.$layer.encoder.key"] = dummyEncTensor
                                step0Feeds["past_key_values.$layer.encoder.value"] = dummyEncTensor
                            }

                            val step0Result: OrtSession.Result
                            try {
                                step0Result = dec.run(step0Feeds)
                            } finally {
                                useCacheFalse.close()
                                dummyDecTensor.close()
                                dummyEncTensor.close()
                                step0IdsTensor.close()
                            }

                            // Hold static encoder KV and mutable decoder KV from step results
                            val staticEncKv = ArrayList<OnnxTensor>(NUM_LAYERS * 2)
                            var currentDecKv = ArrayList<OnnxTensor>(NUM_LAYERS * 2)
                            var currentResult: OrtSession.Result? = step0Result

                            try {
                                var logitsTensor = step0Result[0] as OnnxTensor
                                var nextToken = argmaxLastPosition(logitsTensor, generatedIds)
                                generatedIds.add(nextToken)

                                // Save static encoder KV and initial decoder KV from step 0
                                val step0Map = HashMap<String, OnnxTensor>(49)
                                for (idx in 0 until step0Result.size()) {
                                    val entry = step0Result.elementAt(idx)
                                    step0Map[entry.key] = entry.value as OnnxTensor
                                }
                                for (layer in 0 until NUM_LAYERS) {
                                    currentDecKv.add(step0Map.getValue("present.$layer.decoder.key"))
                                    currentDecKv.add(step0Map.getValue("present.$layer.decoder.value"))
                                    staticEncKv.add(step0Map.getValue("present.$layer.encoder.key"))
                                    staticEncKv.add(step0Map.getValue("present.$layer.encoder.value"))
                                }

                                // 3. Autoregressive KV-cache loop (use_cache_branch = true)
                                if (nextToken != NllbTokenizerBridge.TOKEN_ID_EOS) {
                                    OnnxTensor.createTensor(env, booleanArrayOf(true)).use { useCacheTrue ->
                                        while (generatedIds.size - 1 < MAX_NEW_TOKENS) {
                                            val nextResult: OrtSession.Result
                                            OnnxTensor.createTensor(
                                                env,
                                                LongBuffer.wrap(longArrayOf(nextToken.toLong())),
                                                longArrayOf(1L, 1L)
                                            ).use { stepIdsTensor ->
                                                val feeds = HashMap<String, OnnxTensor>(52)
                                                feeds["encoder_attention_mask"] = encMaskTensor
                                                feeds["input_ids"] = stepIdsTensor
                                                feeds["encoder_hidden_states"] = encHiddenState
                                                feeds["use_cache_branch"] = useCacheTrue
                                                for (layer in 0 until NUM_LAYERS) {
                                                    feeds["past_key_values.$layer.decoder.key"] = currentDecKv[layer * 2]
                                                    feeds["past_key_values.$layer.decoder.value"] = currentDecKv[layer * 2 + 1]
                                                    feeds["past_key_values.$layer.encoder.key"] = staticEncKv[layer * 2]
                                                    feeds["past_key_values.$layer.encoder.value"] = staticEncKv[layer * 2 + 1]
                                                }
                                                nextResult = dec.run(feeds)
                                            }

                                            // Close previous step result ONLY if it is NOT step 0 (step 0 owns staticEncKv!)
                                            if (currentResult != null && currentResult !== step0Result) {
                                                currentResult.close()
                                            }
                                            currentResult = nextResult

                                            logitsTensor = nextResult[0] as OnnxTensor
                                            nextToken = argmaxLastPosition(logitsTensor, generatedIds)
                                            generatedIds.add(nextToken)
                                            if (nextToken == NllbTokenizerBridge.TOKEN_ID_EOS) {
                                                break
                                            }

                                            val nextMap = HashMap<String, OnnxTensor>(49)
                                            for (idx in 0 until nextResult.size()) {
                                                val entry = nextResult.elementAt(idx)
                                                nextMap[entry.key] = entry.value as OnnxTensor
                                            }
                                            val updatedDecKv = ArrayList<OnnxTensor>(NUM_LAYERS * 2)
                                            for (layer in 0 until NUM_LAYERS) {
                                                updatedDecKv.add(nextMap.getValue("present.$layer.decoder.key"))
                                                updatedDecKv.add(nextMap.getValue("present.$layer.decoder.value"))
                                            }
                                            currentDecKv = updatedDecKv
                                        }
                                    }
                                }
                            } finally {
                                val lastRes = currentResult
                                if (lastRes != null && lastRes !== step0Result) {
                                    lastRes.close()
                                }
                                step0Result.close()
                            }
                        }
                    }
                }

                val outIds = IntArray(generatedIds.size) { generatedIds[it] }
                tok.decode(outIds, stripSpecial = true).trim()
            } catch (e: Exception) {
                Log.e(TAG, "NLLB ONNX translation failed ($srcLangCode -> $tgtLangCode): ${e.message}", e)
                throw e
            }
        }
    }

    private fun argmaxLastPosition(logitsTensor: OnnxTensor, generatedIds: List<Int>): Int {
        val shape = logitsTensor.info.shape // [1, seqLen, vocabSize]
        val seqLen = shape[1].toInt()
        val vocabSize = shape[2].toInt()
        val buffer = logitsTensor.floatBuffer
        val offset = (seqLen - 1) * vocabSize
        val banned = computeBannedNextTokens(generatedIds)

        var bestIdx = NllbTokenizerBridge.TOKEN_ID_EOS
        var bestVal = Float.NEGATIVE_INFINITY
        for (i in 0 until vocabSize) {
            if (i != NllbTokenizerBridge.TOKEN_ID_EOS && i in banned) continue
            val v = buffer.get(offset + i)
            if (v > bestVal) {
                bestVal = v
                bestIdx = i
            }
        }
        return bestIdx
    }

    private fun normalizeNllbLang(raw: String): String {
        return when (raw.trim().lowercase()) {
            "si", "sin_sinh" -> NllbTokenizerBridge.LANG_SIN_SINH
            "en", "eng_latn" -> NllbTokenizerBridge.LANG_ENG_LATN
            else -> raw.trim()
        }
    }

    private fun langCodeToTokenId(code: String): Int? {
        return when (code) {
            NllbTokenizerBridge.LANG_SIN_SINH -> NllbTokenizerBridge.TOKEN_ID_SIN_SINH
            NllbTokenizerBridge.LANG_ENG_LATN -> NllbTokenizerBridge.TOKEN_ID_ENG_LATN
            else -> null
        }
    }

    companion object {
        private const val TAG = "NllbOnnxBackend"
        const val RUNTIME_ID = "nllb-onnx"

        private const val NUM_LAYERS = 12
        private const val NUM_HEADS = 16
        private const val HEAD_DIM = 64
        private const val MAX_ENCODER_LENGTH = 512
        private const val MAX_NEW_TOKENS = 128

        private const val INTRA_OP_THREADS = 4
        private const val INTER_OP_THREADS = 1
        private const val NO_REPEAT_NGRAM_SIZE = 4

        /**
         * Computes token IDs banned at the next greedy step to prevent NLLB
         * autoregressive loops (e.g. "again, again, again..." or repeated clauses):
         * - Blocks any token that would complete a repeated 4-gram.
         * - Blocks a token `t` if the last 2 tokens are `[t, t]`.
         * - Blocks a token `a` if the last 4 tokens are `[a, b, a, b]`.
         * Never bans EOS so decoding can always terminate cleanly.
         */
        internal fun computeBannedNextTokens(generatedIds: List<Int>): Set<Int> {
            val n = generatedIds.size
            if (n < 2) return emptySet()
            val banned = HashSet<Int>(8)

            // 1. Block 3x consecutive identical token
            if (generatedIds[n - 1] == generatedIds[n - 2]) {
                banned.add(generatedIds[n - 1])
            }
            // 2. Block 3x consecutive 2-token cycle [a, b, a, b] -> ban a
            if (n >= 4 &&
                generatedIds[n - 4] == generatedIds[n - 2] &&
                generatedIds[n - 3] == generatedIds[n - 1]
            ) {
                banned.add(generatedIds[n - 2])
            }
            // 3. Block any repeated 4-gram
            val prefixLen = NO_REPEAT_NGRAM_SIZE - 1
            if (n >= NO_REPEAT_NGRAM_SIZE) {
                val tailStart = n - prefixLen
                for (i in 0..(n - NO_REPEAT_NGRAM_SIZE)) {
                    var match = true
                    for (j in 0 until prefixLen) {
                        if (generatedIds[i + j] != generatedIds[tailStart + j]) {
                            match = false
                            break
                        }
                    }
                    if (match) {
                        banned.add(generatedIds[i + prefixLen])
                    }
                }
            }
            banned.remove(NllbTokenizerBridge.TOKEN_ID_EOS)
            return banned
        }

        /**
         * Collapses 3+ consecutive repeated word n-grams (n = 1..4) produced by
         * noisy Whisper STT loops while preserving natural 2x Sinhala reduplications
         * (e.g. "ටික ටික", "හෙමින් හෙමින්").
         */
        internal fun collapseSttRepetitions(text: String): String {
            val trimmed = text.trim()
            if (trimmed.isEmpty()) return ""
            var words = trimmed.split(Regex("\\s+"))
            if (words.size < 3) return trimmed

            for (ngram in 1..4) {
                val out = ArrayList<String>(words.size)
                var i = 0
                while (i < words.size) {
                    if (i + ngram * 3 <= words.size) {
                        var repeats = 1
                        while (i + (repeats + 1) * ngram <= words.size) {
                            var same = true
                            for (k in 0 until ngram) {
                                if (words[i + k] != words[i + repeats * ngram + k]) {
                                    same = false
                                    break
                                }
                            }
                            if (!same) break
                            repeats++
                        }
                        if (repeats >= 3) {
                            for (k in 0 until ngram) {
                                out.add(words[i + k])
                            }
                            i += repeats * ngram
                            continue
                        }
                    }
                    out.add(words[i])
                    i++
                }
                words = out
            }
            return words.joinToString(" ")
        }
    }
}
