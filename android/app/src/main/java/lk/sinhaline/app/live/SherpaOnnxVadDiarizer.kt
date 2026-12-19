package lk.sinhaline.app.live

import android.content.Context
import com.getcapacitor.JSObject
import java.io.File
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt

data class SpeakerClusterSnapshot(
    val clusterId: String,
    val label: String,
    val turnCount: Int,
    val medianF0Hz: Float?,
    val isCustomLabel: Boolean
) {
    fun toJSObject(): JSObject = JSObject().apply {
        put("clusterId", clusterId)
        put("label", label)
        put("turnCount", turnCount)
        put("isCustomLabel", isCustomLabel)
        if (medianF0Hz != null) {
            put("medianF0Hz", medianF0Hz.toDouble())
        }
    }
}

data class SpeakerAssignmentResult(
    val clusterId: String,
    val speakerLabel: String,
    val medianF0Hz: Float?,
    val similarity: Float,
    val isNewCluster: Boolean
)

data class ClusterRenameResult(
    val clusterId: String,
    val oldLabel: String,
    val newLabel: String
)

/**
 * Prebuilt `sherpa-onnx` (`arm64-v8a` AAR) reflection-based JNI wrapper for:
 * 1. Silero / TEN VAD (gracefully falls back to RMS hysteresis VAD when AAR or `.onnx` is absent)
 * 2. Speaker embedding extraction (`3dspeaker` / `wespeaker`) + online cosine-similarity clustering
 *    with [PitchGenderLabeler] auto-labeling (`Male 1/2`, `Female 1/2`, fallback `Speaker N`).
 */
class SherpaOnnxVadDiarizer(
    context: Context,
    private val sampleRate: Int = 16_000
) {
    private val appContext = context.applicationContext
    private val lock = Any()
    private val pitchLabeler = PitchGenderLabeler(sampleRate)

    private var initAttempted = false
    private var vadInstance: Any? = null
    private var vadAcceptWaveformMethod: java.lang.reflect.Method? = null
    private var vadIsSpeechDetectedMethod: java.lang.reflect.Method? = null
    private var vadClearMethod: java.lang.reflect.Method? = null
    private var vadReleaseMethod: java.lang.reflect.Method? = null

    private var extractorInstance: Any? = null
    private var extractorCreateStreamMethod: java.lang.reflect.Method? = null
    private var extractorComputeMethod: java.lang.reflect.Method? = null
    private var extractorReleaseMethod: java.lang.reflect.Method? = null

    private data class MutableCluster(
        val clusterId: String,
        var label: String,
        var centroid: FloatArray,
        var turnCount: Int,
        var medianF0Hz: Float?,
        var isCustomLabel: Boolean
    )

    private val clusters = mutableListOf<MutableCluster>()
    private var nextClusterSeq = 1

    @Volatile
    var vadBackendName: String = BACKEND_VAD_RMS_FALLBACK
        private set

    @Volatile
    var diarizerBackendName: String = BACKEND_DIARIZER_ACOUSTIC_FALLBACK
        private set

    /**
     * Feeds a 16 kHz mono PCM16 frame to `sherpa-onnx` Silero/TEN VAD if available.
     * Returns `true`/`false` speech decision when native VAD is active, or `null`
     * to signal the caller to use its RMS hysteresis fallback.
     */
    fun detectSpeechFrame(pcm16k: ShortArray): Boolean? {
        synchronized(lock) {
            ensureInitializedLocked()
            val vad = vadInstance ?: return null
            val accept = vadAcceptWaveformMethod ?: return null
            val isSpeech = vadIsSpeechDetectedMethod ?: return null
            return try {
                val floats = FloatArray(pcm16k.size) { i -> pcm16k[i] / 32768.0f }
                accept.invoke(vad, floats)
                (isSpeech.invoke(vad) as? Boolean)
            } catch (_: Throwable) {
                null
            }
        }
    }

    fun clearVadState() {
        synchronized(lock) {
            try {
                vadClearMethod?.invoke(vadInstance)
            } catch (_: Throwable) {
                // ignore
            }
        }
    }

    /**
     * Extracts a per-turn speaker embedding (`3dspeaker`/`wespeaker` via sherpa-onnx,
     * or deterministic acoustic feature fallback) and clusters online via cosine similarity.
     */
    fun assignSpeaker(
        pcm16k: ShortArray,
        maxSpeakers: Int = 6,
        clusterThreshold: Float = 0.60f
    ): SpeakerAssignmentResult {
        synchronized(lock) {
            ensureInitializedLocked()
            val safeMax = maxSpeakers.coerceIn(1, 12)
            val safeThreshold = clusterThreshold.coerceIn(0.20f, 0.95f)

            val pitchEstimate = pitchLabeler.estimatePitchAndGender(pcm16k)
            val embedding = extractSherpaEmbeddingLocked(pcm16k)
                ?: extractAcousticFallbackEmbedding(pcm16k, pitchEstimate.medianF0Hz)

            var bestIdx = -1
            var bestSim = -1f
            for (i in clusters.indices) {
                val sim = cosineSimilarity(embedding, clusters[i].centroid)
                if (sim > bestSim) {
                    bestSim = sim
                    bestIdx = i
                }
            }

            if (bestIdx >= 0 && (bestSim >= safeThreshold || clusters.size >= safeMax)) {
                val matched = clusters[bestIdx]
                matched.turnCount += 1
                // Exponential moving average centroid update (L2-normalized)
                val alpha = (1f / matched.turnCount.coerceAtMost(8).toFloat()).coerceAtLeast(0.12f)
                val updated = FloatArray(matched.centroid.size) { i ->
                    matched.centroid[i] * (1f - alpha) + embedding[i] * alpha
                }
                matched.centroid = l2Normalize(updated)
                if (pitchEstimate.medianF0Hz != null) {
                    matched.medianF0Hz = if (matched.medianF0Hz == null) {
                        pitchEstimate.medianF0Hz
                    } else {
                        matched.medianF0Hz!! * 0.7f + pitchEstimate.medianF0Hz * 0.3f
                    }
                }
                return SpeakerAssignmentResult(
                    clusterId = matched.clusterId,
                    speakerLabel = matched.label,
                    medianF0Hz = matched.medianF0Hz,
                    similarity = bestSim,
                    isNewCluster = false
                )
            }

            val clusterId = "spk_${nextClusterSeq++}"
            val (autoLabel, _) = pitchLabeler.assignNextLabel(pcm16k)
            val created = MutableCluster(
                clusterId = clusterId,
                label = autoLabel,
                centroid = embedding,
                turnCount = 1,
                medianF0Hz = pitchEstimate.medianF0Hz,
                isCustomLabel = false
            )
            clusters.add(created)
            return SpeakerAssignmentResult(
                clusterId = created.clusterId,
                speakerLabel = created.label,
                medianF0Hz = created.medianF0Hz,
                similarity = 1.0f,
                isNewCluster = true
            )
        }
    }

    fun renameCluster(clusterId: String, newLabel: String): ClusterRenameResult? {
        val trimmed = newLabel.trim()
        if (clusterId.isBlank() || trimmed.isEmpty()) return null
        synchronized(lock) {
            val target = clusters.firstOrNull { it.clusterId == clusterId } ?: return null
            val oldLabel = target.label
            target.label = trimmed
            target.isCustomLabel = true
            return ClusterRenameResult(clusterId = clusterId, oldLabel = oldLabel, newLabel = trimmed)
        }
    }

    fun listClusters(): List<SpeakerClusterSnapshot> {
        synchronized(lock) {
            return clusters.map {
                SpeakerClusterSnapshot(
                    clusterId = it.clusterId,
                    label = it.label,
                    turnCount = it.turnCount,
                    medianF0Hz = it.medianF0Hz,
                    isCustomLabel = it.isCustomLabel
                )
            }
        }
    }

    fun resetSession() {
        synchronized(lock) {
            clusters.clear()
            nextClusterSeq = 1
            pitchLabeler.reset()
            try {
                vadClearMethod?.invoke(vadInstance)
            } catch (_: Throwable) {
                // ignore
            }
        }
    }

    /**
     * Releases native `sherpa-onnx` VAD & speaker embedding extractor sessions
     * under memory pressure (`onTrimMemory`) or service teardown.
     */
    fun unload() {
        synchronized(lock) {
            try {
                vadReleaseMethod?.invoke(vadInstance)
            } catch (_: Throwable) {
                // ignore
            }
            try {
                extractorReleaseMethod?.invoke(extractorInstance)
            } catch (_: Throwable) {
                // ignore
            }
            vadInstance = null
            vadAcceptWaveformMethod = null
            vadIsSpeechDetectedMethod = null
            vadClearMethod = null
            vadReleaseMethod = null

            extractorInstance = null
            extractorCreateStreamMethod = null
            extractorComputeMethod = null
            extractorReleaseMethod = null

            initAttempted = false
            vadBackendName = BACKEND_VAD_RMS_FALLBACK
            diarizerBackendName = BACKEND_DIARIZER_ACOUSTIC_FALLBACK
        }
    }

    private fun ensureInitializedLocked() {
        if (initAttempted) return
        initAttempted = true
        tryInitSherpaVadLocked()
        tryInitSherpaSpeakerExtractorLocked()
    }

    private fun tryInitSherpaVadLocked() {
        val sileroFile = findModelFile(listOf("silero_vad.onnx", "vad/silero_vad.onnx"))
        val tenFile = findModelFile(listOf("ten_vad.onnx", "ten-vad.onnx", "vad/ten_vad.onnx"))
        if (sileroFile == null && tenFile == null) return

        try {
            val vadClass = Class.forName("com.k2fsa.sherpa.onnx.Vad")
            val vadConfigClass = Class.forName("com.k2fsa.sherpa.onnx.VadModelConfig")
            val vadConfig = vadConfigClass.getDeclaredConstructor().newInstance()

            setFieldIfPresent(vadConfig, "sampleRate", sampleRate)
            setFieldIfPresent(vadConfig, "numThreads", 1)
            setFieldIfPresent(vadConfig, "provider", "cpu")

            if (tenFile != null) {
                val tenCfgClass = Class.forName("com.k2fsa.sherpa.onnx.TenVadModelConfig")
                val tenCfg = tenCfgClass.getDeclaredConstructor().newInstance()
                setFieldIfPresent(tenCfg, "model", tenFile.absolutePath)
                setFieldIfPresent(tenCfg, "threshold", 0.35f)
                setFieldIfPresent(tenCfg, "minSilenceDuration", 0.30f)
                setFieldIfPresent(tenCfg, "minSpeechDuration", 0.25f)
                setFieldIfPresent(vadConfig, "tenVadModelConfig", tenCfg)
            } else if (sileroFile != null) {
                val sileroCfgClass = Class.forName("com.k2fsa.sherpa.onnx.SileroVadModelConfig")
                val sileroCfg = sileroCfgClass.getDeclaredConstructor().newInstance()
                setFieldIfPresent(sileroCfg, "model", sileroFile.absolutePath)
                setFieldIfPresent(sileroCfg, "threshold", 0.35f)
                setFieldIfPresent(sileroCfg, "minSilenceDuration", 0.30f)
                setFieldIfPresent(sileroCfg, "minSpeechDuration", 0.25f)
                setFieldIfPresent(vadConfig, "sileroVadModelConfig", sileroCfg)
            }

            // Constructor: Vad(assetManager: AssetManager?, config: VadModelConfig)
            val ctor = vadClass.constructors.firstOrNull { c ->
                c.parameterTypes.size == 2 && c.parameterTypes[1] == vadConfigClass
            } ?: return
            val instance = ctor.newInstance(null, vadConfig)

            vadInstance = instance
            vadAcceptWaveformMethod = vadClass.methods.firstOrNull {
                it.name == "acceptWaveform" && it.parameterTypes.size == 1 &&
                    it.parameterTypes[0] == FloatArray::class.java
            }
            vadIsSpeechDetectedMethod = vadClass.methods.firstOrNull {
                it.name == "isSpeechDetected" && it.parameterTypes.isEmpty()
            }
            vadClearMethod = vadClass.methods.firstOrNull {
                it.name == "clear" && it.parameterTypes.isEmpty()
            }
            vadReleaseMethod = vadClass.methods.firstOrNull {
                it.name == "release" && it.parameterTypes.isEmpty()
            }
            vadBackendName = if (tenFile != null) BACKEND_VAD_TEN_ONNX else BACKEND_VAD_SILERO_ONNX
        } catch (_: Throwable) {
            vadInstance = null
            vadBackendName = BACKEND_VAD_RMS_FALLBACK
        }
    }

    private fun tryInitSherpaSpeakerExtractorLocked() {
        val modelFile = findModelFile(
            listOf(
                "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
                "3dspeaker.onnx",
                "wespeaker_en_voxceleb_resnet34_LM.onnx",
                "wespeaker.onnx",
                "speaker_embedding.onnx",
                "diarization/3dspeaker.onnx",
                "diarization/wespeaker.onnx"
            )
        ) ?: return

        try {
            val extractorClass = Class.forName("com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor")
            val cfgClass = Class.forName("com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig")
            val cfg = cfgClass.getDeclaredConstructor().newInstance()
            setFieldIfPresent(cfg, "model", modelFile.absolutePath)
            setFieldIfPresent(cfg, "numThreads", 2)
            setFieldIfPresent(cfg, "provider", "cpu")

            val ctor = extractorClass.constructors.firstOrNull { c ->
                c.parameterTypes.size == 2 && c.parameterTypes[1] == cfgClass
            } ?: return
            val instance = ctor.newInstance(null, cfg)

            extractorInstance = instance
            extractorCreateStreamMethod = extractorClass.methods.firstOrNull {
                it.name == "createStream" && it.parameterTypes.isEmpty()
            }
            extractorComputeMethod = extractorClass.methods.firstOrNull {
                it.name == "compute" && it.parameterTypes.size == 1
            }
            extractorReleaseMethod = extractorClass.methods.firstOrNull {
                it.name == "release" && it.parameterTypes.isEmpty()
            }
            diarizerBackendName = BACKEND_DIARIZER_SHERPA_ONNX
        } catch (_: Throwable) {
            extractorInstance = null
            diarizerBackendName = BACKEND_DIARIZER_ACOUSTIC_FALLBACK
        }
    }

    private fun extractSherpaEmbeddingLocked(pcm16k: ShortArray): FloatArray? {
        val extractor = extractorInstance ?: return null
        val createStream = extractorCreateStreamMethod ?: return null
        val compute = extractorComputeMethod ?: return null

        return try {
            val stream = createStream.invoke(extractor) ?: return null
            try {
                val streamClass = stream.javaClass
                val accept = streamClass.methods.firstOrNull {
                    it.name == "acceptWaveform" && it.parameterTypes.size == 2
                } ?: return null
                val inputFinished = streamClass.methods.firstOrNull {
                    it.name == "inputFinished" && it.parameterTypes.isEmpty()
                }
                val floats = FloatArray(pcm16k.size) { i -> pcm16k[i] / 32768.0f }
                accept.invoke(stream, floats, sampleRate)
                inputFinished?.invoke(stream)
                val raw = compute.invoke(extractor, stream) as? FloatArray ?: return null
                if (raw.isEmpty()) return null
                l2Normalize(raw)
            } finally {
                try {
                    stream.javaClass.methods.firstOrNull {
                        it.name == "release" && it.parameterTypes.isEmpty()
                    }?.invoke(stream)
                } catch (_: Throwable) {
                    // ignore
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Lightweight deterministic 12-dim acoustic embedding (8 Goertzel voice-band log energies +
     * zero-crossing rate + RMS + normalized F0 + F0 voiced flag) used when `sherpa-onnx`
     * `3dspeaker`/`wespeaker` models are not yet sideloaded.
     */
    private fun extractAcousticFallbackEmbedding(pcm16k: ShortArray, medianF0Hz: Float?): FloatArray {
        val feat = FloatArray(12)
        if (pcm16k.isEmpty()) return feat

        val maxSamples = pcm16k.size.coerceAtMost(sampleRate * 4)
        var sumSq = 0.0
        var zcr = 0
        for (i in 0 until maxSamples) {
            val s = pcm16k[i] / 32768.0
            sumSq += s * s
            if (i > 0 && ((pcm16k[i] >= 0) != (pcm16k[i - 1] >= 0))) {
                zcr += 1
            }
        }
        val rms = sqrt(sumSq / maxSamples).toFloat()
        val zcrRate = zcr.toFloat() / maxSamples.toFloat()

        // 8 voice-band Goertzel center frequencies (Hz)
        val freqs = floatArrayOf(140f, 250f, 400f, 650f, 1000f, 1500f, 2400f, 3400f)
        for (b in freqs.indices) {
            val energy = goertzelEnergy(pcm16k, maxSamples, freqs[b], sampleRate)
            feat[b] = ln(1.0 + energy * 1e4).toFloat()
        }
        feat[8] = zcrRate * 4f
        feat[9] = rms * 4f
        feat[10] = if (medianF0Hz != null) ((medianF0Hz - 70f) / 280f).coerceIn(0f, 1f) * 3f else 0.5f
        feat[11] = if (medianF0Hz != null) 1f else 0f

        return l2Normalize(feat)
    }

    private fun goertzelEnergy(pcm: ShortArray, count: Int, targetHz: Float, sr: Int): Double {
        val omega = (2.0 * PI * targetHz) / sr
        val coeff = 2.0 * cos(omega)
        var sPrev = 0.0
        var sPrev2 = 0.0
        val step = (count / 2048).coerceAtLeast(1)
        var n = 0
        var i = 0
        while (i < count) {
            val x = pcm[i] / 32768.0
            val s = x + coeff * sPrev - sPrev2
            sPrev2 = sPrev
            sPrev = s
            n += 1
            i += step
        }
        if (n == 0) return 0.0
        val power = sPrev2 * sPrev2 + sPrev * sPrev - coeff * sPrev * sPrev2
        return (power / (n.toDouble() * n.toDouble())).coerceAtLeast(0.0)
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0f
        for (i in a.indices) {
            dot += a[i] * b[i]
        }
        return dot.coerceIn(-1f, 1f)
    }

    private fun l2Normalize(vec: FloatArray): FloatArray {
        var normSq = 0f
        for (v in vec) normSq += v * v
        val norm = sqrt(normSq)
        if (norm <= 1e-8f) return vec
        return FloatArray(vec.size) { i -> vec[i] / norm }
    }

    private fun setFieldIfPresent(target: Any, name: String, value: Any) {
        try {
            val field = target.javaClass.getDeclaredField(name)
            field.isAccessible = true
            field.set(target, value)
            return
        } catch (_: Throwable) {
            // Try setter method (Kotlin property setter)
        }
        val setterName = "set" + name.replaceFirstChar { it.uppercaseChar() }
        val setter = target.javaClass.methods.firstOrNull {
            it.name == setterName && it.parameterTypes.size == 1
        }
        if (setter != null) {
            try {
                setter.invoke(target, value)
            } catch (_: Throwable) {
                // ignore
            }
        }
    }

    private fun findModelFile(candidates: List<String>): File? {
        val roots = listOfNotNull(
            File(appContext.filesDir, "models"),
            appContext.getExternalFilesDir("models")
        )
        for (root in roots) {
            for (rel in candidates) {
                val f = File(root, rel)
                if (f.exists() && f.isFile && f.length() > 0L) {
                    return f
                }
            }
        }
        return null
    }

    companion object {
        const val BACKEND_VAD_SILERO_ONNX = "sherpa_silero_vad"
        const val BACKEND_VAD_TEN_ONNX = "sherpa_ten_vad"
        const val BACKEND_VAD_RMS_FALLBACK = "rms_hysteresis_fallback"

        const val BACKEND_DIARIZER_SHERPA_ONNX = "sherpa_speaker_embedding"
        const val BACKEND_DIARIZER_ACOUSTIC_FALLBACK = "acoustic_pitch_fallback"
    }
}
