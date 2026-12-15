package lk.sinhaline.app.live

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.roundToInt

/**
 * Prebuilt ONNX Runtime wrapper for DeepFilterNet3 speech enhancement placed
 * strictly ahead of VAD/diarization.
 *
 * IMPORTANT: Callers must ALWAYS persist raw pre-denoised 16 kHz PCM into
 * [PcmRingBuffer] and [RawWavVault] before passing a copy through this enhancer.
 *
 * Gracefully degrades to a lightweight high-pass / passthrough fallback when
 * optional DeepFilterNet3 `.onnx` models are not sideloaded yet.
 */
class DeepFilterNet3Enhancer(
    context: Context
) {
    private val appContext = context.applicationContext
    private val lock = Any()

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null
    private var inputName: String? = null
    private var modelSampleRate: Int = 48_000
    private var loadAttempted = false

    // First-order high-pass filter state for lightweight fallback when ONNX model isn't sideloaded
    private var hpPrevIn = 0f
    private var hpPrevOut = 0f

    @Volatile
    var backendName: String = BACKEND_PASSTHROUGH
        private set

    @Volatile
    var modelLoaded: Boolean = false
        private set

    /**
     * Enhances a 16 kHz mono PCM16 frame according to [denoiserMode] ("off" | "light" | "on").
     * Never mutates [rawFrame16k]; returns a new array (or [rawFrame16k] when "off").
     */
    fun enhanceFrame(rawFrame16k: ShortArray, denoiserMode: String): ShortArray {
        val mode = denoiserMode.lowercase()
        if (mode == "off" || rawFrame16k.isEmpty()) {
            backendName = BACKEND_PASSTHROUGH
            return rawFrame16k
        }

        synchronized(lock) {
            if (!loadAttempted) {
                tryLoadModelLocked()
            }

            val session = ortSession
            val env = ortEnv
            val inName = inputName
            if (session != null && env != null && inName != null) {
                val enhanced = runOnnxEnhanceLocked(env, session, inName, rawFrame16k)
                if (enhanced != null) {
                    backendName = BACKEND_DFN3_ONNX
                    return if (mode == "light") {
                        blendPcm(rawFrame16k, enhanced, wetMix = 0.55f)
                    } else {
                        enhanced
                    }
                }
            }

            // Graceful fallback when DeepFilterNet3 .onnx is not yet sideloaded
            backendName = BACKEND_HIGHPASS_FALLBACK
            val filtered = applyHighPassFallbackLocked(rawFrame16k)
            return if (mode == "light") {
                blendPcm(rawFrame16k, filtered, wetMix = 0.45f)
            } else {
                filtered
            }
        }
    }

    /**
     * Resets filter state between sessions without unloading ONNX weights.
     */
    fun resetState() {
        synchronized(lock) {
            hpPrevIn = 0f
            hpPrevOut = 0f
        }
    }

    /**
     * Releases ONNX Runtime session memory (called from `onTrimMemory` / `onDestroy`).
     */
    fun unload() {
        synchronized(lock) {
            try {
                ortSession?.close()
            } catch (_: Throwable) {
                // ignore
            }
            ortSession = null
            ortEnv = null
            inputName = null
            modelLoaded = false
            loadAttempted = false
            backendName = BACKEND_PASSTHROUGH
            hpPrevIn = 0f
            hpPrevOut = 0f
        }
    }

    private fun tryLoadModelLocked() {
        loadAttempted = true
        val modelFile = findSideloadedModelFile() ?: return
        try {
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setInterOpNumThreads(1)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val session = env.createSession(modelFile.absolutePath, opts)
            val firstInput = session.inputNames.firstOrNull()
            if (firstInput.isNullOrBlank()) {
                session.close()
                return
            }
            ortEnv = env
            ortSession = session
            inputName = firstInput
            modelSampleRate = if (modelFile.name.contains("16k", ignoreCase = true)) 16_000 else 48_000
            modelLoaded = true
            backendName = BACKEND_DFN3_ONNX
        } catch (_: Throwable) {
            // Graceful fallback if ONNX model format/runtime is incompatible or unavailable
            ortSession = null
            ortEnv = null
            inputName = null
            modelLoaded = false
        }
    }

    private fun runOnnxEnhanceLocked(
        env: OrtEnvironment,
        session: OrtSession,
        inName: String,
        rawFrame16k: ShortArray
    ): ShortArray? {
        return try {
            val inputFloat16k = FloatArray(rawFrame16k.size) { i -> rawFrame16k[i] / 32768.0f }
            val modelInput = if (modelSampleRate == 48_000) {
                upsample16kTo48k(inputFloat16k)
            } else {
                inputFloat16k
            }

            val shape = longArrayOf(1L, modelInput.size.toLong())
            OnnxTensor.createTensor(env, FloatBuffer.wrap(modelInput), shape).use { tensor ->
                session.run(mapOf(inName to tensor)).use { results ->
                    val outVal = results[0].value
                    val outFloats = flattenFloatOutput(outVal) ?: return null
                    val out16k = if (modelSampleRate == 48_000 && outFloats.size >= rawFrame16k.size * 2) {
                        downsample48kTo16k(outFloats, rawFrame16k.size)
                    } else {
                        outFloats
                    }
                    ShortArray(rawFrame16k.size) { i ->
                        val v = if (i < out16k.size) out16k[i] else 0f
                        (v.coerceIn(-1f, 1f) * 32767f).roundToInt().toShort()
                    }
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun applyHighPassFallbackLocked(rawFrame: ShortArray): ShortArray {
        // Gentle ~100 Hz first-order high-pass filter at 16 kHz to suppress cafeteria rumble/AC hum
        val alpha = 0.96f
        val out = ShortArray(rawFrame.size)
        for (i in rawFrame.indices) {
            val x = rawFrame[i].toFloat()
            val y = alpha * (hpPrevOut + x - hpPrevIn)
            hpPrevIn = x
            hpPrevOut = y
            out[i] = y.coerceIn(-32768f, 32767f).roundToInt().toShort()
        }
        return out
    }

    private fun blendPcm(dry: ShortArray, wet: ShortArray, wetMix: Float): ShortArray {
        val dryMix = 1f - wetMix
        return ShortArray(dry.size) { i ->
            val mixed = dry[i] * dryMix + wet[i] * wetMix
            mixed.coerceIn(-32768f, 32767f).roundToInt().toShort()
        }
    }

    private fun upsample16kTo48k(src: FloatArray): FloatArray {
        if (src.isEmpty()) return FloatArray(0)
        val out = FloatArray(src.size * 3)
        for (i in src.indices) {
            val a = src[i]
            val b = if (i + 1 < src.size) src[i + 1] else a
            val base = i * 3
            out[base] = a
            out[base + 1] = a + (b - a) * (1f / 3f)
            out[base + 2] = a + (b - a) * (2f / 3f)
        }
        return out
    }

    private fun downsample48kTo16k(src: FloatArray, targetLen: Int): FloatArray {
        val out = FloatArray(targetLen)
        for (i in 0 until targetLen) {
            val base = i * 3
            if (base + 2 < src.size) {
                out[i] = (src[base] + src[base + 1] + src[base + 2]) * (1f / 3f)
            } else if (base < src.size) {
                out[i] = src[base]
            }
        }
        return out
    }

    private fun flattenFloatOutput(value: Any?): FloatArray? {
        return when (value) {
            is FloatArray -> value
            is Array<*> -> {
                val first = value.firstOrNull()
                when (first) {
                    is FloatArray -> first
                    is Array<*> -> (first.firstOrNull() as? FloatArray)
                    else -> null
                }
            }
            else -> null
        }
    }

    private fun findSideloadedModelFile(): File? {
        val roots = listOfNotNull(
            File(appContext.filesDir, "models"),
            appContext.getExternalFilesDir("models")
        )
        val candidates = listOf(
            "deepfilternet3.onnx",
            "deepfilternet3_16k.onnx",
            "dfn3.onnx",
            "denoiser.onnx",
            "deepfilternet3/model.onnx"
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
        const val BACKEND_DFN3_ONNX = "deepfilternet3_onnx"
        const val BACKEND_HIGHPASS_FALLBACK = "highpass_fallback"
        const val BACKEND_PASSTHROUGH = "passthrough"
    }
}
