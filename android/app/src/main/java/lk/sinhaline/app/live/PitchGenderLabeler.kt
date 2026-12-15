package lk.sinhaline.app.live

import kotlin.math.sqrt

enum class PitchGenderBucket {
    MALE,
    FEMALE,
    UNKNOWN
}

data class PitchGenderEstimate(
    val medianF0Hz: Float?,
    val bucket: PitchGenderBucket,
    val voicedFrameCount: Int
)

/**
 * Lightweight YIN / cumulative-mean-normalized difference (CMNDF) pitch estimator
 * operating on 16 kHz mono PCM16 voiced frames to auto-assign human-readable
 * speaker labels ("Male 1/2", "Female 1/2", fallback "Speaker N").
 */
class PitchGenderLabeler(
    private val sampleRate: Int = 16_000
) {
    private var maleCount = 0
    private var femaleCount = 0
    private var unknownCount = 0

    @Synchronized
    fun reset() {
        maleCount = 0
        femaleCount = 0
        unknownCount = 0
    }

    /**
     * Estimates median F0 across voiced frames and assigns the next sequential label
     * for that gender bucket.
     */
    @Synchronized
    fun assignNextLabel(pcm: ShortArray): Pair<String, PitchGenderEstimate> {
        val estimate = estimatePitchAndGender(pcm)
        val label = when (estimate.bucket) {
            PitchGenderBucket.MALE -> {
                maleCount += 1
                "Male $maleCount"
            }
            PitchGenderBucket.FEMALE -> {
                femaleCount += 1
                "Female $femaleCount"
            }
            PitchGenderBucket.UNKNOWN -> {
                unknownCount += 1
                "Speaker $unknownCount"
            }
        }
        return label to estimate
    }

    fun estimatePitchAndGender(pcm: ShortArray): PitchGenderEstimate {
        val f0Values = mutableListOf<Float>()
        val frameSize = (sampleRate * FRAME_MS) / 1000 // 320 samples @ 16 kHz
        val hopSize = (sampleRate * HOP_MS) / 1000 // 160 samples @ 16 kHz
        if (pcm.size < frameSize) {
            return PitchGenderEstimate(null, PitchGenderBucket.UNKNOWN, 0)
        }

        val minLag = (sampleRate / MAX_F0_HZ).toInt().coerceAtLeast(2)
        val maxLag = (sampleRate / MIN_F0_HZ).toInt().coerceAtMost(frameSize / 2)
        if (maxLag <= minLag) {
            return PitchGenderEstimate(null, PitchGenderBucket.UNKNOWN, 0)
        }

        val diff = FloatArray(maxLag + 1)
        val cmndf = FloatArray(maxLag + 1)
        val frame = FloatArray(frameSize)

        var start = 0
        while (start + frameSize <= pcm.size) {
            var sumSq = 0.0
            for (i in 0 until frameSize) {
                val s = pcm[start + i] / 32768.0f
                frame[i] = s
                sumSq += s * s
            }
            val rms = sqrt(sumSq / frameSize)
            if (rms >= VOICED_RMS_THRESHOLD) {
                val f0 = estimateFrameF0Yin(frame, minLag, maxLag, diff, cmndf)
                if (f0 != null && f0 in MIN_F0_HZ..MAX_F0_HZ) {
                    f0Values.add(f0)
                }
            }
            start += hopSize
        }

        if (f0Values.size < MIN_VOICED_FRAMES) {
            return PitchGenderEstimate(null, PitchGenderBucket.UNKNOWN, f0Values.size)
        }

        f0Values.sort()
        val mid = f0Values.size / 2
        val median = if (f0Values.size % 2 == 1) {
            f0Values[mid]
        } else {
            (f0Values[mid - 1] + f0Values[mid]) * 0.5f
        }

        val bucket = classifyBucket(median)
        return PitchGenderEstimate(median, bucket, f0Values.size)
    }

    private fun estimateFrameF0Yin(
        frame: FloatArray,
        minLag: Int,
        maxLag: Int,
        diff: FloatArray,
        cmndf: FloatArray
    ): Float? {
        val windowLen = frame.size - maxLag
        if (windowLen <= 0) return null

        diff[0] = 0f
        cmndf[0] = 1f
        var runningSum = 0f

        for (tau in 1..maxLag) {
            var d = 0f
            for (i in 0 until windowLen) {
                val delta = frame[i] - frame[i + tau]
                d += delta * delta
            }
            diff[tau] = d
            runningSum += d
            cmndf[tau] = if (runningSum > 1e-9f) (d * tau) / runningSum else 1f
        }

        var bestTau = -1
        var tau = minLag
        while (tau <= maxLag) {
            if (cmndf[tau] < YIN_THRESHOLD) {
                while (tau + 1 <= maxLag && cmndf[tau + 1] < cmndf[tau]) {
                    tau += 1
                }
                bestTau = tau
                break
            }
            tau += 1
        }

        if (bestTau < 0) return null

        // Parabolic interpolation around bestTau for smoother F0 estimate
        val refinedTau = if (bestTau in (minLag + 1) until maxLag) {
            val s0 = cmndf[bestTau - 1]
            val s1 = cmndf[bestTau]
            val s2 = cmndf[bestTau + 1]
            val denom = 2f * (2f * s1 - s2 - s0)
            if (kotlin.math.abs(denom) > 1e-6f) {
                bestTau + (s2 - s0) / denom
            } else {
                bestTau.toFloat()
            }
        } else {
            bestTau.toFloat()
        }

        if (refinedTau <= 0f) return null
        return sampleRate.toFloat() / refinedTau
    }

    companion object {
        private const val FRAME_MS = 20
        private const val HOP_MS = 10
        private const val MIN_F0_HZ = 70f
        private const val MAX_F0_HZ = 350f
        private const val VOICED_RMS_THRESHOLD = 0.012
        private const val YIN_THRESHOLD = 0.20f
        private const val MIN_VOICED_FRAMES = 3

        private const val MALE_MIN_HZ = 75f
        private const val MALE_MAX_HZ = 165f
        private const val FEMALE_MIN_HZ = 175f
        private const val FEMALE_MAX_HZ = 320f

        fun classifyBucket(medianF0Hz: Float?): PitchGenderBucket {
            if (medianF0Hz == null) return PitchGenderBucket.UNKNOWN
            return when {
                medianF0Hz in MALE_MIN_HZ..MALE_MAX_HZ -> PitchGenderBucket.MALE
                medianF0Hz in FEMALE_MIN_HZ..FEMALE_MAX_HZ -> PitchGenderBucket.FEMALE
                else -> PitchGenderBucket.UNKNOWN
            }
        }
    }
}
