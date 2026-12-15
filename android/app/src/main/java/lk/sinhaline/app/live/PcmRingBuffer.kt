package lk.sinhaline.app.live

/**
 * Thread-safe rolling ring buffer for 16 kHz mono 16-bit PCM audio.
 * Default capacity is 15 seconds (240,000 samples ≈ 480 KB) so "Catch That"
 * can freeze and process the last 15 seconds on demand even if VAD missed quiet speech.
 */
class PcmRingBuffer(
    val sampleRate: Int = DEFAULT_SAMPLE_RATE,
    capacitySeconds: Int = DEFAULT_CAPACITY_SECONDS
) {
    private val capacitySamples: Int = (sampleRate * capacitySeconds).coerceAtLeast(sampleRate)
    private val buffer = ShortArray(capacitySamples)
    private var writePos = 0
    private var totalWritten: Long = 0L
    private val lock = Any()

    fun write(samples: ShortArray, count: Int = samples.size) {
        if (count <= 0) return
        val len = count.coerceAtMost(samples.size)
        synchronized(lock) {
            if (len >= capacitySamples) {
                val srcOffset = len - capacitySamples
                System.arraycopy(samples, srcOffset, buffer, 0, capacitySamples)
                writePos = 0
                totalWritten += len
                return
            }

            val firstChunk = (capacitySamples - writePos).coerceAtMost(len)
            System.arraycopy(samples, 0, buffer, writePos, firstChunk)
            val remaining = len - firstChunk
            if (remaining > 0) {
                System.arraycopy(samples, firstChunk, buffer, 0, remaining)
            }
            writePos = (writePos + len) % capacitySamples
            totalWritten += len
        }
    }

    /**
     * Returns a contiguous chronological copy of up to the last [seconds] of raw PCM samples.
     */
    fun snapshotLastSeconds(seconds: Int = DEFAULT_CAPACITY_SECONDS): ShortArray {
        val requestedSamples = (seconds.coerceAtLeast(1) * sampleRate).coerceAtMost(capacitySamples)
        synchronized(lock) {
            val available = totalWritten.coerceAtMost(capacitySamples.toLong()).toInt()
            val toCopy = requestedSamples.coerceAtMost(available)
            if (toCopy <= 0) return ShortArray(0)

            val out = ShortArray(toCopy)
            val startPos = (writePos - toCopy + capacitySamples) % capacitySamples
            val firstChunk = (capacitySamples - startPos).coerceAtMost(toCopy)
            System.arraycopy(buffer, startPos, out, 0, firstChunk)
            val remaining = toCopy - firstChunk
            if (remaining > 0) {
                System.arraycopy(buffer, 0, out, firstChunk, remaining)
            }
            return out
        }
    }

    fun bufferedDurationMs(): Long {
        synchronized(lock) {
            val available = totalWritten.coerceAtMost(capacitySamples.toLong())
            return (available * 1000L) / sampleRate
        }
    }

    fun clear() {
        synchronized(lock) {
            buffer.fill(0)
            writePos = 0
            totalWritten = 0L
        }
    }

    companion object {
        const val DEFAULT_SAMPLE_RATE = 16_000
        const val DEFAULT_CAPACITY_SECONDS = 15
    }
}
