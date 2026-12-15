package lk.sinhaline.app.live

import android.content.Context
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class VaultCleanupResult(
    val deletedClips: Int,
    val freedBytes: Long,
    val remainingBytes: Long
)

/**
 * Manages app-private storage of unprocessed (pre-denoised) 16 kHz mono 16-bit PCM WAV clips
 * under `context.filesDir/vault/audio/<utterance_id>.wav`.
 *
 * Auto-cleanup evicts oldest unverified clips when storage limits are exceeded while
 * strictly protecting clips marked `verified` or `edited`.
 */
class RawWavVault(context: Context) {

    private val audioDir: File = File(context.applicationContext.filesDir, VAULT_AUDIO_SUBDIR).apply {
        if (!exists()) {
            mkdirs()
        }
    }

    fun getAudioDir(): File = audioDir

    fun saveRawPcmAsWav(
        utteranceId: String,
        pcmSamples: ShortArray,
        sampleRate: Int = PcmRingBuffer.DEFAULT_SAMPLE_RATE
    ): File {
        val safeId = utteranceId.replace(Regex("[^a-zA-Z0-9._-]"), "_")
        val target = File(audioDir, "$safeId.wav")
        val wavBytes = encodePcm16ToWavBytes(pcmSamples, sampleRate)
        FileOutputStream(target).use { fos ->
            fos.write(wavBytes)
            fos.flush()
        }
        return target
    }

    fun deleteWav(path: String): Long {
        if (path.isBlank()) return 0L
        val file = File(path)
        if (!file.exists()) return 0L
        val size = file.length()
        return if (file.delete()) size else 0L
    }

    fun totalVaultBytes(): Long {
        return audioDir.listFiles()
            ?.filter { it.isFile && it.name.endsWith(".wav") }
            ?.sumOf { it.length() }
            ?: 0L
    }

    /**
     * Enforces storage limits by deleting the oldest unverified clips first.
     * Clips with status `verified` or `edited` are never deleted by auto-cleanup.
     */
    fun enforceStorageBudget(
        store: UtteranceVaultStore,
        maxBytes: Long = DEFAULT_MAX_VAULT_BYTES,
        maxUnverifiedClips: Int = DEFAULT_MAX_UNVERIFIED_CLIPS
    ): VaultCleanupResult {
        var currentBytes = totalVaultBytes()
        var unverifiedCount = store.countUnverifiedClips()
        if (currentBytes <= maxBytes && unverifiedCount <= maxUnverifiedClips) {
            return VaultCleanupResult(
                deletedClips = 0,
                freedBytes = 0L,
                remainingBytes = currentBytes
            )
        }

        var deletedClips = 0
        var freedBytes = 0L

        val candidates = store.getUnverifiedOldestClips(limit = 200)
        for (clip in candidates) {
            if (currentBytes <= maxBytes && unverifiedCount <= maxUnverifiedClips) {
                break
            }
            if (UtteranceVaultStore.isProtectedStatus(clip.verificationStatus)) {
                continue
            }
            val freed = deleteWav(clip.rawWavPath)
            store.deleteClip(clip.id)
            deletedClips++
            freedBytes += freed
            currentBytes = (currentBytes - freed).coerceAtLeast(0L)
            unverifiedCount = (unverifiedCount - 1).coerceAtLeast(0)
        }

        return VaultCleanupResult(
            deletedClips = deletedClips,
            freedBytes = freedBytes,
            remainingBytes = totalVaultBytes()
        )
    }

    companion object {
        private const val VAULT_AUDIO_SUBDIR = "vault/audio"
        const val DEFAULT_MAX_VAULT_BYTES: Long = 250L * 1024L * 1024L // 250 MB
        const val DEFAULT_MAX_UNVERIFIED_CLIPS: Int = 500

        /**
         * Encodes 16-bit signed mono PCM samples into a standard 44-byte header RIFF/WAVE ByteArray.
         */
        fun encodePcm16ToWavBytes(
            pcmSamples: ShortArray,
            sampleRate: Int = PcmRingBuffer.DEFAULT_SAMPLE_RATE
        ): ByteArray {
            val numChannels = 1
            val bitsPerSample = 16
            val bytesPerSample = bitsPerSample / 8
            val blockAlign = numChannels * bytesPerSample
            val byteRate = sampleRate * blockAlign
            val dataSize = pcmSamples.size * bytesPerSample
            val totalSize = 44 + dataSize

            val baos = ByteArrayOutputStream(totalSize)
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray(Charsets.US_ASCII))
            header.putInt(36 + dataSize)
            header.put("WAVE".toByteArray(Charsets.US_ASCII))
            header.put("fmt ".toByteArray(Charsets.US_ASCII))
            header.putInt(16) // PCM fmt chunk size
            header.putShort(1) // PCM linear
            header.putShort(numChannels.toShort())
            header.putInt(sampleRate)
            header.putInt(byteRate)
            header.putShort(blockAlign.toShort())
            header.putShort(bitsPerSample.toShort())
            header.put("data".toByteArray(Charsets.US_ASCII))
            header.putInt(dataSize)
            baos.write(header.array())

            val pcmBuf = ByteBuffer.allocate(dataSize).order(ByteOrder.LITTLE_ENDIAN)
            for (sample in pcmSamples) {
                pcmBuf.putShort(sample)
            }
            baos.write(pcmBuf.array())
            return baos.toByteArray()
        }
    }
}
