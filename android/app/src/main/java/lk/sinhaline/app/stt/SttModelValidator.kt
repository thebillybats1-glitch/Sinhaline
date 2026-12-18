package lk.sinhaline.app.stt

import java.io.File
import java.io.FileInputStream
import java.util.Locale
import java.util.zip.ZipFile

/**
 * Binary header / magic-byte validator for offline Whisper STT model files.
 *
 * Prevents raw PyTorch checkpoints (ZIP/pickle, e.g. `pytorch_model.bin`),
 * Hugging Face safetensors, HTML error pages, or truncated files from being
 * accepted as `whisper.cpp` GGML/GGUF models.
 */
object SttModelValidator {

    private const val MIN_VALID_MODEL_BYTES = 1024L * 1024L // 1 MB

    data class ValidationResult(
        val valid: Boolean,
        val format: String? = null,
        val errorMessage: String? = null
    )

    fun validate(file: File, filename: String = file.name): ValidationResult {
        if (!file.exists()) {
            return ValidationResult(false, errorMessage = "Model file '$filename' does not exist.")
        }

        // Directories are handled separately as sherpa-onnx Whisper ONNX triads
        if (file.isDirectory) {
            return ValidationResult(true, format = "sherpa-onnx-dir")
        }

        val size = file.length()
        if (size < MIN_VALID_MODEL_BYTES) {
            return ValidationResult(
                false,
                errorMessage = "Rejected '$filename': file is too small (${size} bytes) to be a valid Whisper model."
            )
        }

        val header = ByteArray(16)
        val bytesRead = try {
            FileInputStream(file).use { it.read(header) }
        } catch (e: Exception) {
            return ValidationResult(
                false,
                errorMessage = "Could not inspect header of '$filename': ${e.message}"
            )
        }
        if (bytesRead < 8) {
            return ValidationResult(
                false,
                errorMessage = "Rejected '$filename': file header is truncated."
            )
        }

        // 1. Check valid whisper.cpp GGML magic (little-endian 0x67676d6c = "lmgg", plus legacy ggmf/ggjt)
        if (isGgmlMagic(header)) {
            return ValidationResult(true, format = "whisper-ggml")
        }

        // 2. Check valid GGUF magic ("GGUF" = 47 47 55 46)
        if (isGgufMagic(header)) {
            return ValidationResult(true, format = "whisper-gguf")
        }

        // 3. Detect HTML / JSON error pages from gated or broken download URLs
        val asciiHead = String(header, 0, bytesRead, Charsets.ISO_8859_1).trimStart()
        if (asciiHead.startsWith("<!DOCTYPE", ignoreCase = true) ||
            asciiHead.startsWith("<html", ignoreCase = true) ||
            asciiHead.startsWith("{\"error", ignoreCase = true)
        ) {
            return ValidationResult(
                false,
                errorMessage = "Rejected '$filename': downloaded file is an HTML/JSON error page, not a Whisper binary. Verify the direct download URL."
            )
        }

        // 4. Detect ZIP archive (most commonly a raw PyTorch checkpoint like pytorch_model.bin)
        val b0 = header[0].toInt() and 0xFF
        val b1 = header[1].toInt() and 0xFF
        val b2 = header[2].toInt() and 0xFF
        val b3 = header[3].toInt() and 0xFF
        if (b0 == 0x50 && b1 == 0x4B && b2 == 0x03 && b3 == 0x04) {
            val isPyTorchZip = looksLikePyTorchZip(file)
            return if (isPyTorchZip || filename.lowercase(Locale.US).contains("pytorch")) {
                ValidationResult(
                    false,
                    errorMessage = "Rejected '$filename': this is a raw PyTorch checkpoint (ZIP/pickle), not a whisper.cpp GGML/GGUF binary. Convert it with whisper.cpp or import a quantized ggml-sinhaspeech-small-q5_1.bin file."
                )
            } else {
                ValidationResult(
                    false,
                    errorMessage = "Rejected '$filename': ZIP archives are not valid whisper.cpp .bin/.gguf binaries. Import a quantized GGML/GGUF file (e.g., ggml-sinhaspeech-small-q5_1.bin)."
                )
            }
        }

        // 5. Detect legacy Python/PyTorch pickle header (0x80 0x02..0x05)
        if (b0 == 0x80 && b1 in 0x02..0x05) {
            return ValidationResult(
                false,
                errorMessage = "Rejected '$filename': this is a raw PyTorch pickle checkpoint, not a whisper.cpp GGML/GGUF binary."
            )
        }

        // 6. Detect Hugging Face safetensors (8-byte LE header length followed by JSON '{')
        if (looksLikeSafetensors(file, header)) {
            return ValidationResult(
                false,
                errorMessage = "Rejected '$filename': Hugging Face .safetensors checkpoints cannot run directly in whisper.cpp. Convert to GGML/GGUF first."
            )
        }

        return ValidationResult(
            false,
            errorMessage = "Rejected '$filename': unrecognized binary header (expected whisper.cpp GGML 'lmgg' or 'GGUF' magic bytes)."
        )
    }

    private fun isGgmlMagic(header: ByteArray): Boolean {
        val m0 = header[0].toInt() and 0xFF
        val m1 = header[1].toInt() and 0xFF
        val m2 = header[2].toInt() and 0xFF
        val m3 = header[3].toInt() and 0xFF
        // "lmgg" (0x67676d6c LE)
        if (m0 == 0x6C && m1 == 0x6D && m2 == 0x67 && m3 == 0x67) return true
        // "fmgg" (ggmf)
        if (m0 == 0x66 && m1 == 0x6D && m2 == 0x67 && m3 == 0x67) return true
        // "tjgg" (ggjt)
        if (m0 == 0x74 && m1 == 0x6A && m2 == 0x67 && m3 == 0x67) return true
        return false
    }

    private fun isGgufMagic(header: ByteArray): Boolean {
        return header[0] == 'G'.code.toByte() &&
            header[1] == 'G'.code.toByte() &&
            header[2] == 'U'.code.toByte() &&
            header[3] == 'F'.code.toByte()
    }

    private fun looksLikePyTorchZip(file: File): Boolean {
        return try {
            ZipFile(file).use { zip ->
                val entries = zip.entries()
                var checked = 0
                while (entries.hasMoreElements() && checked < 20) {
                    val name = entries.nextElement().name.lowercase(Locale.US)
                    if (name.endsWith("data.pkl") ||
                        name.endsWith("/version") ||
                        name.contains("pytorch") ||
                        name.contains("archive/")
                    ) {
                        return true
                    }
                    checked++
                }
                false
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun looksLikeSafetensors(file: File, header: ByteArray): Boolean {
        var jsonLen = 0L
        for (i in 0 until 8) {
            jsonLen = jsonLen or ((header[i].toLong() and 0xFFL) shl (i * 8))
        }
        if (jsonLen < 2L || jsonLen > 100L * 1024L * 1024L || jsonLen >= file.length()) {
            return false
        }
        return header.size > 8 && header[8] == '{'.code.toByte()
    }
}
