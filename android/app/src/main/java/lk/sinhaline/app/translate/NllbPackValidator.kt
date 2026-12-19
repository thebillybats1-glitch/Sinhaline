package lk.sinhaline.app.translate

import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.zip.ZipInputStream
import org.json.JSONObject

/**
 * Validates NLLB-200 ONNX model packs (folder or `.zip`).
 *
 * A valid pack MUST contain:
 * - `pack.json` with `name`, `version`, `languages`, and `runtime: "nllb-onnx"`
 * - `encoder_model.onnx`
 * - `decoder_model_merged_int8.onnx` or `decoder_model_merged.onnx` (preferred Phase B.5 Approach A)
 * - Tokenizer file: `sentencepiece.bpe.spm.fb` (preferred SentencePiece Lite) or `sentencepiece.bpe.model`
 *
 * Bare `.onnx` files and malformed/incomplete packs are rejected with clear error messages.
 */
object NllbPackValidator {

    private const val TAG = "NllbPackValidator"
    const val PACK_MANIFEST_NAME = "pack.json"
    const val EXPECTED_RUNTIME = "nllb-onnx"

    data class ValidatedPack(
        val packDir: File,
        val name: String,
        val version: String,
        val runtime: String,
        val languages: List<String>,
        val encoderFile: File,
        val mergedDecoderFile: File,
        val tokenizerFile: File,
        val externalDataFiles: List<File> = emptyList()
    )

    data class PackValidationResult(
        val valid: Boolean,
        val pack: ValidatedPack? = null,
        val errorMessage: String? = null
    )

    /**
     * Validates an already-extracted pack directory on disk.
     */
    fun validateDirectory(packDir: File): PackValidationResult {
        if (!packDir.exists() || !packDir.isDirectory) {
            return PackValidationResult(
                false,
                errorMessage = "NLLB ONNX requires a model pack folder or .zip (containing pack.json, encoder, merged decoder, and tokenizer). Bare files are not supported."
            )
        }

        val packJsonFile = File(packDir, PACK_MANIFEST_NAME)
        if (!packJsonFile.exists() || !packJsonFile.isFile || packJsonFile.length() <= 0L) {
            return PackValidationResult(
                false,
                errorMessage = "Invalid NLLB pack '${packDir.name}': missing $PACK_MANIFEST_NAME."
            )
        }

        val json = try {
            JSONObject(packJsonFile.readText(Charsets.UTF_8))
        } catch (e: Exception) {
            Log.e(TAG, "Malformed pack.json in ${packDir.absolutePath}: ${e.message}", e)
            return PackValidationResult(
                false,
                errorMessage = "Invalid NLLB pack '${packDir.name}': malformed $PACK_MANIFEST_NAME (${e.message})."
            )
        }

        val name = json.optString("name", "").trim()
        val version = json.optString("version", "").trim()
        val runtime = json.optString("runtime", "").trim()
        val langsArray = json.optJSONArray("languages")
        val languages = mutableListOf<String>()
        if (langsArray != null) {
            for (i in 0 until langsArray.length()) {
                val lang = langsArray.optString(i, "").trim()
                if (lang.isNotEmpty()) languages.add(lang)
            }
        }

        if (name.isEmpty()) {
            return PackValidationResult(false, errorMessage = "Invalid pack.json: 'name' is required.")
        }
        if (version.isEmpty()) {
            return PackValidationResult(false, errorMessage = "Invalid pack.json: 'version' is required.")
        }
        if (runtime != EXPECTED_RUNTIME) {
            return PackValidationResult(
                false,
                errorMessage = "Invalid pack.json: expected runtime '$EXPECTED_RUNTIME', found '$runtime'."
            )
        }
        if (languages.isEmpty()) {
            return PackValidationResult(false, errorMessage = "Invalid pack.json: 'languages' list is empty.")
        }

        val encoderFile = File(packDir, "encoder_model.onnx")
        if (!encoderFile.exists() || !encoderFile.isFile || encoderFile.length() <= 0L) {
            return PackValidationResult(
                false,
                errorMessage = "Invalid NLLB pack '$name': missing encoder_model.onnx."
            )
        }

        val mergedDecoderCandidates = listOf(
            File(packDir, "decoder_model_merged_int8.onnx"),
            File(packDir, "decoder_model_merged.onnx")
        )
        val mergedDecoderFile = mergedDecoderCandidates.firstOrNull {
            it.exists() && it.isFile && it.length() > 0L
        } ?: return PackValidationResult(
            false,
            errorMessage = "Invalid NLLB pack '$name': missing decoder_model_merged_int8.onnx (or decoder_model_merged.onnx)."
        )

        val tokenizerCandidates = listOf(
            File(packDir, "sentencepiece.bpe.spm.fb"),
            File(packDir, "sentencepiece.bpe.model")
        )
        val tokenizerFile = tokenizerCandidates.firstOrNull {
            it.exists() && it.isFile && it.length() > 0L
        } ?: return PackValidationResult(
            false,
            errorMessage = "Invalid NLLB pack '$name': missing tokenizer file (sentencepiece.bpe.spm.fb or sentencepiece.bpe.model)."
        )

        val externalDataFiles = mutableListOf<File>()
        val extArray = json.optJSONArray("externalData")
        if (extArray != null) {
            for (i in 0 until extArray.length()) {
                val relName = extArray.optString(i, "").trim().replace('\\', '/')
                if (relName.isEmpty() || relName.contains("..") || relName.startsWith("/")) {
                    return PackValidationResult(
                        false,
                        errorMessage = "Invalid pack.json: unsafe externalData entry '$relName'."
                    )
                }
                val extFile = File(packDir, relName)
                if (!extFile.exists() || !extFile.isFile || extFile.length() <= 0L) {
                    return PackValidationResult(
                        false,
                        errorMessage = "Invalid NLLB pack '$name': missing external data file '$relName'."
                    )
                }
                externalDataFiles.add(extFile)
            }
        } else {
            val sharedEmbed = File(packDir, "shared_embed.onnx_data")
            if (sharedEmbed.exists() && sharedEmbed.isFile && sharedEmbed.length() > 0L) {
                externalDataFiles.add(sharedEmbed)
            }
        }

        return PackValidationResult(
            valid = true,
            pack = ValidatedPack(
                packDir = packDir,
                name = name,
                version = version,
                runtime = runtime,
                languages = languages,
                encoderFile = encoderFile,
                mergedDecoderFile = mergedDecoderFile,
                tokenizerFile = tokenizerFile,
                externalDataFiles = externalDataFiles
            )
        )
    }

    /**
     * Safely extracts a `.zip` NLLB model pack into [targetDir] (blocking Zip Slip traversal)
     * and validates the extracted contents. Deletes [targetDir] on failure.
     */
    fun extractAndValidateZip(zipFile: File, targetDir: File): PackValidationResult {
        if (!zipFile.exists() || !zipFile.isFile || zipFile.length() <= 0L) {
            return PackValidationResult(false, errorMessage = "Pack archive does not exist or is empty: ${zipFile.name}")
        }
        val lowerName = zipFile.name.lowercase(Locale.US)
        if (!lowerName.endsWith(".zip")) {
            return PackValidationResult(
                false,
                errorMessage = "Rejected '${zipFile.name}': NLLB ONNX models must be imported as a .zip pack containing pack.json, encoder, merged decoder, and tokenizer. Bare files are not accepted."
            )
        }

        if (targetDir.exists()) {
            targetDir.deleteRecursively()
        }
        targetDir.mkdirs()

        try {
            val canonicalRoot = targetDir.canonicalPath + File.separator
            var extractedAny = false
            ZipInputStream(zipFile.inputStream().buffered()).use { zis ->
                val buffer = ByteArray(64 * 1024)
                while (true) {
                    val entry = zis.nextEntry ?: break
                    val entryName = entry.name.replace('\\', '/').trimStart('/')
                    if (entryName.isEmpty() || entryName.contains("..")) {
                        throw SecurityException("Unsafe path in NLLB pack zip: ${entry.name}")
                    }
                    // Flatten a single top-level folder if present
                    val outFile = File(targetDir, entryName)
                    if (!outFile.canonicalPath.startsWith(canonicalRoot) &&
                        outFile.canonicalPath != targetDir.canonicalPath
                    ) {
                        throw SecurityException("Zip Slip blocked for entry: ${entry.name}")
                    }
                    if (entry.isDirectory) {
                        outFile.mkdirs()
                    } else {
                        outFile.parentFile?.mkdirs()
                        FileOutputStream(outFile).use { fos ->
                            while (true) {
                                val read = zis.read(buffer)
                                if (read < 0) break
                                if (read > 0) fos.write(buffer, 0, read)
                            }
                            fos.flush()
                        }
                        extractedAny = true
                    }
                    zis.closeEntry()
                }
            }
            if (!extractedAny) {
                targetDir.deleteRecursively()
                return PackValidationResult(false, errorMessage = "Rejected '${zipFile.name}': zip archive is empty.")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to extract NLLB pack zip ${zipFile.name}: ${e.message}", e)
            targetDir.deleteRecursively()
            return PackValidationResult(false, errorMessage = "Failed to extract NLLB pack '${zipFile.name}': ${e.message}")
        }

        // If the zip wrapped everything inside one top-level folder, validate that folder
        val directResult = validateDirectory(targetDir)
        if (directResult.valid) return directResult

        val subdirs = targetDir.listFiles()?.filter { it.isDirectory }.orEmpty()
        if (subdirs.size == 1 && !File(targetDir, PACK_MANIFEST_NAME).exists()) {
            val nestedResult = validateDirectory(subdirs[0])
            if (nestedResult.valid) {
                // Move nested files up to targetDir for consistent path layout
                subdirs[0].listFiles()?.forEach { child ->
                    child.renameTo(File(targetDir, child.name))
                }
                subdirs[0].deleteRecursively()
                return validateDirectory(targetDir)
            }
        }

        targetDir.deleteRecursively()
        return directResult
    }
}
