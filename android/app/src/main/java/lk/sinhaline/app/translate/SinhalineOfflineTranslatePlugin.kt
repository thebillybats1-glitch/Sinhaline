package lk.sinhaline.app.translate

import android.app.Activity
import android.content.ComponentCallbacks2
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.result.ActivityResult
import com.getcapacitor.JSArray
import com.getcapacitor.JSObject
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.ActivityCallback
import com.getcapacitor.annotation.CapacitorPlugin
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import lk.sinhaline.app.stt.SinhalineOfflineSttPlugin

/**
 * Pluggable native runtime interface for Layer 2 offline translation models.
 * Wire either ONNX Runtime Mobile / CTranslate2 (NLLB-200-distilled-600M) or
 * llama.cpp JNI (fine-tuned Singlish/Sinhala GGUF) without changing TypeScript code.
 */
interface NativeTranslateBackend {
    val runtimeId: String
    fun isLinked(): Boolean
    fun load(modelPath: String): Boolean
    fun unload()
    fun translate(
        text: String,
        sourceLang: String,
        targetLang: String,
        register: String?,
        contextPrompt: String?
    ): String
}

/**
 * Capacitor Android plugin for pluggable on-device Sinhala <-> English translation
 * (NLLB-200 INT8 or quantized GGUF) reading models from `context.filesDir/models/`
 * via the shared `manifest.json`.
 */
@CapacitorPlugin(name = "SinhalineOfflineTranslate")
class SinhalineOfflineTranslatePlugin : Plugin() {

    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val downloadCancelled = AtomicBoolean(false)

    private val backends: MutableMap<String, NativeTranslateBackend> = mutableMapOf()

    @Volatile
    private var loadedModelId: String? = null

    @Volatile
    private var loadedFilename: String? = null

    @Volatile
    private var loadedRuntime: String? = null

    override fun load() {
        super.load()
        try {
            registerBackend(LiteRtLmTranslateBackend(context))
        } catch (_: Exception) {
            // Keep plugin usable even if context is unavailable during early initialization
        }
    }

    /**
     * Register a compiled native translation backend (e.g. `nllb-onnx`, `nllb-ct2`, `gguf-llm`, `litert-lm`)
     * once linked in `android/app/build.gradle` / CMake on your main PC.
     */
    fun registerBackend(backend: NativeTranslateBackend) {
        if (backend.isLinked()) {
            backends[backend.runtimeId] = backend
        }
    }

    private fun getModelsDir(): File {
        val dir = File(context.filesDir, MODELS_SUBDIR)
        if (!dir.exists()) {
            dir.mkdirs()
        }
        return dir
    }

    private fun getManifestFile(): File = File(getModelsDir(), MANIFEST_FILENAME)

    private fun isSafeFilename(raw: String?): Boolean {
        val name = raw?.trim() ?: return false
        if (name.isEmpty() || name == "." || name == "..") return false
        if (name.contains("..") || name.contains("/") || name.contains("\\")) return false
        return SAFE_FILENAME_REGEX.matches(name)
    }

    private fun sanitizePickedFilename(raw: String?): String {
        val fallback = "sinhaline-translate-${System.currentTimeMillis()}.gguf"
        val cleaned = raw?.trim()?.replace(Regex("[^a-zA-Z0-9._-]+"), "_") ?: return fallback
        return if (isSafeFilename(cleaned)) cleaned else fallback
    }

    @PluginMethod
    fun getStatus(call: PluginCall) {
        ioExecutor.execute {
            try {
                val modelsDir = getModelsDir()
                val manifestFile = getManifestFile()
                val manifestJson = synchronized(SinhalineOfflineSttPlugin.MANIFEST_LOCK) {
                    if (manifestFile.exists()) {
                        manifestFile.readText(Charsets.UTF_8)
                    } else {
                        ""
                    }
                }

                val installedFiles = JSArray()
                modelsDir.listFiles()
                    ?.filter { it.isFile && it.name != MANIFEST_FILENAME && !it.name.endsWith(".part") && !it.name.endsWith(".tmp") }
                    ?.sortedBy { it.name }
                    ?.forEach { file ->
                        val item = JSObject()
                        item.put("filename", file.name)
                        item.put("sizeBytes", file.length())
                        item.put("lastModifiedMs", file.lastModified())
                        installedFiles.put(item)
                    }

                val supportedRuntimes = JSArray()
                backends.keys.sorted().forEach { supportedRuntimes.put(it) }
                val ready = backends.isNotEmpty()

                val ret = JSObject()
                ret.put("supported", true)
                ret.put("nativeBackendReady", ready)
                ret.put("supportedRuntimes", supportedRuntimes)
                ret.put("modelsDir", modelsDir.absolutePath)
                ret.put("manifestJson", manifestJson)
                ret.put("installedFiles", installedFiles)
                ret.put("loadedModelId", loadedModelId)
                ret.put("loadedFilename", loadedFilename)
                ret.put("loadedRuntime", loadedRuntime)
                if (!ready) {
                    ret.put(
                        "backendNote",
                        "No native translation runtime (NLLB ONNX/CT2, llama.cpp GGUF, or LiteRT-LM) is linked in this APK yet. Layer 1 phrasebook + Singlish fallback remains active."
                    )
                }

                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to inspect offline translation storage: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun saveManifest(call: PluginCall) {
        val manifestJson = call.getString("manifestJson")
        if (manifestJson.isNullOrBlank()) {
            call.reject("manifestJson is required.")
            return
        }

        ioExecutor.execute {
            try {
                synchronized(SinhalineOfflineSttPlugin.MANIFEST_LOCK) {
                    val manifestFile = getManifestFile()
                    val tmpFile = File(getModelsDir(), "$MANIFEST_FILENAME.${UUID.randomUUID()}.tmp")
                    try {
                        tmpFile.writeText(manifestJson, Charsets.UTF_8)
                        if (manifestFile.exists()) {
                            manifestFile.delete()
                        }
                        if (!tmpFile.renameTo(manifestFile)) {
                            manifestFile.writeText(manifestJson, Charsets.UTF_8)
                        }
                    } finally {
                        if (tmpFile.exists()) {
                            tmpFile.delete()
                        }
                    }
                }
                val ret = JSObject()
                ret.put("ok", true)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to save manifest.json: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun cancelDownload(call: PluginCall) {
        downloadCancelled.set(true)
        val ret = JSObject()
        ret.put("cancelled", true)
        call.resolve(ret)
    }

    @PluginMethod
    fun downloadModel(call: PluginCall) {
        val urlStr = call.getString("url")?.trim()
        val filename = call.getString("filename")?.trim()
        val expectedSha256 = call.getString("expectedSha256")?.trim()?.lowercase(Locale.US)

        if (urlStr.isNullOrEmpty() || (!urlStr.startsWith("https://") && !urlStr.startsWith("http://"))) {
            call.reject("A valid HTTP/HTTPS model URL is required.")
            return
        }
        if (!isSafeFilename(filename)) {
            call.reject("Invalid model filename: $filename")
            return
        }

        downloadCancelled.set(false)

        ioExecutor.execute {
            val targetFile = File(getModelsDir(), filename!!)
            val partFile = File(getModelsDir(), "$filename.part")
            var conn: HttpURLConnection? = null

            try {
                if (downloadCancelled.get()) {
                    call.reject("Translation model download cancelled.")
                    return@execute
                }

                val existingBytes = if (partFile.exists() && partFile.isFile) partFile.length() else 0L
                val url = URL(urlStr)
                conn = (url.openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    instanceFollowRedirects = true
                    connectTimeout = 20_000
                    readTimeout = 60_000
                    if (existingBytes > 0L) {
                        setRequestProperty("Range", "bytes=$existingBytes-")
                    }
                }
                val code = conn.responseCode
                if (code !in 200..299 && code != HttpURLConnection.HTTP_PARTIAL) {
                    call.reject("Model download failed with HTTP $code.")
                    return@execute
                }

                val appendMode = (code == HttpURLConnection.HTTP_PARTIAL) && existingBytes > 0L
                val baseOffset = if (appendMode) existingBytes else 0L
                val contentLen = conn.contentLengthLong
                val totalBytes = if (contentLen > 0L) baseOffset + contentLen else -1L
                var downloaded = baseOffset
                var lastProgressAt = 0L

                if (downloaded > 0L) {
                    emitDownloadProgress(filename, downloaded, totalBytes)
                }

                conn.inputStream.use { input ->
                    FileOutputStream(partFile, appendMode).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        while (true) {
                            if (downloadCancelled.get()) {
                                output.flush()
                                throw DownloadCancelledException("Translation model download cancelled.")
                            }
                            val read = input.read(buffer)
                            if (read < 0) break
                            if (read == 0) continue
                            if (downloadCancelled.get()) {
                                output.flush()
                                throw DownloadCancelledException("Translation model download cancelled.")
                            }
                            output.write(buffer, 0, read)
                            downloaded += read

                            val now = System.currentTimeMillis()
                            if (now - lastProgressAt >= 150L) {
                                lastProgressAt = now
                                emitDownloadProgress(filename, downloaded, totalBytes)
                            }
                        }
                        output.flush()
                    }
                }

                if (downloadCancelled.get()) {
                    throw DownloadCancelledException("Translation model download cancelled.")
                }

                emitDownloadProgress(filename, downloaded, totalBytes)
                val sha256 = computeSha256(partFile)
                if (!expectedSha256.isNullOrEmpty() && sha256 != expectedSha256) {
                    partFile.delete()
                    call.reject("SHA-256 checksum mismatch for $filename.")
                    return@execute
                }

                unloadIfFilenameLoaded(filename!!)
                if (targetFile.exists()) targetFile.delete()
                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }

                val ret = JSObject()
                ret.put("filename", filename)
                ret.put("sizeBytes", targetFile.length())
                ret.put("sha256", sha256)
                ret.put("path", targetFile.absolutePath)
                call.resolve(ret)
            } catch (_: DownloadCancelledException) {
                call.reject("Translation model download cancelled.")
            } catch (e: Exception) {
                call.reject("Translation model download failed: ${e.message}", e)
            } finally {
                conn?.disconnect()
            }
        }
    }

    @PluginMethod
    fun importModel(call: PluginCall) {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(call, intent, "handleImportModelResult")
    }

    @ActivityCallback
    private fun handleImportModelResult(call: PluginCall?, result: ActivityResult) {
        if (call == null) return
        if (result.resultCode != Activity.RESULT_OK || result.data?.data == null) {
            val cancelled = JSObject()
            cancelled.put("cancelled", true)
            call.resolve(cancelled)
            return
        }

        val uri: Uri = result.data!!.data!!
        val requestedName = call.getString("filename")?.trim()
        val pickedName = queryDisplayName(uri)
        val finalFilename = when {
            isSafeFilename(requestedName) -> requestedName!!
            else -> sanitizePickedFilename(pickedName)
        }

        ioExecutor.execute {
            val targetFile = File(getModelsDir(), finalFilename)
            val partFile = File(getModelsDir(), "$finalFilename.part")
            try {
                val digest = MessageDigest.getInstance("SHA-256")
                val input = context.contentResolver.openInputStream(uri)
                    ?: throw IllegalStateException("Could not open selected translation model file.")

                input.use { src ->
                    FileOutputStream(partFile).use { dst ->
                        val buffer = ByteArray(64 * 1024)
                        while (true) {
                            val read = src.read(buffer)
                            if (read < 0) break
                            if (read == 0) continue
                            dst.write(buffer, 0, read)
                            digest.update(buffer, 0, read)
                        }
                        dst.flush()
                    }
                }

                val sha256 = digest.digest().joinToString("") { "%02x".format(it) }
                unloadIfFilenameLoaded(finalFilename)
                if (targetFile.exists()) targetFile.delete()
                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }

                val ret = JSObject()
                ret.put("cancelled", false)
                ret.put("filename", finalFilename)
                ret.put("sizeBytes", targetFile.length())
                ret.put("sha256", sha256)
                ret.put("path", targetFile.absolutePath)
                call.resolve(ret)
            } catch (e: Exception) {
                partFile.delete()
                call.reject("Failed to import translation model: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun deleteModel(call: PluginCall) {
        val filename = call.getString("filename")?.trim()
        if (!isSafeFilename(filename)) {
            call.reject("Invalid filename: $filename")
            return
        }

        inferenceExecutor.execute {
            try {
                if (loadedFilename == filename) {
                    unloadLocked()
                }
                val target = File(getModelsDir(), filename!!)
                val deleted = !target.exists() || target.delete()
                val ret = JSObject()
                ret.put("deleted", deleted)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to delete translation model: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun loadModel(call: PluginCall) {
        val filename = call.getString("filename")?.trim()
        val modelId = call.getString("modelId")?.trim()
        val runtime = call.getString("runtime")?.trim() ?: "nllb-ct2"

        if (!isSafeFilename(filename)) {
            call.reject("A valid translation model filename is required.")
            return
        }

        inferenceExecutor.execute {
            val backend = backends[runtime]
            if (backend == null) {
                call.reject("Native runtime '$runtime' is not linked in this APK build.")
                return@execute
            }

            val modelFile = File(getModelsDir(), filename!!)
            if (!modelFile.exists() || modelFile.length() <= 0L) {
                call.reject("Translation model file not found: $filename")
                return@execute
            }

            try {
                val startedAt = System.currentTimeMillis()
                if (loadedFilename == filename && loadedRuntime == runtime) {
                    val ret = JSObject()
                    ret.put("loaded", true)
                    ret.put("modelId", modelId ?: loadedModelId)
                    ret.put("filename", filename)
                    ret.put("loadTimeMs", 0)
                    call.resolve(ret)
                    return@execute
                }
                unloadLocked()
                if (!backend.load(modelFile.absolutePath)) {
                    call.reject("Native runtime '$runtime' failed to load $filename")
                    return@execute
                }
                loadedFilename = filename
                loadedModelId = modelId ?: filename
                loadedRuntime = runtime

                val ret = JSObject()
                ret.put("loaded", true)
                ret.put("modelId", loadedModelId)
                ret.put("filename", filename)
                ret.put("loadTimeMs", System.currentTimeMillis() - startedAt)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to load translation model: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun unloadModel(call: PluginCall) {
        inferenceExecutor.execute {
            val wasLoaded = loadedFilename != null
            unloadLocked()
            val ret = JSObject()
            ret.put("unloaded", wasLoaded)
            call.resolve(ret)
        }
    }

    @PluginMethod
    fun translate(call: PluginCall) {
        val text = call.getString("text")?.trim()
        val sourceLang = call.getString("sourceLang")?.trim() ?: "sin_Sinh"
        val targetLang = call.getString("targetLang")?.trim() ?: "eng_Latn"
        val register = call.getString("register")?.trim()
        val contextPrompt = call.getString("contextPrompt")?.trim()

        if (text.isNullOrEmpty()) {
            call.reject("text is required.")
            return
        }

        inferenceExecutor.execute {
            val runtime = loadedRuntime
            val backend = runtime?.let { backends[it] }
            if (backend == null || loadedFilename == null) {
                call.reject("No offline translation model is loaded.")
                return@execute
            }

            try {
                val startedAt = System.currentTimeMillis()
                val out = backend.translate(text, sourceLang, targetLang, register, contextPrompt)
                val ret = JSObject()
                ret.put("translatedText", out.trim())
                ret.put("latencyMs", System.currentTimeMillis() - startedAt)
                loadedModelId?.let { ret.put("modelId", it) }
                ret.put("runtime", runtime)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("On-device translation failed: ${e.message}", e)
            }
        }
    }

    private fun unloadIfFilenameLoaded(filename: String) {
        if (loadedFilename == filename) {
            inferenceExecutor.submit {
                if (loadedFilename == filename) {
                    unloadLocked()
                }
            }.get()
        }
    }

    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            inferenceExecutor.execute {
                unloadLocked()
            }
        }
    }

    private fun computeSha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        FileInputStream(file).use { input ->
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                if (read == 0) continue
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private class DownloadCancelledException(message: String) : IOException(message)

    private fun unloadLocked() {
        loadedRuntime?.let { rt ->
            try {
                backends[rt]?.unload()
            } catch (_: Exception) {
                // ignore teardown errors
            }
        }
        loadedFilename = null
        loadedModelId = null
        loadedRuntime = null
    }

    private fun emitDownloadProgress(filename: String, downloaded: Long, total: Long) {
        val percent = if (total > 0L) {
            ((downloaded * 100L) / total).toInt().coerceIn(0, 100)
        } else {
            0
        }
        val ev = JSObject()
        ev.put("filename", filename)
        ev.put("bytesDownloaded", downloaded)
        ev.put("totalBytes", total)
        ev.put("percent", percent)
        notifyListeners("downloadProgress", ev)
    }

    private fun queryDisplayName(uri: Uri): String? {
        return try {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) cursor.getString(0) else null
                }
        } catch (_: Exception) {
            null
        }
    }

    override fun handleOnDestroy() {
        downloadCancelled.set(true)
        inferenceExecutor.execute { unloadLocked() }
        inferenceExecutor.shutdown()
        ioExecutor.shutdown()
        super.handleOnDestroy()
    }

    companion object {
        private const val MODELS_SUBDIR = "models"
        private const val MANIFEST_FILENAME = "manifest.json"
        private val SAFE_FILENAME_REGEX = Regex("^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
    }
}
