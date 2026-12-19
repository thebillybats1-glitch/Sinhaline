package lk.sinhaline.app.stt

import android.app.Activity
import android.content.ComponentCallbacks2
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Base64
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
import lk.sinhaline.app.OfflineModelCoordinator

/**
 * Capacitor Android plugin for true offline Sinhala STT via `whisper.cpp` (NDK).
 *
 * Models and `manifest.json` are stored under internal app storage (`context.filesDir/models/`)
 * so quantized SinhaSpeech GGML/GGUF weights are downloaded or sideloaded once and can be
 * swapped later without rebuilding the APK.
 */
@CapacitorPlugin(name = "SinhalineOfflineStt")
class SinhalineOfflineSttPlugin : Plugin() {

    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val downloadCancelled = AtomicBoolean(false)

    @Volatile
    private var nativeContextPtr: Long = 0L
    private val sherpaWhisper = SherpaOnnxWhisperBackend()

    @Volatile
    private var activeSttBackend: String? = null

    @Volatile
    private var loadedModelId: String? = null

    @Volatile
    private var loadedFilename: String? = null

    @Volatile
    private var lastLoadedFilename: String? = null

    @Volatile
    private var lastLoadedModelId: String? = null

    override fun load() {
        super.load()
        OfflineModelCoordinator.bindContext(context)
        OfflineModelCoordinator.setSttFootprintMb(650)
        OfflineModelCoordinator.registerSttUnloader {
            releaseContextLocked()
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
        val fallback = "sinhaspeech-model-${System.currentTimeMillis()}.bin"
        val cleaned = raw?.trim()?.replace(Regex("[^a-zA-Z0-9._-]+"), "_") ?: return fallback
        return if (isSafeFilename(cleaned)) cleaned else fallback
    }

    private fun resolveOptimalThreads(requested: Int?): Int {
        if (requested != null && requested in 1..8) return requested
        val cores = Runtime.getRuntime().availableProcessors()
        return (cores / 2).coerceIn(2, 4)
    }

    @PluginMethod
    fun getStatus(call: PluginCall) {
        ioExecutor.execute {
            try {
                val modelsDir = getModelsDir()
                val manifestFile = getManifestFile()
                val manifestJson = synchronized(MANIFEST_LOCK) {
                    if (manifestFile.exists()) {
                        manifestFile.readText(Charsets.UTF_8)
                    } else {
                        ""
                    }
                }

                val installedFiles = JSArray()
                modelsDir.listFiles()
                    ?.filter {
                        (it.isFile && it.name != MANIFEST_FILENAME && !it.name.endsWith(".part") && !it.name.endsWith(".tmp")) ||
                            (it.isDirectory && sherpaWhisper.resolvePack(modelsDir, it.name) != null)
                    }
                    ?.sortedBy { it.name }
                    ?.forEach { file ->
                        val item = JSObject()
                        item.put("filename", file.name)
                        val size = if (file.isDirectory) {
                            file.listFiles()?.filter { it.isFile }?.sumOf { it.length() } ?: 0L
                        } else {
                            file.length()
                        }
                        item.put("sizeBytes", size)
                        item.put("lastModifiedMs", file.lastModified())
                        val validation = SttModelValidator.validate(file, file.name)
                        item.put("valid", validation.valid)
                        validation.errorMessage?.let { item.put("invalidReason", it) }
                        installedFiles.put(item)
                    }

                val sherpaLinked = sherpaWhisper.isLinked()
                val whisperCppReady = WhisperNativeBridge.isReady()
                val supportedRuntimes = JSArray()
                if (whisperCppReady) supportedRuntimes.put("whisper-ggml")
                if (sherpaLinked) supportedRuntimes.put("sherpa-onnx")

                val ret = JSObject()
                ret.put("supported", true)
                ret.put("nativeBackendReady", sherpaLinked || whisperCppReady)
                ret.put("whisperCppReady", whisperCppReady)
                ret.put("sherpaOnnxReady", sherpaLinked)
                ret.put("supportedRuntimes", supportedRuntimes)
                ret.put(
                    "sttBackend",
                    activeSttBackend ?: when {
                        whisperCppReady -> "whisper.cpp"
                        sherpaLinked -> "sherpa-onnx"
                        else -> "none"
                    }
                )
                ret.put("modelsDir", modelsDir.absolutePath)
                ret.put("manifestJson", manifestJson)
                ret.put("installedFiles", installedFiles)
                ret.put("loadedModelId", loadedModelId)
                ret.put("loadedFilename", loadedFilename)
                ret.put("coResidentMode", OfflineModelCoordinator.canCoReside())
                if (!whisperCppReady && sherpaLinked) {
                    ret.put(
                        "backendNote",
                        "sherpa-onnx is linked, but native whisper.cpp (libsinhaline_whisper.so) is not built in this APK yet. Single-file GGML/GGUF .bin models require building whisper.cpp or using a sherpa-onnx Whisper ONNX pack."
                    )
                } else if (!sherpaLinked && !whisperCppReady) {
                    WhisperNativeBridge.statusNote()?.let { ret.put("backendNote", it) }
                }

                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to inspect offline model storage: ${e.message}", e)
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
                synchronized(MANIFEST_LOCK) {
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
                    call.reject("Model download cancelled.")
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
                var bytesDownloaded = baseOffset
                var lastProgressAt = 0L

                if (bytesDownloaded > 0L) {
                    emitDownloadProgress(filename, bytesDownloaded, totalBytes)
                }

                conn.inputStream.use { input ->
                    FileOutputStream(partFile, appendMode).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        while (true) {
                            if (downloadCancelled.get()) {
                                output.flush()
                                throw DownloadCancelledException("Model download cancelled.")
                            }
                            val read = input.read(buffer)
                            if (read < 0) break
                            if (read == 0) continue
                            if (downloadCancelled.get()) {
                                output.flush()
                                throw DownloadCancelledException("Model download cancelled.")
                            }
                            output.write(buffer, 0, read)
                            bytesDownloaded += read

                            val now = System.currentTimeMillis()
                            if (now - lastProgressAt >= 150L) {
                                lastProgressAt = now
                                emitDownloadProgress(filename, bytesDownloaded, totalBytes)
                            }
                        }
                        output.flush()
                    }
                }

                if (downloadCancelled.get()) {
                    throw DownloadCancelledException("Model download cancelled.")
                }

                emitDownloadProgress(filename, bytesDownloaded, totalBytes)
                val validation = SttModelValidator.validate(partFile, filename)
                if (!validation.valid) {
                    partFile.delete()
                    call.reject(validation.errorMessage ?: "Invalid Whisper model file: $filename")
                    return@execute
                }
                val actualSha = computeSha256(partFile)

                if (!expectedSha256.isNullOrEmpty() && actualSha != expectedSha256) {
                    partFile.delete()
                    call.reject("SHA-256 checksum mismatch for $filename.")
                    return@execute
                }

                unloadIfFilenameLoaded(filename!!)
                if (targetFile.exists()) {
                    targetFile.delete()
                }
                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }

                val ret = JSObject()
                ret.put("filename", filename)
                ret.put("sizeBytes", targetFile.length())
                ret.put("sha256", actualSha)
                ret.put("path", targetFile.absolutePath)
                call.resolve(ret)
            } catch (_: DownloadCancelledException) {
                call.reject("Model download cancelled.")
            } catch (e: Exception) {
                call.reject("Model download error: ${e.message}", e)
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
                    ?: throw IllegalStateException("Could not open selected model file.")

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

                val validation = SttModelValidator.validate(partFile, finalFilename)
                if (!validation.valid) {
                    partFile.delete()
                    call.reject(validation.errorMessage ?: "Invalid Whisper model file: $finalFilename")
                    return@execute
                }

                val sha256 = digest.digest().joinToString("") { "%02x".format(it) }
                unloadIfFilenameLoaded(finalFilename)
                if (targetFile.exists()) {
                    targetFile.delete()
                }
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
                call.reject("Failed to import model file: ${e.message}", e)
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
                    releaseContextLocked()
                }
                val target = File(getModelsDir(), filename!!)
                val deleted = !target.exists() || target.delete()
                val ret = JSObject()
                ret.put("deleted", deleted)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to delete model: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun loadModel(call: PluginCall) {
        val filename = call.getString("filename")?.trim()
        val modelId = call.getString("modelId")?.trim()
        if (!isSafeFilename(filename)) {
            call.reject("A valid model filename is required.")
            return
        }

        inferenceExecutor.execute {
            OfflineModelCoordinator.withSttExclusive {
                val modelsDir = getModelsDir()
                val requestedFilename = filename!!

                // 1. Prefer prebuilt sherpa-onnx Whisper ONNX backend when linked and pack is available
                if (sherpaWhisper.isLinked()) {
                    val pack = sherpaWhisper.resolvePack(modelsDir, requestedFilename)
                    if (pack != null) {
                        try {
                            val startedAt = System.currentTimeMillis()
                            if (sherpaWhisper.isLoaded() && loadedFilename == requestedFilename && activeSttBackend == "sherpa-onnx") {
                                val ret = JSObject()
                                ret.put("loaded", true)
                                ret.put("modelId", modelId ?: loadedModelId)
                                ret.put("filename", requestedFilename)
                                ret.put("backend", "sherpa-onnx")
                                ret.put("loadTimeMs", 0)
                                call.resolve(ret)
                                return@withSttExclusive
                            }
                            releaseContextLocked()
                            val ok = sherpaWhisper.load(pack, "si", resolveOptimalThreads(null))
                            if (!ok) {
                                call.reject("sherpa-onnx failed to initialize Whisper ONNX pack: ${pack.id}")
                                return@withSttExclusive
                            }
                            activeSttBackend = "sherpa-onnx"
                            loadedFilename = requestedFilename
                            loadedModelId = modelId ?: pack.id
                            lastLoadedFilename = requestedFilename
                            lastLoadedModelId = loadedModelId

                            val ret = JSObject()
                            ret.put("loaded", true)
                            ret.put("modelId", loadedModelId)
                            ret.put("filename", requestedFilename)
                            ret.put("backend", "sherpa-onnx")
                            ret.put("loadTimeMs", System.currentTimeMillis() - startedAt)
                            call.resolve(ret)
                            return@withSttExclusive
                        } catch (e: Exception) {
                            call.reject("Failed to load sherpa-onnx Whisper model: ${e.message}", e)
                            return@withSttExclusive
                        }
                    }
                }

                // 2. Fallback to optional whisper.cpp JNI backend
                if (!WhisperNativeBridge.isReady()) {
                    call.reject(
                        if (sherpaWhisper.isLinked()) {
                            "No Whisper ONNX pack (*encoder*.onnx, *decoder*.onnx, *tokens.txt) found in ${modelsDir.absolutePath} for $requestedFilename."
                        } else {
                            WhisperNativeBridge.statusNote()
                                ?: "No offline Whisper backend (sherpa-onnx or whisper.cpp) is available."
                        }
                    )
                    return@withSttExclusive
                }

                val modelFile = File(modelsDir, requestedFilename)
                if (!modelFile.exists() || modelFile.length() <= 0L) {
                    call.reject("Model file not found in app storage: ${modelFile.name}")
                    return@withSttExclusive
                }
                val validation = SttModelValidator.validate(modelFile, requestedFilename)
                if (!validation.valid) {
                    call.reject(validation.errorMessage ?: "Invalid Whisper model file: $requestedFilename")
                    return@withSttExclusive
                }

                try {
                    val startedAt = System.currentTimeMillis()
                    if (nativeContextPtr != 0L && loadedFilename == requestedFilename && activeSttBackend == "whisper.cpp") {
                        val ret = JSObject()
                        ret.put("loaded", true)
                        ret.put("modelId", modelId ?: loadedModelId)
                        ret.put("filename", requestedFilename)
                        ret.put("backend", "whisper.cpp")
                        ret.put("loadTimeMs", 0)
                        call.resolve(ret)
                        return@withSttExclusive
                    }

                    releaseContextLocked()
                    val ptr = WhisperNativeBridge.initContext(modelFile.absolutePath)
                    if (ptr == 0L) {
                        call.reject("whisper.cpp failed to initialize model: $requestedFilename")
                        return@withSttExclusive
                    }

                    nativeContextPtr = ptr
                    activeSttBackend = "whisper.cpp"
                    loadedFilename = requestedFilename
                    loadedModelId = modelId ?: requestedFilename
                    lastLoadedFilename = requestedFilename
                    lastLoadedModelId = loadedModelId

                    val ret = JSObject()
                    ret.put("loaded", true)
                    ret.put("modelId", loadedModelId)
                    ret.put("filename", requestedFilename)
                    ret.put("backend", "whisper.cpp")
                    ret.put("loadTimeMs", System.currentTimeMillis() - startedAt)
                    call.resolve(ret)
                } catch (e: Exception) {
                    call.reject("Failed to load Whisper model: ${e.message}", e)
                }
            }
        }
    }

    @PluginMethod
    fun unloadModel(call: PluginCall) {
        inferenceExecutor.execute {
            val wasLoaded = nativeContextPtr != 0L || sherpaWhisper.isLoaded()
            lastLoadedFilename = null
            lastLoadedModelId = null
            releaseContextLocked()
            OfflineModelCoordinator.markSttUnloaded()
            val ret = JSObject()
            ret.put("unloaded", wasLoaded)
            call.resolve(ret)
        }
    }

    @PluginMethod
    fun transcribeWav(call: PluginCall) {
        val audioBase64 = call.getString("audioBase64")
        if (audioBase64.isNullOrBlank()) {
            call.reject("audioBase64 is required.")
            return
        }
        val language = call.getString("language")?.trim()?.ifEmpty { "si" } ?: "si"
        val threads = resolveOptimalThreads(call.getInt("threads"))

        inferenceExecutor.execute {
            OfflineModelCoordinator.withSttExclusive {
                val modelsDir = getModelsDir()

                // Seamlessly reload Whisper if it was evicted during serialized Gemma translation
                if (!sherpaWhisper.isLoaded() && nativeContextPtr == 0L) {
                    if (sherpaWhisper.isLinked()) {
                        val pack = sherpaWhisper.resolvePack(modelsDir, lastLoadedFilename)
                        if (pack != null && sherpaWhisper.load(pack, language, threads)) {
                            activeSttBackend = "sherpa-onnx"
                            loadedFilename = lastLoadedFilename ?: pack.id
                            loadedModelId = lastLoadedModelId ?: pack.id
                        }
                    }
                    if (!sherpaWhisper.isLoaded() && WhisperNativeBridge.isReady() && lastLoadedFilename != null) {
                        val reloadFile = File(modelsDir, lastLoadedFilename!!)
                        if (reloadFile.exists() && reloadFile.length() > 0L) {
                            val reloadedPtr = WhisperNativeBridge.initContext(reloadFile.absolutePath)
                            if (reloadedPtr != 0L) {
                                nativeContextPtr = reloadedPtr
                                activeSttBackend = "whisper.cpp"
                                loadedFilename = lastLoadedFilename
                                loadedModelId = lastLoadedModelId ?: lastLoadedFilename
                            }
                        }
                    }
                }

                val useSherpa = activeSttBackend == "sherpa-onnx" && sherpaWhisper.isLoaded()
                val ctx = nativeContextPtr
                if (!useSherpa && ctx == 0L) {
                    call.reject("No Whisper model is loaded. Sideload a sherpa-onnx Whisper pack or call loadModel() first.")
                    return@withSttExclusive
                }

                try {
                    val startedAt = System.currentTimeMillis()
                    val wavBytes = Base64.decode(audioBase64, Base64.DEFAULT)
                    val decoded = WhisperNativeBridge.decodeWavToMonoFloat(wavBytes)
                    val text = if (useSherpa) {
                        sherpaWhisper.transcribePcm16k(
                            pcm16k = decoded.pcm16k,
                            language = language,
                            threads = threads
                        ).trim()
                    } else {
                        WhisperNativeBridge.transcribePcm(
                            contextPtr = ctx,
                            pcmSamples = decoded.pcm16k,
                            language = language,
                            threads = threads
                        ).trim()
                    }
                    val sttDoneMs = System.currentTimeMillis()

                    val ret = JSObject()
                    ret.put("text", text)
                    ret.put("latencyMs", sttDoneMs - startedAt)
                    ret.put("sttDoneMs", sttDoneMs)
                    ret.put("durationSec", decoded.durationSec)
                    ret.put("backend", if (useSherpa) "sherpa-onnx" else "whisper.cpp")
                    loadedModelId?.let { ret.put("modelId", it) }
                    call.resolve(ret)
                } catch (e: Exception) {
                    call.reject("On-device Whisper transcription failed: ${e.message}", e)
                }
            }
        }
    }

    private fun unloadIfFilenameLoaded(filename: String) {
        if (loadedFilename == filename) {
            inferenceExecutor.submit {
                if (loadedFilename == filename) {
                    releaseContextLocked()
                }
            }.get()
        }
    }

    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            inferenceExecutor.execute {
                releaseContextLocked()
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

    private fun releaseContextLocked() {
        sherpaWhisper.unload()
        val ptr = nativeContextPtr
        if (ptr != 0L) {
            nativeContextPtr = 0L
            try {
                WhisperNativeBridge.freeContext(ptr)
            } catch (_: Exception) {
                // ignore teardown errors
            }
        }
        activeSttBackend = null
        loadedFilename = null
        loadedModelId = null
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
        OfflineModelCoordinator.registerSttUnloader(null)
        inferenceExecutor.execute {
            releaseContextLocked()
            OfflineModelCoordinator.markSttUnloaded()
        }
        inferenceExecutor.shutdown()
        ioExecutor.shutdown()
        super.handleOnDestroy()
    }

    companion object {
        internal val MANIFEST_LOCK = Any()
        private const val MODELS_SUBDIR = "models"
        private const val MANIFEST_FILENAME = "manifest.json"
        private val SAFE_FILENAME_REGEX = Regex("^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
    }
}
