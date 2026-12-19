package lk.sinhaline.app.translate

import android.app.Activity
import android.content.ComponentCallbacks2
import android.content.Intent
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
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
import lk.sinhaline.app.stt.SinhalineOfflineSttPlugin
import org.json.JSONObject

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
    private var liteRtBackend: LiteRtLmTranslateBackend? = null
    private var slangStore: ColomboSlangFtsStore? = null

    @Volatile
    private var loadedModelId: String? = null

    @Volatile
    private var loadedFilename: String? = null

    @Volatile
    private var loadedRuntime: String? = null

    @Volatile
    private var lastLoadedModelId: String? = null

    @Volatile
    private var lastLoadedFilename: String? = null

    @Volatile
    private var lastLoadedRuntime: String? = null

    override fun load() {
        super.load()
        OfflineModelCoordinator.bindContext(context)
        OfflineModelCoordinator.registerTranslateUnloader {
            unloadLocked()
        }
        try {
            slangStore = ColomboSlangFtsStore(context)
        } catch (_: Exception) {
            // Keep plugin usable even if SQLite is unavailable during early init
        }
        try {
            val backend = LiteRtLmTranslateBackend(context)
            liteRtBackend = backend
            registerBackend(backend)
            registerBackend(NllbOnnxTranslateBackend())
            Log.i(TAG, "Registered translate backends: ${backends.keys}")
        } catch (e: Exception) {
            Log.w(TAG, "Failed to initialize translation backends during load(): ${e.message}", e)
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
                    ?.filter { entry ->
                        entry.name != MANIFEST_FILENAME &&
                            !entry.name.endsWith(".part") &&
                            !entry.name.endsWith(".tmp") &&
                            (entry.isFile || (entry.isDirectory && File(entry, NllbPackValidator.PACK_MANIFEST_NAME).exists()))
                    }
                    ?.sortedBy { it.name }
                    ?.forEach { entry ->
                        val item = JSObject()
                        item.put("filename", entry.name)
                        val sizeBytes = if (entry.isDirectory) directorySizeBytes(entry) else entry.length()
                        item.put("sizeBytes", sizeBytes)
                        item.put("lastModifiedMs", entry.lastModified())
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
                ret.put("coResidentMode", OfflineModelCoordinator.canCoReside())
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
                val validation = LiteRtLmTranslateBackend.validateTranslationModelFile(partFile, filename)
                if (!validation.valid) {
                    partFile.delete()
                    call.reject(validation.errorMessage ?: "Invalid translation model file: $filename")
                    return@execute
                }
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

                val lowerFinal = finalFilename.lowercase(Locale.US)
                if (lowerFinal.endsWith(".onnx")) {
                    partFile.delete()
                    val msg = "Rejected '$finalFilename': bare .onnx files are not accepted for NLLB ONNX. Import a .zip pack containing pack.json, encoder_model.onnx, decoder_model_merged_int8.onnx, and tokenizer."
                    Log.e(TAG, msg)
                    call.reject(msg)
                    return@execute
                }

                if (lowerFinal.endsWith(".zip")) {
                    val packId = finalFilename.removeSuffix(".zip").removeSuffix(".ZIP")
                    val packDir = File(getModelsDir(), packId)
                    val packResult = NllbPackValidator.extractAndValidateZip(partFile, packDir)
                    partFile.delete()
                    if (!packResult.valid || packResult.pack == null) {
                        val msg = packResult.errorMessage ?: "Invalid NLLB model pack: $finalFilename"
                        Log.e(TAG, msg)
                        call.reject(msg)
                        return@execute
                    }
                    val sha256 = digest.digest().joinToString("") { "%02x".format(it) }
                    unloadIfFilenameLoaded(packId)
                    val ret = JSObject()
                    ret.put("cancelled", false)
                    ret.put("filename", packId)
                    ret.put("sizeBytes", directorySizeBytes(packDir))
                    ret.put("sha256", sha256)
                    ret.put("path", packDir.absolutePath)
                    call.resolve(ret)
                    return@execute
                }

                val validation = LiteRtLmTranslateBackend.validateTranslationModelFile(partFile, finalFilename)
                if (!validation.valid) {
                    partFile.delete()
                    call.reject(validation.errorMessage ?: "Invalid translation model file: $finalFilename")
                    return@execute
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
                val deleted = when {
                    !target.exists() -> true
                    target.isDirectory -> target.deleteRecursively()
                    else -> target.delete()
                }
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
        val requestedRuntime = call.getString("runtime")?.trim()

        if (!isSafeFilename(filename)) {
            call.reject("A valid translation model filename is required.")
            return
        }

        inferenceExecutor.execute {
            val runtime = requestedRuntime?.takeIf { it.isNotEmpty() }
                ?: resolveActiveModelRuntimeFromManifest(filename!!, modelId)
                ?: inferRuntimeFromFilename(filename!!)
            if (runtime == null) {
                call.reject("Could not determine runtime for translation model '$filename'. Ensure the active model specifies a valid runtime.")
                return@execute
            }
            OfflineModelCoordinator.setTranslateFootprintMb(
                if (runtime == NllbOnnxTranslateBackend.RUNTIME_ID) 650 else 2800
            )
            OfflineModelCoordinator.withTranslateExclusive {
                val backend = backends[runtime]
                if (backend == null) {
                    val registered = if (backends.isEmpty()) "none" else backends.keys.sorted().joinToString(", ")
                    call.reject("Native runtime '$runtime' is not registered in this APK build (registered: $registered).")
                    return@withTranslateExclusive
                }

                val modelFile = File(getModelsDir(), filename!!)
                val existsAndNonEmpty = modelFile.exists() &&
                    (modelFile.isDirectory || modelFile.length() > 0L)
                if (!existsAndNonEmpty) {
                    call.reject("Translation model file or pack not found: $filename")
                    return@withTranslateExclusive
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
                        return@withTranslateExclusive
                    }
                    unloadLocked()
                    if (!backend.load(modelFile.absolutePath)) {
                        call.reject("Native runtime '$runtime' failed to load $filename")
                        return@withTranslateExclusive
                    }
                    loadedFilename = filename
                    loadedModelId = modelId ?: filename
                    loadedRuntime = runtime
                    lastLoadedFilename = filename
                    lastLoadedModelId = loadedModelId
                    lastLoadedRuntime = runtime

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
    }

    @PluginMethod
    fun unloadModel(call: PluginCall) {
        inferenceExecutor.execute {
            val wasLoaded = loadedFilename != null
            lastLoadedFilename = null
            lastLoadedModelId = null
            lastLoadedRuntime = null
            unloadLocked()
            OfflineModelCoordinator.markTranslateUnloaded()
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
            OfflineModelCoordinator.withTranslateExclusive {
                // Seamlessly reload translation model if it was evicted during serialized Whisper STT
                if (loadedFilename == null && lastLoadedFilename != null && lastLoadedRuntime != null) {
                    val reloadBackend = backends[lastLoadedRuntime]
                    val reloadFile = File(getModelsDir(), lastLoadedFilename!!)
                    if (reloadBackend != null && reloadFile.exists() && (reloadFile.isDirectory || reloadFile.length() > 0L)) {
                        if (reloadBackend.load(reloadFile.absolutePath)) {
                            loadedFilename = lastLoadedFilename
                            loadedModelId = lastLoadedModelId ?: lastLoadedFilename
                            loadedRuntime = lastLoadedRuntime
                        }
                    }
                }

                val runtime = loadedRuntime
                val backend = runtime?.let { backends[it] }
                if (backend == null || loadedFilename == null) {
                    call.reject("No offline translation model is loaded.")
                    return@withTranslateExclusive
                }

                try {
                    val slangHints = try {
                        slangStore?.formatSlangHintsForPrompt(text, limit = 4).orEmpty()
                    } catch (_: Exception) {
                        ""
                    }
                    val combinedContext = listOfNotNull(
                        contextPrompt?.takeIf { it.isNotBlank() },
                        slangHints.takeIf { it.isNotBlank() }
                    ).joinToString("\n\n").ifBlank { null }

                    val startedAt = System.currentTimeMillis()
                    val out = backend.translate(text, sourceLang, targetLang, register, combinedContext)
                    val translateDoneMs = System.currentTimeMillis()
                    val ret = JSObject()
                    ret.put("translatedText", out.trim())
                    ret.put("latencyMs", translateDoneMs - startedAt)
                    ret.put("translateDoneMs", translateDoneMs)
                    loadedModelId?.let { ret.put("modelId", it) }
                    ret.put("runtime", runtime)
                    call.resolve(ret)
                } catch (e: Exception) {
                    call.reject("On-device translation failed: ${e.message}", e)
                }
            }
        }
    }

    @PluginMethod
    fun upsertUserSlang(call: PluginCall) {
        val sinhala = call.getString("sinhala")?.trim().orEmpty()
        val singlish = call.getString("singlish")?.trim().orEmpty()
        val variants = call.getString("variants")?.trim().orEmpty()
        val english = call.getString("english")?.trim().orEmpty()
        val register = call.getString("register")?.trim()?.ifEmpty { "casual" } ?: "casual"
        val slangContext = call.getString("context")?.trim().orEmpty()
        val id = call.getString("id")?.trim()?.ifEmpty { null }
            ?: "usr_${UUID.randomUUID().toString().replace("-", "").take(12)}"

        if (english.isEmpty() || (sinhala.isEmpty() && singlish.isEmpty())) {
            call.reject("english and at least one of sinhala or singlish are required.")
            return
        }

        ioExecutor.execute {
            try {
                val store = slangStore ?: ColomboSlangFtsStore(context).also { slangStore = it }
                val record = store.upsertUserSlang(
                    id = id,
                    sinhala = sinhala,
                    singlish = singlish,
                    variants = variants,
                    english = english,
                    register = register,
                    context = slangContext
                )
                val ret = JSObject()
                ret.put("entry", record.toJSObject())
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to save user slang entry: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun searchUserSlang(call: PluginCall) {
        val query = call.getString("query")?.trim().orEmpty()
        val limit = (call.getInt("limit") ?: 10).coerceIn(1, 50)
        val includeBuiltIn = call.getBoolean("includeBuiltIn") ?: false

        ioExecutor.execute {
            try {
                val store = slangStore ?: ColomboSlangFtsStore(context).also { slangStore = it }
                val hits = when {
                    query.isEmpty() -> store.listUserSlang(limit)
                    includeBuiltIn -> store.searchCombinedSlang(query, limit)
                    else -> store.searchUserSlangFts(query, limit)
                }
                val arr = JSArray()
                for (hit in hits) {
                    arr.put(hit.toJSObject())
                }
                val ret = JSObject()
                ret.put("entries", arr)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to search user slang: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun listUserSlang(call: PluginCall) {
        val limit = (call.getInt("limit") ?: 200).coerceIn(1, 1000)
        ioExecutor.execute {
            try {
                val store = slangStore ?: ColomboSlangFtsStore(context).also { slangStore = it }
                val entries = store.listUserSlang(limit)
                val arr = JSArray()
                for (entry in entries) {
                    arr.put(entry.toJSObject())
                }
                val ret = JSObject()
                ret.put("entries", arr)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to list user slang: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun deleteUserSlang(call: PluginCall) {
        val id = call.getString("id")?.trim()
        if (id.isNullOrEmpty()) {
            call.reject("id is required.")
            return
        }
        ioExecutor.execute {
            try {
                val store = slangStore ?: ColomboSlangFtsStore(context).also { slangStore = it }
                val deleted = store.deleteUserSlang(id)
                val ret = JSObject()
                ret.put("deleted", deleted)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to delete user slang entry: ${e.message}", e)
            }
        }
    }

    private fun resolveActiveModelRuntimeFromManifest(filename: String, modelId: String?): String? {
        return try {
            val manifestText = synchronized(SinhalineOfflineSttPlugin.MANIFEST_LOCK) {
                val manifestFile = getManifestFile()
                if (manifestFile.exists()) manifestFile.readText(Charsets.UTF_8) else ""
            }
            if (manifestText.isBlank()) return null
            val root = JSONObject(manifestText)
            val activeId = modelId?.takeIf { it.isNotBlank() }
                ?: root.optString("activeTranslateModelId", "").takeIf { it.isNotBlank() }
            val models = root.optJSONArray("models") ?: return null
            var filenameMatch: String? = null
            for (i in 0 until models.length()) {
                val item = models.optJSONObject(i) ?: continue
                if (item.optString("kind", "") != "translate") continue
                val runtime = item.optString("runtime", "").trim()
                if (runtime.isEmpty()) continue
                if (activeId != null && item.optString("id", "") == activeId) {
                    return runtime
                }
                if (filenameMatch == null && item.optString("filename", "") == filename) {
                    filenameMatch = runtime
                }
            }
            filenameMatch
        } catch (e: Exception) {
            Log.e(TAG, "Failed to resolve active translation model runtime from manifest: ${e.message}", e)
            null
        }
    }

    private fun inferRuntimeFromFilename(filename: String): String? {
        val lower = filename.lowercase(Locale.US)
        return when {
            lower.endsWith(".litertlm") -> LiteRtLmTranslateBackend.RUNTIME_ID
            lower.endsWith(".onnx") -> NllbOnnxTranslateBackend.RUNTIME_ID
            lower.endsWith(".gguf") -> "gguf-llm"
            lower.endsWith(".ct2") -> "nllb-ct2"
            else -> null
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
                liteRtBackend?.onTrimMemory(level)
                unloadLocked()
                OfflineModelCoordinator.markTranslateUnloaded()
            }
        }
    }

    private fun directorySizeBytes(dir: File): Long {
        if (!dir.exists() || !dir.isDirectory) return 0L
        return dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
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
        OfflineModelCoordinator.registerTranslateUnloader(null)
        inferenceExecutor.execute {
            unloadLocked()
            OfflineModelCoordinator.markTranslateUnloaded()
        }
        inferenceExecutor.shutdown()
        ioExecutor.shutdown()
        try {
            slangStore?.close()
        } catch (_: Exception) {
            // ignore
        }
        slangStore = null
        super.handleOnDestroy()
    }

    companion object {
        private const val TAG = "SinhalineOfflineTranslate"
        private const val MODELS_SUBDIR = "models"
        private const val MANIFEST_FILENAME = "manifest.json"
        private val SAFE_FILENAME_REGEX = Regex("^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")
    }
}
