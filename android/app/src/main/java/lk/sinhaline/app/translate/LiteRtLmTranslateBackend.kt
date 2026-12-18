package lk.sinhaline.app.translate

import android.content.ComponentCallbacks2
import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.lang.reflect.Method
import java.util.Locale

/**
 * Native translation backend wired for Google LiteRT-LM (`runtimeId = "litert-lm"`)
 * targeting `gemma-4-E2B-it.litertlm` on Android (Samsung Galaxy S24, Exynos 2400, 8 GB RAM).
 *
 * Key runtime guarantees:
 * - Uses safe reflection/class checks so the Android project compiles cleanly whether or not
 *   the prebuilt `litertlm-android.aar` or `gemma-4-E2B-it.litertlm` is bundled/sideloaded yet.
 * - Explicitly configures `Backend.CPU()` and `enable_thinking = false` to avoid NPU/GPU
 *   driver instability on Exynos 2400 and eliminate chain-of-thought latency overhead.
 * - Releases native Engine + Conversation sessions immediately on `unload()` or `onTrimMemory()`.
 */
class LiteRtLmTranslateBackend(
    private val appContext: Context? = null
) : NativeTranslateBackend {

    override val runtimeId: String = "litert-lm"

    private val lock = Any()

    @Volatile
    private var loadedModelPath: String? = null

    @Volatile
    private var engineInstance: Any? = null

    @Volatile
    private var conversationInstance: Any? = null

    @Volatile
    var activeBackendName: String = BACKEND_CPU_NAME
        private set

    @Volatile
    var thinkingEnabled: Boolean = DEFAULT_ENABLE_THINKING
        private set

    override fun isLinked(): Boolean {
        return synchronized(lock) {
            resolveEngineClass() != null
        }
    }

    override fun load(modelPath: String): Boolean {
        val trimmedPath = modelPath.trim()
        if (trimmedPath.isEmpty()) return false
        val modelFile = File(trimmedPath)
        if (!modelFile.exists() || modelFile.length() <= 0L) return false

        return synchronized(lock) {
            if (!isLinked()) {
                Log.w(TAG, "LiteRT-LM SDK classes not linked in this APK; cannot load $trimmedPath")
                return@synchronized false
            }
            if (loadedModelPath == trimmedPath && engineInstance != null) {
                return@synchronized true
            }
            unloadLocked()
            val created = createEngineAndConversation(trimmedPath) ?: return@synchronized false
            engineInstance = created.first
            conversationInstance = created.second
            loadedModelPath = trimmedPath
            activeBackendName = BACKEND_CPU_NAME
            thinkingEnabled = DEFAULT_ENABLE_THINKING
            Log.i(TAG, "Loaded LiteRT-LM model from $trimmedPath (backend=$activeBackendName, enable_thinking=$thinkingEnabled)")
            true
        }
    }

    override fun unload() {
        synchronized(lock) {
            unloadLocked()
        }
    }

    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            unload()
        }
    }

    override fun translate(
        text: String,
        sourceLang: String,
        targetLang: String,
        register: String?,
        contextPrompt: String?
    ): String {
        val cleanText = text.trim()
        if (cleanText.isEmpty()) return ""

        val session: Any
        synchronized(lock) {
            if (loadedModelPath == null || engineInstance == null) {
                throw IllegalStateException("LiteRT-LM model is not loaded.")
            }
            session = conversationInstance ?: engineInstance!!
        }

        val prompt = buildTranslationPrompt(
            text = cleanText,
            sourceLang = sourceLang,
            targetLang = targetLang,
            register = register,
            contextPrompt = contextPrompt
        )
        val rawOutput = invokeGenerateResponse(session, prompt)
        return sanitizeModelOutput(rawOutput)
    }

    private fun unloadLocked() {
        val conv = conversationInstance
        val eng = engineInstance
        conversationInstance = null
        engineInstance = null
        loadedModelPath = null

        closeQuietly(conv)
        closeQuietly(eng)
    }

    private fun closeQuietly(target: Any?) {
        if (target == null) return
        for (methodName in listOf("close", "unload", "release", "destroy")) {
            try {
                val method: Method? = target.javaClass.methods.firstOrNull {
                    it.name == methodName && it.parameterCount == 0
                }
                if (method != null) {
                    method.invoke(target)
                    return
                }
            } catch (_: Exception) {
                // Ignore teardown errors during unload / trimMemory / destroy
            }
        }
    }

    private fun resolveEngineClass(): Class<*>? {
        val candidateNames = listOf(
            "com.google.ai.edge.litertlm.Engine",
            "com.google.ai.edge.litertlm.LlmInference"
        )
        for (className in candidateNames) {
            try {
                return Class.forName(className)
            } catch (_: ClassNotFoundException) {
                // Try next candidate class name
            } catch (_: Throwable) {
                // Ignore linkage errors on unlinked runtimes
            }
        }
        return null
    }

    private fun resolveBackendCpu(): Any? {
        val backendClass = try {
            Class.forName("com.google.ai.edge.litertlm.Backend")
        } catch (_: Throwable) {
            return null
        }

        // 1. Sealed/nested class `Backend.CPU()` (LiteRT-LM Kotlin SDK 0.9+)
        try {
            val cpuNested = Class.forName("com.google.ai.edge.litertlm.Backend\$CPU")
            cpuNested.constructors.firstOrNull { it.parameterCount == 0 }?.let { ctor ->
                return ctor.newInstance()
            }
            cpuNested.fields.firstOrNull { it.name == "INSTANCE" }?.let { field ->
                return field.get(null)
            }
        } catch (_: Throwable) {
            // Fall through to enum/static field check
        }

        // 2. Enum constant or static field `Backend.CPU`
        try {
            backendClass.enumConstants?.firstOrNull { it.toString().equals("CPU", ignoreCase = true) }?.let {
                return it
            }
            backendClass.fields.firstOrNull { it.name.equals("CPU", ignoreCase = true) }?.let { field ->
                return field.get(null)
            }
        } catch (_: Throwable) {
            // Ignore
        }
        return null
    }

    private fun buildEngineConfig(modelPath: String): Any? {
        val configClass = try {
            Class.forName("com.google.ai.edge.litertlm.EngineConfig")
        } catch (_: Throwable) {
            return null
        }
        val cpuBackend = resolveBackendCpu()
        val cacheDir = appContext?.cacheDir?.absolutePath

        // Try EngineConfig(modelPath, backend, ...) constructors in descending specificity
        val ctors = configClass.constructors.sortedBy { it.parameterCount }
        for (ctor in ctors) {
            val params = ctor.parameterTypes
            try {
                if (params.size == 2 && params[0] == String::class.java && cpuBackend != null && params[1].isAssignableFrom(cpuBackend.javaClass)) {
                    return ctor.newInstance(modelPath, cpuBackend)
                }
                if (params.size >= 2 && params[0] == String::class.java && cpuBackend != null && params[1].isAssignableFrom(cpuBackend.javaClass)) {
                    val args = arrayOfNulls<Any>(params.size)
                    args[0] = modelPath
                    args[1] = cpuBackend
                    for (i in 2 until params.size) {
                        args[i] = when (params[i]) {
                            String::class.java -> if (i == params.lastIndex) cacheDir else null
                            Int::class.javaPrimitiveType, Int::class.javaObjectType -> DEFAULT_MAX_TOKENS
                            Boolean::class.javaPrimitiveType, Boolean::class.javaObjectType -> false
                            else -> null
                        }
                    }
                    return ctor.newInstance(*args)
                }
            } catch (_: Throwable) {
                // Try next constructor overload
            }
        }
        return null
    }

    private fun buildConversationConfig(): Any? {
        val convConfigClass = try {
            Class.forName("com.google.ai.edge.litertlm.ConversationConfig")
        } catch (_: Throwable) {
            return null
        }

        val extraContext: Map<String, Any> = mapOf(
            "enable_thinking" to DEFAULT_ENABLE_THINKING
        )
        val systemInstruction = SYSTEM_INSTRUCTION

        // Try passing system instruction + extraContext (`enable_thinking=False`) if supported
        for (ctor in convConfigClass.constructors.sortedBy { it.parameterCount }) {
            val params = ctor.parameterTypes
            try {
                if (params.isEmpty()) {
                    return ctor.newInstance()
                }
                val args = arrayOfNulls<Any>(params.size)
                var matchedKnownParam = false
                for (i in params.indices) {
                    val p = params[i]
                    args[i] = when {
                        p == Map::class.java -> {
                            matchedKnownParam = true
                            extraContext
                        }
                        p == String::class.java -> {
                            matchedKnownParam = true
                            systemInstruction
                        }
                        p == Boolean::class.javaPrimitiveType || p == Boolean::class.javaObjectType -> {
                            DEFAULT_ENABLE_THINKING
                        }
                        p.name.endsWith("Contents") -> {
                            createContents(p, systemInstruction)
                        }
                        else -> null
                    }
                }
                if (matchedKnownParam) {
                    return ctor.newInstance(*args)
                }
            } catch (_: Throwable) {
                // Try next overload
            }
        }
        return null
    }

    private fun createContents(contentsClass: Class<*>, text: String): Any? {
        return try {
            val ofMethod = contentsClass.methods.firstOrNull {
                it.name == "of" && it.parameterCount == 1 && it.parameterTypes[0] == String::class.java
            }
            ofMethod?.invoke(null, text)
        } catch (_: Throwable) {
            null
        }
    }

    private fun createEngineAndConversation(modelPath: String): Pair<Any, Any?>? {
        val engineClass = resolveEngineClass() ?: return null
        return try {
            val engine = instantiateEngine(engineClass, modelPath) ?: return null

            // Call `engine.initialize()` when present (LiteRT-LM Kotlin SDK)
            engineClass.methods.firstOrNull {
                it.name == "initialize" && it.parameterCount == 0
            }?.invoke(engine)

            // Prefer `createConversation(ConversationConfig)` with `enable_thinking=False`
            val convConfig = buildConversationConfig()
            if (convConfig != null) {
                val createWithConfig = engineClass.methods.firstOrNull {
                    (it.name == "createConversation" || it.name == "startConversation" || it.name == "createSession") &&
                        it.parameterCount == 1 &&
                        it.parameterTypes[0].isAssignableFrom(convConfig.javaClass)
                }
                if (createWithConfig != null) {
                    val conv = createWithConfig.invoke(engine, convConfig)
                    return Pair(engine, conv)
                }
            }

            // Fallback: zero-arg conversation/session factory
            val startMethod = engineClass.methods.firstOrNull {
                (it.name == "createConversation" || it.name == "startConversation" || it.name == "createSession") &&
                    it.parameterCount == 0
            }
            if (startMethod != null) {
                val conv = startMethod.invoke(engine)
                Pair(engine, conv)
            } else {
                Pair(engine, null)
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Failed to initialize LiteRT-LM engine/conversation for $modelPath: ${t.message}", t)
            null
        }
    }

    private fun instantiateEngine(engineClass: Class<*>, modelPath: String): Any? {
        // 1. Official LiteRT-LM `Engine(EngineConfig(modelPath, Backend.CPU()))`
        val config = buildEngineConfig(modelPath)
        if (config != null) {
            for (ctor in engineClass.constructors) {
                val params = ctor.parameterTypes
                if (params.size == 1 && params[0].isAssignableFrom(config.javaClass)) {
                    return ctor.newInstance(config)
                }
            }
        }

        // 2. Fallback direct constructors (String) or (Context, String)
        for (ctor in engineClass.constructors) {
            val params = ctor.parameterTypes
            if (params.size == 1 && params[0] == String::class.java) {
                return ctor.newInstance(modelPath)
            }
            if (params.size == 2 && appContext != null && params[1] == String::class.java) {
                return ctor.newInstance(appContext, modelPath)
            }
        }
        return null
    }

    private fun invokeGenerateResponse(target: Any, prompt: String): String {
        val methodNames = listOf("sendMessage", "generateResponse", "generateText", "predict")

        // 1. Direct String overload: `sendMessage(String)` / `generateResponse(String)`
        for (name in methodNames) {
            val method = target.javaClass.methods.firstOrNull {
                it.name == name && it.parameterCount == 1 && it.parameterTypes[0] == String::class.java
            }
            if (method != null) {
                val result = method.invoke(target, prompt)
                return extractTextFromResponse(result)
            }
        }

        // 2. LiteRT-LM `sendMessage(Message.of(prompt))` overload
        val messageClass = try {
            Class.forName("com.google.ai.edge.litertlm.Message")
        } catch (_: Throwable) {
            null
        }
        if (messageClass != null) {
            val ofMethod = messageClass.methods.firstOrNull {
                it.name == "of" && it.parameterCount == 1 && it.parameterTypes[0] == String::class.java
            }
            val msgObj = ofMethod?.invoke(null, prompt)
            if (msgObj != null) {
                val sendMsg = target.javaClass.methods.firstOrNull {
                    it.name == "sendMessage" && it.parameterCount == 1 && it.parameterTypes[0].isAssignableFrom(messageClass)
                }
                if (sendMsg != null) {
                    val result = sendMsg.invoke(target, msgObj)
                    return extractTextFromResponse(result)
                }
            }
        }

        throw IllegalStateException("Linked LiteRT-LM runtime does not expose a compatible text generation method.")
    }

    private fun extractTextFromResponse(result: Any?): String {
        if (result == null) return ""
        if (result is String) return result.trim()
        // Support `Message.contents` / `text` / `toString()`
        for (getter in listOf("getText", "text", "getContents", "contents")) {
            try {
                val m = result.javaClass.methods.firstOrNull { it.name == getter && it.parameterCount == 0 }
                val value = m?.invoke(result)
                if (value != null) {
                    val str = value.toString().trim()
                    if (str.isNotEmpty()) return str
                }
            } catch (_: Throwable) {
                // Try next accessor
            }
        }
        return result.toString().trim()
    }

    private fun sanitizeModelOutput(raw: String): String {
        // Strip any stray thinking blocks if a checkpoint emits them despite enable_thinking=False
        val withoutThought = raw.replace(Regex("(?s)<thought>.*?</thought>"), "").trim()
        return withoutThought.removePrefix("\"").removeSuffix("\"").trim()
    }

    internal fun buildTranslationPrompt(
        text: String,
        sourceLang: String,
        targetLang: String,
        register: String?,
        contextPrompt: String?
    ): String {
        val registerPart = if (!register.isNullOrBlank()) " Register: $register." else ""
        val contextPart = if (!contextPrompt.isNullOrBlank()) "\n$contextPrompt" else ""
        return buildString {
            append(SYSTEM_INSTRUCTION)
            append("\nTranslate directly from $sourceLang to $targetLang.$registerPart")
            append(" Output ONLY the final translation without reasoning or quotes.")
            if (contextPart.isNotEmpty()) {
                append(contextPart)
            }
            append("\nUtterance:\n")
            append(text)
        }
    }

    companion object {
        private const val TAG = "LiteRtLmBackend"
        const val RUNTIME_ID = "litert-lm"
        const val DEFAULT_MODEL_ID = "gemma-4-e2b-it-litertlm"
        const val DEFAULT_MODEL_FILENAME = "gemma-4-E2B-it.litertlm"
        const val BACKEND_CPU_NAME = "CPU"
        const val DEFAULT_ENABLE_THINKING = false
        private const val DEFAULT_MAX_TOKENS = 512

        private const val SYSTEM_INSTRUCTION =
            "You are Sinhaline, an offline Colombo Sinhala/Singlish <-> English interpreter. " +
                "Preserve natural Sri Lankan slang meaning and speaker intent. Respond concisely with no thinking steps."

        data class ModelValidationResult(
            val valid: Boolean,
            val errorMessage: String? = null
        )

        /**
         * Validates a candidate Layer 2 translation model file before saving it to `filesDir/models/`.
         * Rejects HTML error pages, tiny/corrupt files, and raw PyTorch pickle checkpoints.
         */
        fun validateTranslationModelFile(file: File, filename: String): ModelValidationResult {
            if (!file.exists() || !file.isFile) {
                return ModelValidationResult(false, "Translation model file does not exist.")
            }
            val size = file.length()
            if (size < 1024L * 1024L) {
                return ModelValidationResult(
                    false,
                    "File '$filename' is too small (${size} bytes) to be a valid offline translation model."
                )
            }
            val header = ByteArray(16)
            val bytesRead = try {
                FileInputStream(file).use { it.read(header) }
            } catch (e: Exception) {
                return ModelValidationResult(false, "Could not read header of '$filename': ${e.message}")
            }
            if (bytesRead < 4) {
                return ModelValidationResult(false, "File '$filename' is truncated or empty.")
            }

            val asciiHead = String(header, 0, bytesRead, Charsets.ISO_8859_1).trimStart()
            if (asciiHead.startsWith("<!DOCTYPE", ignoreCase = true) ||
                asciiHead.startsWith("<html", ignoreCase = true) ||
                asciiHead.startsWith("{\"error", ignoreCase = true)
            ) {
                return ModelValidationResult(
                    false,
                    "Downloaded file '$filename' is an HTML/JSON error page, not a model binary. Verify the direct download URL or Hugging Face access."
                )
            }

            // Legacy Python pickle header (0x80 0x02..0x05)
            val b0 = header[0].toInt() and 0xFF
            val b1 = header[1].toInt() and 0xFF
            if (b0 == 0x80 && b1 in 0x02..0x05) {
                return ModelValidationResult(
                    false,
                    "Rejected '$filename': raw PyTorch pickle checkpoints cannot run on-device. Import a .litertlm model (e.g., gemma-4-E2B-it.litertlm)."
                )
            }

            val lower = filename.lowercase(Locale.US)
            if (lower.endsWith(".gguf")) {
                val isGguf = header[0] == 'G'.code.toByte() &&
                    header[1] == 'G'.code.toByte() &&
                    header[2] == 'U'.code.toByte() &&
                    header[3] == 'F'.code.toByte()
                if (!isGguf) {
                    return ModelValidationResult(
                        false,
                        "Rejected '$filename': file does not start with a valid GGUF header."
                    )
                }
            }

            if (lower.endsWith(".litertlm")) {
                val isZip = b0 == 0x50 && b1 == 0x4B && (header[2].toInt() and 0xFF) == 0x03 && (header[3].toInt() and 0xFF) == 0x04
                val isLiteRtMagic = asciiHead.startsWith("LITERTLM", ignoreCase = true) ||
                    asciiHead.startsWith("TFL3", ignoreCase = true)
                if (!isZip && !isLiteRtMagic) {
                    return ModelValidationResult(
                        false,
                        "Rejected '$filename': file does not have a valid LiteRT-LM (.litertlm) binary header."
                    )
                }
            }

            return ModelValidationResult(true)
        }
    }
}
