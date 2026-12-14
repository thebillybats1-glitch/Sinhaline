package lk.sinhaline.app.translate

import android.content.Context
import java.lang.reflect.Method

/**
 * Native translation backend wired for Google LiteRT-LM (`runtimeId = "litert-lm"`).
 * Uses safe reflection/class checks so the Android project compiles cleanly whether or not
 * LiteRT-LM Gradle artifacts are bundled in the current build variant, while executing
 * model load, inference, and unload safely.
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

    override fun isLinked(): Boolean {
        return synchronized(lock) {
            resolveEngineClass() != null
        }
    }

    override fun load(modelPath: String): Boolean {
        val trimmedPath = modelPath.trim()
        if (trimmedPath.isEmpty()) return false

        return synchronized(lock) {
            if (!isLinked()) {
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
            true
        }
    }

    override fun unload() {
        synchronized(lock) {
            unloadLocked()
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

        val prompt = buildTranslationPrompt(cleanText, sourceLang, targetLang, register, contextPrompt)
        return invokeGenerateResponse(session, prompt)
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

    private fun createEngineAndConversation(modelPath: String): Pair<Any, Any?>? {
        val engineClass = resolveEngineClass() ?: return null
        return try {
            val engine = instantiateEngine(engineClass, modelPath) ?: return null
            val startMethod = engineClass.methods.firstOrNull {
                it.name == "startConversation" || it.name == "createSession"
            }
            if (startMethod != null && startMethod.parameterCount == 0) {
                val conv = startMethod.invoke(engine)
                Pair(engine, conv)
            } else {
                Pair(engine, null)
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun instantiateEngine(engineClass: Class<*>, modelPath: String): Any? {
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
        for (name in methodNames) {
            val method = target.javaClass.methods.firstOrNull {
                it.name == name && it.parameterCount == 1 && it.parameterTypes[0] == String::class.java
            }
            if (method != null) {
                val result = method.invoke(target, prompt)
                return result?.toString()?.trim().orEmpty()
            }
        }
        throw IllegalStateException("Linked LiteRT-LM runtime does not expose a compatible text generation method.")
    }

    private fun buildTranslationPrompt(
        text: String,
        sourceLang: String,
        targetLang: String,
        register: String?,
        contextPrompt: String?
    ): String {
        val registerPart = if (!register.isNullOrBlank()) " (register: $register)" else ""
        val contextPart = if (!contextPrompt.isNullOrBlank()) "\nContext: $contextPrompt" else ""
        return "Translate from $sourceLang to $targetLang$registerPart$contextPart:\n$text"
    }
}
