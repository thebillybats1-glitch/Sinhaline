package lk.sinhaline.app.tts

import android.content.Intent
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import com.getcapacitor.JSObject
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.CapacitorPlugin
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap

@CapacitorPlugin(name = "SinhalineTts")
class SinhalineTtsPlugin : Plugin() {

    private var tts: TextToSpeech? = null
    @Volatile
    private var engineReady = false
    @Volatile
    private var lastInitError: String? = null
    private val pendingInitCalls: MutableList<PluginCall> = mutableListOf()
    private val activeSpeakCalls: ConcurrentHashMap<String, PluginCall> = ConcurrentHashMap()
    private val initLock = Any()

    override fun load() {
        super.load()
        ensureInitialized(null)
    }

    private fun ensureInitialized(call: PluginCall?) {
        synchronized(initLock) {
            if (tts != null) {
                if (engineReady) {
                    call?.let { resolveStatusCall(it) }
                } else if (call != null) {
                    pendingInitCalls.add(call)
                }
                return
            }

            if (call != null) {
                pendingInitCalls.add(call)
            }

            val ctx = context
            val instance = TextToSpeech(ctx) { status ->
                val waiting: List<PluginCall>
                synchronized(initLock) {
                    if (status == TextToSpeech.SUCCESS) {
                        engineReady = true
                        lastInitError = null
                        tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                            override fun onStart(utteranceId: String?) {
                                // Playback started on Android TextToSpeech engine
                            }

                            override fun onDone(utteranceId: String?) {
                                val id = utteranceId ?: return
                                val active = activeSpeakCalls.remove(id) ?: return
                                val ret = JSObject()
                                ret.put("completed", true)
                                ret.put("utteranceId", id)
                                active.resolve(ret)
                            }

                            @Deprecated("Deprecated in Java")
                            override fun onError(utteranceId: String?) {
                                val id = utteranceId ?: return
                                val active = activeSpeakCalls.remove(id) ?: return
                                active.reject("Android TextToSpeech playback failed.")
                            }

                            override fun onError(utteranceId: String?, errorCode: Int) {
                                val id = utteranceId ?: return
                                val active = activeSpeakCalls.remove(id) ?: return
                                active.reject("Android TextToSpeech playback error ($errorCode).")
                            }
                        })
                    } else {
                        engineReady = false
                        lastInitError = "TextToSpeech initialization failed with status $status."
                    }
                    waiting = pendingInitCalls.toList()
                    pendingInitCalls.clear()
                }

                for (pending in waiting) {
                    resolveStatusCall(pending)
                }
            }
            tts = instance
        }
    }

    private data class VoiceMatch(
        val locale: Locale,
        val voiceName: String
    )

    private fun findSinhalaVoiceMatch(): VoiceMatch? {
        val engine = tts ?: return null
        if (!engineReady) return null

        val siLk = Locale.Builder().setLanguage("si").setRegion("LK").build()
        val siOnly = Locale.Builder().setLanguage("si").build()

        try {
            val voices = engine.voices
            if (voices != null) {
                val exactSiLk = voices.firstOrNull { v ->
                    val loc = v.locale
                    loc != null &&
                        loc.language.equals("si", ignoreCase = true) &&
                        loc.country.equals("LK", ignoreCase = true)
                }
                if (exactSiLk != null) {
                    return VoiceMatch(
                        locale = exactSiLk.locale ?: siLk,
                        voiceName = exactSiLk.name ?: "si-LK"
                    )
                }

                val anySi = voices.firstOrNull { v ->
                    val loc = v.locale
                    (loc != null && loc.language.equals("si", ignoreCase = true)) ||
                        (v.name?.contains("sinhala", ignoreCase = true) == true)
                }
                if (anySi != null) {
                    return VoiceMatch(
                        locale = anySi.locale ?: siOnly,
                        voiceName = anySi.name ?: "si"
                    )
                }
            }
        } catch (_: Exception) {
            // Fall back to queryLocaleAvailability below
        }

        val availabilityLk = try {
            engine.isLanguageAvailable(siLk)
        } catch (_: Exception) {
            TextToSpeech.LANG_NOT_SUPPORTED
        }
        if (availabilityLk >= TextToSpeech.LANG_AVAILABLE) {
            return VoiceMatch(locale = siLk, voiceName = "si-LK")
        }

        val availabilitySi = try {
            engine.isLanguageAvailable(siOnly)
        } catch (_: Exception) {
            TextToSpeech.LANG_NOT_SUPPORTED
        }
        if (availabilitySi >= TextToSpeech.LANG_AVAILABLE) {
            return VoiceMatch(locale = siOnly, voiceName = "si")
        }

        return null
    }

    private fun buildStatusObject(): JSObject {
        val match = findSinhalaVoiceMatch()
        val ret = JSObject()
        ret.put("supported", engineReady)
        ret.put("hasSinhalaVoice", match != null)
        ret.put("voiceName", match?.voiceName ?: "")
        ret.put("lang", match?.locale?.toLanguageTag() ?: "")
        lastInitError?.let { ret.put("error", it) }
        return ret
    }

    private fun resolveStatusCall(call: PluginCall) {
        call.resolve(buildStatusObject())
    }

    @PluginMethod
    fun getStatus(call: PluginCall) {
        ensureInitialized(call)
    }

    @PluginMethod
    fun speak(call: PluginCall) {
        val text = call.getString("text")?.trim()
        if (text.isNullOrEmpty()) {
            call.reject("text is required.")
            return
        }

        ensureInitialized(null)
        val engine = tts
        if (engine == null || !engineReady) {
            call.reject(lastInitError ?: "Android TextToSpeech is not ready.")
            return
        }

        val match = findSinhalaVoiceMatch()
        if (match == null) {
            call.reject("No Sinhala (si-LK / si) voice installed on this Android device.")
            return
        }

        val rate = (call.getDouble("rate") ?: 0.92).toFloat().coerceIn(0.25f, 3.0f)
        val pitch = (call.getDouble("pitch") ?: 1.0).toFloat().coerceIn(0.25f, 2.5f)
        val utteranceId = "sinhaline_tts_${UUID.randomUUID()}"

        try {
            engine.language = match.locale
            engine.setSpeechRate(rate)
            engine.setPitch(pitch)

            val params = Bundle().apply {
                putString(TextToSpeech.Engine.KEY_PARAM_UTTERANCE_ID, utteranceId)
            }
            activeSpeakCalls[utteranceId] = call
            val status = engine.speak(text, TextToSpeech.QUEUE_FLUSH, params, utteranceId)
            if (status == TextToSpeech.ERROR) {
                activeSpeakCalls.remove(utteranceId)
                call.reject("Android TextToSpeech rejected speak request.")
            }
        } catch (e: Exception) {
            activeSpeakCalls.remove(utteranceId)
            call.reject("Android TextToSpeech speak error: ${e.message}", e)
        }
    }

    @PluginMethod
    fun stop(call: PluginCall) {
        stopInternal()
        val ret = JSObject()
        ret.put("stopped", true)
        call.resolve(ret)
    }

    private fun stopInternal() {
        try {
            tts?.stop()
        } catch (_: Exception) {
            // ignore stop errors
        }
        val activeEntries = activeSpeakCalls.entries.toList()
        activeSpeakCalls.clear()
        for ((id, pending) in activeEntries) {
            val ret = JSObject()
            ret.put("completed", false)
            ret.put("stopped", true)
            ret.put("utteranceId", id)
            pending.resolve(ret)
        }
    }

    override fun handleOnDestroy() {
        stopInternal()
        synchronized(initLock) {
            val waiting = pendingInitCalls.toList()
            pendingInitCalls.clear()
            for (pending in waiting) {
                pending.reject("SinhalineTtsPlugin destroyed.")
            }
            engineReady = false
            try {
                tts?.shutdown()
            } catch (_: Exception) {
                // ignore shutdown errors
            }
            tts = null
        }
        super.handleOnDestroy()
    }
}
