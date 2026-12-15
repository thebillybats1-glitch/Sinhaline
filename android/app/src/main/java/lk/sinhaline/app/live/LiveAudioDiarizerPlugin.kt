package lk.sinhaline.app.live

import android.Manifest
import android.content.ComponentCallbacks2
import android.content.Intent
import android.content.pm.PackageManager
import android.media.MediaPlayer
import android.os.Build
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import com.getcapacitor.JSArray
import com.getcapacitor.JSObject
import com.getcapacitor.PermissionState
import com.getcapacitor.Plugin
import com.getcapacitor.PluginCall
import com.getcapacitor.PluginMethod
import com.getcapacitor.annotation.CapacitorPlugin
import com.getcapacitor.annotation.Permission
import com.getcapacitor.annotation.PermissionCallback
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors

/**
 * Capacitor plugin bridging WebView controls to [SinhalineLiveListenService],
 * [PcmRingBuffer] ("Catch That" 15s), [RawWavVault], and [UtteranceVaultStore].
 */
@CapacitorPlugin(
    name = "LiveAudioDiarizer",
    permissions = [
        Permission(
            alias = "microphone",
            strings = [Manifest.permission.RECORD_AUDIO]
        ),
        Permission(
            alias = "notifications",
            strings = [Manifest.permission.POST_NOTIFICATIONS]
        ),
        Permission(
            alias = "bluetooth",
            strings = [Manifest.permission.BLUETOOTH_CONNECT]
        )
    ]
)
class LiveAudioDiarizerPlugin : Plugin(), LiveListenServiceListener {

    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val playerLock = Any()
    private var mediaPlayer: MediaPlayer? = null

    private lateinit var vaultStore: UtteranceVaultStore
    private lateinit var wavVault: RawWavVault
    private lateinit var packExporter: FineTunePackExporter

    override fun load() {
        super.load()
        vaultStore = UtteranceVaultStore(context)
        wavVault = RawWavVault(context)
        packExporter = FineTunePackExporter(context)
        LiveListenServiceBridge.listener = this
    }

    @PluginMethod
    fun getStatus(call: PluginCall) {
        ioExecutor.execute {
            try {
                val svc = LiveListenServiceBridge.activeService
                val hasMic = ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.RECORD_AUDIO
                ) == PackageManager.PERMISSION_GRANTED

                val ret = JSObject()
                ret.put("supported", true)
                ret.put("running", svc?.isRunning() ?: false)
                ret.put("paused", svc?.isPaused() ?: false)
                ret.put("sessionId", svc?.currentSessionId ?: "")
                ret.put("scenario", svc?.currentScenario?.id ?: "cafeteria")
                ret.put("audioSource", svc?.activeAudioSourceName ?: "none")
                ret.put("bluetoothRouted", svc?.bluetoothRouted ?: false)
                ret.put("bufferedMs", svc?.getBufferedDurationMs() ?: 0L)
                ret.put("hasMicPermission", hasMic)
                ret.put("vaultBytes", wavVault.totalVaultBytes())
                ret.put("unverifiedClips", vaultStore.countUnverifiedClips())
                ret.put("denoiserActive", svc?.isDenoiserActive() ?: false)
                ret.put("denoiserBackend", svc?.getDenoiserBackend() ?: DeepFilterNet3Enhancer.BACKEND_PASSTHROUGH)
                ret.put("vadBackend", svc?.getVadBackend() ?: SherpaOnnxVadDiarizer.BACKEND_VAD_RMS_FALLBACK)
                ret.put("diarizerBackend", svc?.getDiarizerBackend() ?: SherpaOnnxVadDiarizer.BACKEND_DIARIZER_ACOUSTIC_FALLBACK)
                val clustersArr = JSArray()
                svc?.listSpeakerClusters()?.forEach { clustersArr.put(it.toJSObject()) }
                ret.put("clusters", clustersArr)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to read LiveAudioDiarizer status: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun startSession(call: PluginCall) {
        if (getPermissionState("microphone") != PermissionState.GRANTED) {
            requestPermissionForAlias("microphone", call, "handleMicPermissionResult")
            return
        }
        startSessionInternal(call)
    }

    @PermissionCallback
    private fun handleMicPermissionResult(call: PluginCall) {
        if (getPermissionState("microphone") != PermissionState.GRANTED) {
            call.reject("Microphone permission is required for Live Listen.")
            return
        }
        startSessionInternal(call)
    }

    private fun startSessionInternal(call: PluginCall) {
        val scenario = call.getString("scenario")?.trim()?.ifEmpty { "cafeteria" } ?: "cafeteria"
        val preferBluetoothMic = call.getBoolean("preferBluetoothMic") ?: false
        val sessionId = call.getString("sessionId")?.trim()?.ifEmpty { null }
            ?: "sess_${UUID.randomUUID()}"
        val denoiserMode = call.getString("denoiserMode")?.trim()?.ifEmpty { null }
        val minSilenceMs = call.getInt("minSilenceMs")
        val maxSpeakers = call.getInt("maxSpeakers")
        val clusterThreshold = call.getFloat("clusterThreshold")

        // Best-effort notification permission request on Android 13+ (non-blocking)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            getPermissionState("notifications") != PermissionState.GRANTED
        ) {
            try {
                activity?.requestPermissions(
                    arrayOf(Manifest.permission.POST_NOTIFICATIONS),
                    9101
                )
            } catch (_: Exception) {
                // Foreground service still runs even if notification is suppressed
            }
        }

        try {
            val intent = Intent(context, SinhalineLiveListenService::class.java).apply {
                action = SinhalineLiveListenService.ACTION_START
                putExtra(SinhalineLiveListenService.EXTRA_SESSION_ID, sessionId)
                putExtra(SinhalineLiveListenService.EXTRA_SCENARIO, scenario)
                putExtra(SinhalineLiveListenService.EXTRA_PREFER_BT, preferBluetoothMic)
                if (denoiserMode != null) putExtra(SinhalineLiveListenService.EXTRA_DENOISER_MODE, denoiserMode)
                if (minSilenceMs != null) putExtra(SinhalineLiveListenService.EXTRA_MIN_SILENCE_MS, minSilenceMs)
                if (maxSpeakers != null) putExtra(SinhalineLiveListenService.EXTRA_MAX_SPEAKERS, maxSpeakers)
                if (clusterThreshold != null) putExtra(SinhalineLiveListenService.EXTRA_CLUSTER_THRESHOLD, clusterThreshold)
            }
            ContextCompat.startForegroundService(context, intent)

            val ret = JSObject()
            ret.put("started", true)
            ret.put("sessionId", sessionId)
            ret.put("scenario", scenario)
            call.resolve(ret)
        } catch (e: Exception) {
            call.reject("Failed to start SinhalineLiveListenService: ${e.message}", e)
        }
    }

    @PluginMethod
    fun pauseSession(call: PluginCall) {
        val svc = LiveListenServiceBridge.activeService
        if (svc == null || !svc.isRunning()) {
            val ret = JSObject()
            ret.put("paused", false)
            call.resolve(ret)
            return
        }
        svc.setPaused(true)
        val ret = JSObject()
        ret.put("paused", true)
        call.resolve(ret)
    }

    @PluginMethod
    fun resumeSession(call: PluginCall) {
        val svc = LiveListenServiceBridge.activeService
        if (svc == null || !svc.isRunning()) {
            call.reject("No active Live Listen session to resume.")
            return
        }
        svc.setPaused(false)
        val ret = JSObject()
        ret.put("paused", false)
        call.resolve(ret)
    }

    @PluginMethod
    fun stopSession(call: PluginCall) {
        val svc = LiveListenServiceBridge.activeService
        if (svc != null) {
            svc.stopCaptureAndSelf()
        } else {
            val intent = Intent(context, SinhalineLiveListenService::class.java).apply {
                action = SinhalineLiveListenService.ACTION_STOP
            }
            context.stopService(intent)
        }
        val ret = JSObject()
        ret.put("stopped", true)
        call.resolve(ret)
    }

    @PluginMethod
    fun setScenario(call: PluginCall) {
        val scenario = call.getString("scenario")?.trim()?.ifEmpty { "cafeteria" } ?: "cafeteria"
        val denoiserMode = call.getString("denoiserMode")?.trim()?.ifEmpty { null }
        val minSilenceMs = call.getInt("minSilenceMs")
        val maxSpeakers = call.getInt("maxSpeakers")
        val clusterThreshold = call.getFloat("clusterThreshold")
        LiveListenServiceBridge.activeService?.updateScenario(
            scenarioId = scenario,
            denoiserMode = denoiserMode,
            minSilenceMs = minSilenceMs,
            maxSpeakers = maxSpeakers,
            clusterThreshold = clusterThreshold
        )
        val ret = JSObject()
        ret.put("scenario", scenario)
        call.resolve(ret)
    }

    @PluginMethod
    fun renameSpeakerCluster(call: PluginCall) {
        val clusterId = call.getString("clusterId")?.trim()
        val label = call.getString("label")?.trim()
        val sessionId = call.getString("sessionId")?.trim()?.ifEmpty { null }
        if (clusterId.isNullOrEmpty() || label.isNullOrEmpty()) {
            call.reject("clusterId and label are required.")
            return
        }

        ioExecutor.execute {
            try {
                val svc = LiveListenServiceBridge.activeService
                if (svc == null) {
                    call.reject("No active Live Listen session for speaker cluster rename.")
                    return@execute
                }
                val (renamed, updatedClips) = svc.renameSpeakerCluster(clusterId, label, sessionId)
                if (renamed == null) {
                    call.reject("Speaker cluster not found: $clusterId")
                    return@execute
                }
                val ret = JSObject()
                ret.put("clusterId", renamed.clusterId)
                ret.put("oldLabel", renamed.oldLabel)
                ret.put("label", renamed.newLabel)
                ret.put("updatedClips", updatedClips)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to rename speaker cluster: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun listSpeakerClusters(call: PluginCall) {
        val svc = LiveListenServiceBridge.activeService
        val arr = JSArray()
        svc?.listSpeakerClusters()?.forEach { arr.put(it.toJSObject()) }
        val ret = JSObject()
        ret.put("clusters", arr)
        call.resolve(ret)
    }

    @PluginMethod
    fun catchLast15s(call: PluginCall) {
        val seconds = (call.getInt("seconds") ?: SinhalineLiveListenService.RING_BUFFER_SECONDS)
            .coerceIn(1, SinhalineLiveListenService.RING_BUFFER_SECONDS)
        val svc = LiveListenServiceBridge.activeService
        if (svc == null || !svc.isRunning()) {
            call.reject("Live Listen is not running; nothing buffered to catch.")
            return
        }

        ioExecutor.execute {
            try {
                val event = svc.catchLastSeconds(seconds)
                if (event == null) {
                    call.reject("Ring buffer is currently empty.")
                    return@execute
                }
                val ret = event.clip.toJSObject()
                ret.put("audioBase64", event.audioBase64)
                ret.put("reason", event.reason)
                ret.put("audioEndMs", event.audioEndMs)
                event.clusterId?.let { ret.put("clusterId", it) }
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to catch last ${seconds}s: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun listClips(call: PluginCall) {
        val sessionId = call.getString("sessionId")
        val status = call.getString("verificationStatus")
        val limit = call.getInt("limit") ?: 200

        ioExecutor.execute {
            try {
                val clips = vaultStore.listClips(sessionId, status, limit)
                val arr = JSArray()
                for (clip in clips) {
                    arr.put(clip.toJSObject())
                }
                val ret = JSObject()
                ret.put("clips", arr)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to list utterance clips: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun getClip(call: PluginCall) {
        val id = call.getString("id")?.trim()
        if (id.isNullOrEmpty()) {
            call.reject("id is required.")
            return
        }
        ioExecutor.execute {
            try {
                val clip = vaultStore.getClip(id)
                if (clip == null) {
                    call.reject("Utterance clip not found: $id")
                    return@execute
                }
                call.resolve(clip.toJSObject())
            } catch (e: Exception) {
                call.reject("Failed to read utterance clip: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun updateClip(call: PluginCall) {
        val id = call.getString("id")?.trim()
        if (id.isNullOrEmpty()) {
            call.reject("id is required.")
            return
        }
        val speakerLabel = call.getString("speakerLabel")
        val whisperTranscript = call.getString("whisperTranscript")
        val gemmaTranslation = call.getString("gemmaTranslation")
        val correctedTranscript = call.getString("correctedTranscript")
        val correctedTranslation = call.getString("correctedTranslation")
        val verificationStatus = call.getString("verificationStatus")
        val latencyJson = call.getString("latencyJson")

        ioExecutor.execute {
            try {
                val updated = vaultStore.updateClip(
                    id = id,
                    speakerLabel = speakerLabel,
                    whisperTranscript = whisperTranscript,
                    gemmaTranslation = gemmaTranslation,
                    correctedTranscript = correctedTranscript,
                    correctedTranslation = correctedTranslation,
                    verificationStatus = verificationStatus,
                    latencyJson = latencyJson
                )
                val ret = JSObject()
                ret.put("updated", updated)
                vaultStore.getClip(id)?.let { ret.put("clip", it.toJSObject()) }
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to update utterance clip: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun recordLatencyTelemetry(call: PluginCall) {
        val id = call.getString("id")?.trim()
        val audioEndMs = call.getLong("audioEndMs") ?: call.getLong("audio_end_ms")
        if (id.isNullOrEmpty() || audioEndMs == null) {
            call.reject("id and audioEndMs are required.")
            return
        }
        val sttDoneMs = call.getLong("sttDoneMs") ?: call.getLong("stt_done_ms")
        val translateDoneMs = call.getLong("translateDoneMs") ?: call.getLong("translate_done_ms")
        val sttLatencyMs = call.getLong("sttLatencyMs") ?: call.getLong("stt_latency_ms")
        val translateLatencyMs = call.getLong("translateLatencyMs") ?: call.getLong("translate_latency_ms")
        val totalE2eMs = call.getLong("totalE2eMs") ?: call.getLong("total_e2e_ms")
        val sttEngine = call.getString("sttEngine") ?: call.getString("stt_engine")
        val translationEngine = call.getString("translationEngine") ?: call.getString("translation_engine")

        ioExecutor.execute {
            try {
                val telemetry = UtteranceLatencyTelemetry(
                    audioEndMs = audioEndMs,
                    sttDoneMs = sttDoneMs,
                    translateDoneMs = translateDoneMs,
                    sttLatencyMs = sttLatencyMs,
                    translateLatencyMs = translateLatencyMs,
                    totalE2eMs = totalE2eMs,
                    sttEngine = sttEngine,
                    translationEngine = translationEngine
                )
                val updated = vaultStore.updateClipLatency(id, telemetry)
                val ret = JSObject()
                ret.put("updated", updated)
                ret.put("latencyJson", telemetry.toJson())
                vaultStore.getClip(id)?.let { ret.put("clip", it.toJSObject()) }
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to record latency telemetry: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun deleteClip(call: PluginCall) {
        val id = call.getString("id")?.trim()
        if (id.isNullOrEmpty()) {
            call.reject("id is required.")
            return
        }
        ioExecutor.execute {
            try {
                val existing = vaultStore.getClip(id)
                var freedBytes = 0L
                if (existing != null) {
                    freedBytes = wavVault.deleteWav(existing.rawWavPath)
                }
                val deleted = vaultStore.deleteClip(id)
                val ret = JSObject()
                ret.put("deleted", deleted)
                ret.put("freedBytes", freedBytes)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to delete utterance clip: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun playClip(call: PluginCall) {
        val id = call.getString("id")?.trim()
        val directPath = call.getString("rawWavPath")?.trim()
        if (id.isNullOrEmpty() && directPath.isNullOrEmpty()) {
            call.reject("id or rawWavPath is required.")
            return
        }

        ioExecutor.execute {
            try {
                val path = directPath?.takeIf { it.isNotBlank() }
                    ?: vaultStore.getClip(id!!)?.rawWavPath
                if (path.isNullOrBlank()) {
                    call.reject("Audio clip not found.")
                    return@execute
                }
                val file = File(path)
                if (!file.exists() || !file.isFile) {
                    call.reject("Raw WAV file does not exist on disk.")
                    return@execute
                }

                var durationMs = 0
                synchronized(playerLock) {
                    releasePlayerLocked()
                    val player = MediaPlayer()
                    player.setDataSource(file.absolutePath)
                    player.setOnCompletionListener { mp ->
                        synchronized(playerLock) {
                            if (mediaPlayer === mp) {
                                releasePlayerLocked()
                            }
                        }
                        val ev = JSObject()
                        ev.put("id", id ?: "")
                        ev.put("completed", true)
                        notifyListeners("clipPlaybackEnded", ev)
                    }
                    player.setOnErrorListener { mp, _, _ ->
                        synchronized(playerLock) {
                            if (mediaPlayer === mp) {
                                releasePlayerLocked()
                            }
                        }
                        true
                    }
                    player.prepare()
                    durationMs = player.duration.coerceAtLeast(0)
                    player.start()
                    mediaPlayer = player
                }

                val ret = JSObject()
                ret.put("playing", true)
                ret.put("durationMs", durationMs)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to play raw WAV clip: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun stopClipPlayback(call: PluginCall) {
        synchronized(playerLock) {
            releasePlayerLocked()
        }
        val ret = JSObject()
        ret.put("stopped", true)
        call.resolve(ret)
    }

    @PluginMethod
    fun exportFineTunePack(call: PluginCall) {
        val onlyVerifiedOrEdited = call.getBoolean("onlyVerifiedOrEdited") ?: true
        val idsArray = call.getArray("clipIds")
        val clipIds = if (idsArray != null && idsArray.length() > 0) {
            (0 until idsArray.length()).mapNotNull { idx ->
                idsArray.optString(idx)?.trim()?.takeIf { it.isNotEmpty() }
            }
        } else {
            null
        }

        ioExecutor.execute {
            try {
                val result = packExporter.exportPack(
                    store = vaultStore,
                    clipIds = clipIds,
                    onlyVerifiedOrEdited = onlyVerifiedOrEdited
                )
                val uri = FileProvider.getUriForFile(
                    context,
                    "${context.packageName}.fileprovider",
                    result.zipFile
                )
                val ret = result.toJSObject()
                ret.put("contentUri", uri.toString())
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Failed to export Fine-Tune Pack: ${e.message}", e)
            }
        }
    }

    @PluginMethod
    fun shareFineTunePack(call: PluginCall) {
        val pathStr = call.getString("path")?.trim()
        if (pathStr.isNullOrEmpty()) {
            call.reject("path is required.")
            return
        }
        try {
            val file = File(pathStr)
            if (!file.exists() || !file.isFile) {
                call.reject("Exported ZIP file not found: $pathStr")
                return
            }
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                file
            )
            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = "application/zip"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "Sinhaline Fine-Tune Pack (${file.name})")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val chooser = Intent.createChooser(shareIntent, "Share Sinhaline Fine-Tune Pack")
            chooser.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            context.startActivity(chooser)

            val ret = JSObject()
            ret.put("shared", true)
            ret.put("contentUri", uri.toString())
            call.resolve(ret)
        } catch (e: Exception) {
            call.reject("Failed to share Fine-Tune Pack: ${e.message}", e)
        }
    }

    @PluginMethod
    fun cleanupVault(call: PluginCall) {
        val maxMb = call.getInt("maxMb") ?: 250
        val maxUnverified = call.getInt("maxUnverifiedClips") ?: RawWavVault.DEFAULT_MAX_UNVERIFIED_CLIPS
        ioExecutor.execute {
            try {
                val result = wavVault.enforceStorageBudget(
                    store = vaultStore,
                    maxBytes = maxMb.toLong().coerceAtLeast(10L) * 1024L * 1024L,
                    maxUnverifiedClips = maxUnverified.coerceAtLeast(10)
                )
                val ret = JSObject()
                ret.put("deletedClips", result.deletedClips)
                ret.put("freedBytes", result.freedBytes)
                ret.put("remainingBytes", result.remainingBytes)
                call.resolve(ret)
            } catch (e: Exception) {
                call.reject("Vault cleanup failed: ${e.message}", e)
            }
        }
    }

    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            synchronized(playerLock) {
                releasePlayerLocked()
            }
            LiveListenServiceBridge.activeService?.onTrimMemory(level)
        }
    }

    override fun onSegmentCaptured(event: LiveSegmentEvent) {
        val payload = event.clip.toJSObject()
        payload.put("audioBase64", event.audioBase64)
        payload.put("reason", event.reason)
        payload.put("audioEndMs", event.audioEndMs)
        event.clusterId?.let { payload.put("clusterId", it) }
        notifyListeners("liveSegment", payload)
    }

    override fun onTelemetry(event: LiveTelemetryEvent) {
        val payload = JSObject()
        payload.put("level", event.level)
        payload.put("isSpeaking", event.isSpeaking)
        payload.put("activeSpeechMs", event.activeSpeechMs)
        payload.put("bufferedMs", event.bufferedMs)
        payload.put("paused", event.paused)
        payload.put("scenario", event.scenario)
        payload.put("audioSource", event.audioSource)
        payload.put("bluetoothRouted", event.bluetoothRouted)
        payload.put("denoiserActive", event.denoiserActive)
        payload.put("denoiserBackend", event.denoiserBackend)
        payload.put("vadBackend", event.vadBackend)
        payload.put("diarizerBackend", event.diarizerBackend)
        notifyListeners("liveTelemetry", payload)
    }

    override fun onStateChanged(running: Boolean, paused: Boolean, sessionId: String?, scenario: String) {
        val payload = JSObject()
        payload.put("running", running)
        payload.put("paused", paused)
        payload.put("sessionId", sessionId ?: "")
        payload.put("scenario", scenario)
        notifyListeners("liveStateChanged", payload)
    }

    override fun onError(message: String) {
        val payload = JSObject()
        payload.put("message", message)
        notifyListeners("liveError", payload)
    }

    private fun releasePlayerLocked() {
        val mp = mediaPlayer
        mediaPlayer = null
        if (mp != null) {
            try {
                if (mp.isPlaying) {
                    mp.stop()
                }
            } catch (_: Exception) {
                // ignore
            }
            try {
                mp.release()
            } catch (_: Exception) {
                // ignore
            }
        }
    }

    override fun handleOnDestroy() {
        if (LiveListenServiceBridge.listener === this) {
            LiveListenServiceBridge.listener = null
        }
        synchronized(playerLock) {
            releasePlayerLocked()
        }
        ioExecutor.shutdown()
        vaultStore.close()
        super.handleOnDestroy()
    }
}
