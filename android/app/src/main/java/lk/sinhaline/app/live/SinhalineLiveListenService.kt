package lk.sinhaline.app.live

import android.Manifest
import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.IBinder
import android.os.Process
import android.util.Base64
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import lk.sinhaline.app.MainActivity
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

data class LiveSegmentEvent(
    val clip: UtteranceClipRecord,
    val audioBase64: String,
    val reason: String,
    val audioEndMs: Long,
    val clusterId: String? = null
)

data class LiveTelemetryEvent(
    val level: Double,
    val isSpeaking: Boolean,
    val activeSpeechMs: Long,
    val bufferedMs: Long,
    val paused: Boolean,
    val scenario: String,
    val audioSource: String,
    val bluetoothRouted: Boolean,
    val denoiserActive: Boolean = false,
    val denoiserBackend: String = DeepFilterNet3Enhancer.BACKEND_PASSTHROUGH,
    val vadBackend: String = SherpaOnnxVadDiarizer.BACKEND_VAD_RMS_FALLBACK,
    val diarizerBackend: String = SherpaOnnxVadDiarizer.BACKEND_DIARIZER_ACOUSTIC_FALLBACK
)

data class LiveScenarioConfig(
    val id: String = "cafeteria",
    val minSilenceMs: Int = 300,
    val minSpeechMs: Int = 350,
    val maxSegmentMs: Int = 12_000,
    val preSpeechMs: Int = 400,
    val startRmsThreshold: Double = 0.018,
    val keepRmsThreshold: Double = 0.011,
    val maxSpeakers: Int = 6,
    val clusterThreshold: Float = 0.60f,
    val denoiserMode: String = "on"
) {
    companion object {
        fun forScenario(id: String?): LiveScenarioConfig {
            return when (id?.lowercase()) {
                "quiet_1on1" -> LiveScenarioConfig(
                    id = "quiet_1on1",
                    minSilenceMs = 700,
                    minSpeechMs = 350,
                    maxSegmentMs = 15_000,
                    preSpeechMs = 400,
                    startRmsThreshold = 0.012,
                    keepRmsThreshold = 0.008,
                    maxSpeakers = 2,
                    clusterThreshold = 0.55f,
                    denoiserMode = "off"
                )
                "lecture" -> LiveScenarioConfig(
                    id = "lecture",
                    minSilenceMs = 900,
                    minSpeechMs = 400,
                    maxSegmentMs = 15_000,
                    preSpeechMs = 400,
                    startRmsThreshold = 0.015,
                    keepRmsThreshold = 0.009,
                    maxSpeakers = 1,
                    clusterThreshold = 0.50f,
                    denoiserMode = "light"
                )
                else -> LiveScenarioConfig(
                    id = "cafeteria",
                    minSilenceMs = 300,
                    minSpeechMs = 320,
                    maxSegmentMs = 12_000,
                    preSpeechMs = 400,
                    startRmsThreshold = 0.018,
                    keepRmsThreshold = 0.011,
                    maxSpeakers = 6,
                    clusterThreshold = 0.60f,
                    denoiserMode = "on"
                )
            }
        }

        fun forScenarioWithOverrides(
            id: String?,
            denoiserMode: String? = null,
            minSilenceMs: Int? = null,
            maxSpeakers: Int? = null,
            clusterThreshold: Float? = null
        ): LiveScenarioConfig {
            val base = forScenario(id)
            val normalizedDenoiser = when (denoiserMode?.lowercase()) {
                "off", "light", "on" -> denoiserMode.lowercase()
                else -> base.denoiserMode
            }
            return base.copy(
                denoiserMode = normalizedDenoiser,
                minSilenceMs = minSilenceMs?.coerceIn(150, 2500) ?: base.minSilenceMs,
                maxSpeakers = maxSpeakers?.coerceIn(1, 12) ?: base.maxSpeakers,
                clusterThreshold = clusterThreshold?.coerceIn(0.20f, 0.95f) ?: base.clusterThreshold
            )
        }
    }
}

interface LiveListenServiceListener {
    fun onSegmentCaptured(event: LiveSegmentEvent)
    fun onTelemetry(event: LiveTelemetryEvent)
    fun onStateChanged(running: Boolean, paused: Boolean, sessionId: String?, scenario: String)
    fun onError(message: String)
}

/**
 * In-process bridge connecting [SinhalineLiveListenService] and [LiveAudioDiarizerPlugin].
 */
object LiveListenServiceBridge {
    @Volatile
    var listener: LiveListenServiceListener? = null

    @Volatile
    var activeService: SinhalineLiveListenService? = null
}

/**
 * Android Foreground Service (`foregroundServiceType="microphone"`) for always-on
 * 16 kHz mono 16-bit PCM capture, 15-second ring buffering ("Catch That"), and
 * raw WAV vault persistence even when the screen dims or the app is backgrounded.
 */
class SinhalineLiveListenService : Service() {

    private val running = AtomicBoolean(false)
    private val paused = AtomicBoolean(false)
    private val ringBuffer = PcmRingBuffer(SAMPLE_RATE, RING_BUFFER_SECONDS)
    private val ioExecutor = Executors.newSingleThreadExecutor()

    private lateinit var vaultStore: UtteranceVaultStore
    private lateinit var wavVault: RawWavVault
    private lateinit var denoiser: DeepFilterNet3Enhancer
    private lateinit var vadDiarizer: SherpaOnnxVadDiarizer

    @Volatile
    var currentSessionId: String? = null
        private set

    @Volatile
    var currentScenario: LiveScenarioConfig = LiveScenarioConfig.forScenario("cafeteria")
        private set

    @Volatile
    var activeAudioSourceName: String = "none"
        private set

    @Volatile
    var bluetoothRouted: Boolean = false
        private set

    private var preferBluetoothMic: Boolean = false
    private var captureThread: Thread? = null
    private var audioRecord: AudioRecord? = null

    // Frame-level segmenter backed by DeepFilterNet3 + sherpa-onnx VAD (with RMS hysteresis fallback).
    // Raw pre-denoised PCM is always buffered in parallel for RawWavVault storage.
    private val segmentLock = Any()
    private val preSpeechRawChunks = ArrayDeque<ShortArray>()
    private val preSpeechAnalysisChunks = ArrayDeque<ShortArray>()
    private var preSpeechSamples = 0
    private val activeRawChunks = mutableListOf<ShortArray>()
    private val activeAnalysisChunks = mutableListOf<ShortArray>()
    private var activeTotalSamples = 0
    private var activeSpeechMs = 0L
    private var trailingSilenceMs = 0L
    private var isSpeaking = false
    private var noiseFloor = 0.007

    override fun onCreate() {
        super.onCreate()
        vaultStore = UtteranceVaultStore(this)
        wavVault = RawWavVault(this)
        denoiser = DeepFilterNet3Enhancer(this)
        vadDiarizer = SherpaOnnxVadDiarizer(this, SAMPLE_RATE)
        ensureNotificationChannel()
        LiveListenServiceBridge.activeService = this
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_PAUSE -> {
                setPaused(true)
                return START_STICKY
            }
            ACTION_RESUME -> {
                setPaused(false)
                return START_STICKY
            }
            ACTION_STOP -> {
                stopCaptureAndSelf()
                return START_NOT_STICKY
            }
            ACTION_START, null -> {
                val sessionId = intent?.getStringExtra(EXTRA_SESSION_ID)
                    ?.takeIf { it.isNotBlank() }
                    ?: "sess_${UUID.randomUUID()}"
                val scenarioId = intent?.getStringExtra(EXTRA_SCENARIO) ?: "cafeteria"
                val denoiserMode = intent?.getStringExtra(EXTRA_DENOISER_MODE)
                val minSilenceMs = intent?.takeIf { it.hasExtra(EXTRA_MIN_SILENCE_MS) }
                    ?.getIntExtra(EXTRA_MIN_SILENCE_MS, -1)?.takeIf { it > 0 }
                val maxSpeakers = intent?.takeIf { it.hasExtra(EXTRA_MAX_SPEAKERS) }
                    ?.getIntExtra(EXTRA_MAX_SPEAKERS, -1)?.takeIf { it > 0 }
                val clusterThreshold = intent?.takeIf { it.hasExtra(EXTRA_CLUSTER_THRESHOLD) }
                    ?.getFloatExtra(EXTRA_CLUSTER_THRESHOLD, -1f)?.takeIf { it > 0f }

                preferBluetoothMic = intent?.getBooleanExtra(EXTRA_PREFER_BT, false) ?: false
                currentScenario = LiveScenarioConfig.forScenarioWithOverrides(
                    id = scenarioId,
                    denoiserMode = denoiserMode,
                    minSilenceMs = minSilenceMs,
                    maxSpeakers = maxSpeakers,
                    clusterThreshold = clusterThreshold
                )

                startForegroundWithMicType(paused = false)
                if (!running.get()) {
                    currentSessionId = sessionId
                    denoiser.resetState()
                    vadDiarizer.resetSession()
                    vaultStore.createSession(sessionId, currentScenario.id)
                    startCaptureLoop()
                } else {
                    updateNotification()
                    emitStateChanged()
                }
                return START_STICKY
            }
            else -> return START_STICKY
        }
    }

    fun updateScenario(
        scenarioId: String,
        denoiserMode: String? = null,
        minSilenceMs: Int? = null,
        maxSpeakers: Int? = null,
        clusterThreshold: Float? = null
    ) {
        currentScenario = LiveScenarioConfig.forScenarioWithOverrides(
            id = scenarioId,
            denoiserMode = denoiserMode,
            minSilenceMs = minSilenceMs,
            maxSpeakers = maxSpeakers,
            clusterThreshold = clusterThreshold
        )
        updateNotification()
        emitStateChanged()
    }

    fun renameSpeakerCluster(
        clusterId: String,
        newLabel: String,
        sessionId: String? = null
    ): Pair<ClusterRenameResult?, Int> {
        val result = vadDiarizer.renameCluster(clusterId, newLabel) ?: return null to 0
        val targetSession = sessionId?.takeIf { it.isNotBlank() } ?: currentSessionId
        val updatedClips = if (!targetSession.isNullOrBlank()) {
            vaultStore.renameSpeakerInSession(targetSession, result.oldLabel, result.newLabel)
        } else {
            0
        }
        return result to updatedClips
    }

    fun listSpeakerClusters(): List<SpeakerClusterSnapshot> = vadDiarizer.listClusters()

    fun isDenoiserActive(): Boolean = currentScenario.denoiserMode != "off"

    fun getDenoiserBackend(): String = denoiser.backendName

    fun getVadBackend(): String = vadDiarizer.vadBackendName

    fun getDiarizerBackend(): String = vadDiarizer.diarizerBackendName

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            denoiser.unload()
            vadDiarizer.unload()
        }
    }

    fun setPaused(nextPaused: Boolean) {
        if (!running.get()) return
        val prev = paused.getAndSet(nextPaused)
        if (nextPaused && !prev) {
            flushActiveSegment("manual_flush")
        } else if (!nextPaused && prev) {
            resetSegmenter()
        }
        updateNotification()
        emitStateChanged()
    }

    fun isRunning(): Boolean = running.get()

    fun isPaused(): Boolean = paused.get()

    fun getBufferedDurationMs(): Long = ringBuffer.bufferedDurationMs()

    /**
     * Freezes up to the last [seconds] (default 15s) of raw unprocessed PCM from the ring buffer,
     * saves it to RawWavVault + SQLite, and emits it as a `catch_15s` segment.
     */
    fun catchLastSeconds(seconds: Int = RING_BUFFER_SECONDS): LiveSegmentEvent? {
        val pcm = ringBuffer.snapshotLastSeconds(seconds.coerceIn(1, RING_BUFFER_SECONDS))
        if (pcm.isEmpty()) return null
        val audioEndMs = System.currentTimeMillis()
        val sessionId = currentSessionId ?: "sess_catch_${UUID.randomUUID()}".also {
            currentSessionId = it
            vaultStore.createSession(it, currentScenario.id)
        }
        val analysisPcm = if (currentScenario.denoiserMode == "off") {
            pcm
        } else {
            denoiser.enhanceFrame(pcm, currentScenario.denoiserMode)
        }
        return persistAndEmitSegment(
            sessionId = sessionId,
            rawPcm = pcm,
            analysisPcm = analysisPcm,
            reason = "catch_15s",
            audioEndMs = audioEndMs
        )
    }

    fun stopCaptureAndSelf() {
        val wasRunning = running.getAndSet(false)
        paused.set(false)
        if (wasRunning) {
            flushActiveSegment("manual_flush")
        }
        stopAudioRecord()
        releaseBluetoothRouting()
        currentSessionId?.let { sessId ->
            ioExecutor.execute {
                vaultStore.endSession(sessId)
            }
        }
        emitStateChanged()
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun startForegroundWithMicType(paused: Boolean) {
        val notification = buildNotification(paused)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    @SuppressLint("MissingPermission")
    private fun createBestAudioRecord(): Pair<AudioRecord, String>? {
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(FRAME_SAMPLES * 4)
        val bufferSizeBytes = (minBuf * 2).coerceAtLeast(SAMPLE_RATE) // ~0.5s buffer

        val candidates = listOf(
            MediaRecorder.AudioSource.UNPROCESSED to "UNPROCESSED",
            MediaRecorder.AudioSource.VOICE_RECOGNITION to "VOICE_RECOGNITION",
            MediaRecorder.AudioSource.MIC to "MIC"
        )

        for ((source, label) in candidates) {
            try {
                val recorder = AudioRecord(
                    source,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSizeBytes
                )
                if (recorder.state == AudioRecord.STATE_INITIALIZED) {
                    return recorder to label
                }
                recorder.release()
            } catch (_: Exception) {
                // Try fallback audio source
            }
        }
        return null
    }

    private fun configureBluetoothRoutingIfRequested() {
        bluetoothRouted = false
        if (!preferBluetoothMic) return
        val audioManager = getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val hasBtPerm = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.BLUETOOTH_CONNECT
            ) == PackageManager.PERMISSION_GRANTED
            if (!hasBtPerm) return
            try {
                val devices = audioManager.availableCommunicationDevices
                val preferred = devices.firstOrNull {
                    it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                        it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
                } ?: devices.firstOrNull {
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET
                }
                if (preferred != null) {
                    bluetoothRouted = audioManager.setCommunicationDevice(preferred)
                }
            } catch (_: Exception) {
                bluetoothRouted = false
            }
        } else {
            @Suppress("DEPRECATION")
            try {
                if (audioManager.isBluetoothScoAvailableOffCall) {
                    audioManager.startBluetoothSco()
                    audioManager.isBluetoothScoOn = true
                    bluetoothRouted = true
                }
            } catch (_: Exception) {
                bluetoothRouted = false
            }
        }
    }

    private fun releaseBluetoothRouting() {
        if (!bluetoothRouted) return
        val audioManager = getSystemService(Context.AUDIO_SERVICE) as? AudioManager
        if (audioManager != null) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                try {
                    audioManager.clearCommunicationDevice()
                } catch (_: Exception) {
                    // ignore
                }
            } else {
                @Suppress("DEPRECATION")
                try {
                    audioManager.isBluetoothScoOn = false
                    audioManager.stopBluetoothSco()
                } catch (_: Exception) {
                    // ignore
                }
            }
        }
        bluetoothRouted = false
    }

    private fun startCaptureLoop() {
        val hasMicPerm = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasMicPerm) {
            LiveListenServiceBridge.listener?.onError("RECORD_AUDIO permission is required for Live Listen.")
            stopCaptureAndSelf()
            return
        }

        configureBluetoothRoutingIfRequested()

        val created = createBestAudioRecord()
        if (created == null) {
            LiveListenServiceBridge.listener?.onError("Failed to initialize AudioRecord at 16 kHz mono.")
            stopCaptureAndSelf()
            return
        }

        audioRecord = created.first
        activeAudioSourceName = created.second
        ringBuffer.clear()
        resetSegmenter()
        running.set(true)
        paused.set(false)
        emitStateChanged()

        captureThread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO)
            val recorder = audioRecord ?: return@Thread
            val frame = ShortArray(FRAME_SAMPLES)
            var lastTelemetryAt = 0L

            try {
                recorder.startRecording()
                while (running.get()) {
                    val read = recorder.read(frame, 0, frame.size)
                    if (read <= 0) {
                        continue
                    }

                    val now = System.currentTimeMillis()
                    if (paused.get()) {
                        if (now - lastTelemetryAt >= 120L) {
                            lastTelemetryAt = now
                            emitTelemetry(0.0, false, 0L)
                        }
                        continue
                    }

                    val copy = if (read == frame.size) frame.copyOf() else frame.copyOf(read)
                    // Always store raw pre-denoised PCM into the 15s ring buffer first
                    ringBuffer.write(copy, copy.size)

                    val analysisFrame = denoiser.enhanceFrame(copy, currentScenario.denoiserMode)
                    val level = processVadFrame(copy, analysisFrame, now)
                    if (now - lastTelemetryAt >= 80L) {
                        lastTelemetryAt = now
                        emitTelemetry(level, isSpeaking, activeSpeechMs)
                    }
                }
            } catch (e: Exception) {
                if (running.get()) {
                    LiveListenServiceBridge.listener?.onError(
                        "Live audio capture error: ${e.message ?: "unknown error"}"
                    )
                }
            } finally {
                stopAudioRecord()
            }
        }, "SinhalineLiveAudio").apply {
            isDaemon = true
            start()
        }
    }

    private fun processVadFrame(
        rawFrame: ShortArray,
        analysisFrame: ShortArray,
        nowMs: Long
    ): Double {
        val rms = computeRms(analysisFrame)
        val cfg = currentScenario
        val frameMs = ((rawFrame.size * 1000L) / SAMPLE_RATE).coerceAtLeast(1L)
        val startThresh = maxOf(cfg.startRmsThreshold, noiseFloor * 2.5)
        val keepThresh = maxOf(cfg.keepRmsThreshold, noiseFloor * 1.6)
        val level = (rms / maxOf(0.08, startThresh * 2.5)).coerceIn(0.0, 1.0)
        val nativeVadSpeech = vadDiarizer.detectSpeechFrame(analysisFrame)

        var readyRawPcm: ShortArray? = null
        var readyAnalysisPcm: ShortArray? = null
        var emitReason: String? = null

        synchronized(segmentLock) {
            if (!isSpeaking) {
                val triggered = nativeVadSpeech ?: (rms >= startThresh)
                if (triggered) {
                    isSpeaking = true
                    activeRawChunks.clear()
                    activeRawChunks.addAll(preSpeechRawChunks)
                    activeAnalysisChunks.clear()
                    activeAnalysisChunks.addAll(preSpeechAnalysisChunks)
                    activeTotalSamples = preSpeechSamples
                    preSpeechRawChunks.clear()
                    preSpeechAnalysisChunks.clear()
                    preSpeechSamples = 0

                    activeRawChunks.add(rawFrame)
                    activeAnalysisChunks.add(analysisFrame)
                    activeTotalSamples += rawFrame.size
                    activeSpeechMs = frameMs
                    trailingSilenceMs = 0L
                } else {
                    appendPreSpeechLocked(rawFrame, analysisFrame, cfg.preSpeechMs)
                    val alpha = if (rms < noiseFloor) 0.08 else 0.02
                    noiseFloor = (noiseFloor * (1.0 - alpha) + rms * alpha).coerceIn(0.002, 0.09)
                }
            } else {
                activeRawChunks.add(rawFrame)
                activeAnalysisChunks.add(analysisFrame)
                activeTotalSamples += rawFrame.size
                val stillSpeaking = nativeVadSpeech ?: (rms >= keepThresh)
                if (stillSpeaking) {
                    activeSpeechMs += frameMs
                    trailingSilenceMs = 0L
                } else {
                    trailingSilenceMs += frameMs
                }

                val totalDurationMs = (activeTotalSamples * 1000L) / SAMPLE_RATE
                if (trailingSilenceMs >= cfg.minSilenceMs) {
                    if (activeSpeechMs >= cfg.minSpeechMs) {
                        readyRawPcm = concatChunks(activeRawChunks, activeTotalSamples)
                        readyAnalysisPcm = concatChunks(activeAnalysisChunks, activeTotalSamples)
                        emitReason = "silence"
                    }
                    resetSegmenterLocked()
                } else if (totalDurationMs >= cfg.maxSegmentMs) {
                    if (activeSpeechMs >= cfg.minSpeechMs) {
                        readyRawPcm = concatChunks(activeRawChunks, activeTotalSamples)
                        readyAnalysisPcm = concatChunks(activeAnalysisChunks, activeTotalSamples)
                        emitReason = "max_length"
                    }
                    resetSegmenterLocked()
                }
            }
        }

        val pcmToEmit = readyRawPcm
        val analysisToEmit = readyAnalysisPcm ?: pcmToEmit
        val reason = emitReason
        if (pcmToEmit != null && analysisToEmit != null && reason != null) {
            val sessionId = currentSessionId ?: "sess_auto"
            ioExecutor.execute {
                persistAndEmitSegment(
                    sessionId = sessionId,
                    rawPcm = pcmToEmit,
                    analysisPcm = analysisToEmit,
                    reason = reason,
                    audioEndMs = nowMs
                )
            }
        }

        return level
    }

    private fun flushActiveSegment(reason: String) {
        val rawPcm: ShortArray?
        val analysisPcm: ShortArray?
        synchronized(segmentLock) {
            if (isSpeaking && activeSpeechMs >= currentScenario.minSpeechMs && activeTotalSamples > 0) {
                rawPcm = concatChunks(activeRawChunks, activeTotalSamples)
                analysisPcm = concatChunks(activeAnalysisChunks, activeTotalSamples)
            } else {
                rawPcm = null
                analysisPcm = null
            }
            resetSegmenterLocked()
        }
        if (rawPcm != null && analysisPcm != null) {
            val nowMs = System.currentTimeMillis()
            val sessionId = currentSessionId ?: "sess_auto"
            ioExecutor.execute {
                persistAndEmitSegment(
                    sessionId = sessionId,
                    rawPcm = rawPcm,
                    analysisPcm = analysisPcm,
                    reason = reason,
                    audioEndMs = nowMs
                )
            }
        }
    }

    private fun persistAndEmitSegment(
        sessionId: String,
        rawPcm: ShortArray,
        analysisPcm: ShortArray,
        reason: String,
        audioEndMs: Long
    ): LiveSegmentEvent {
        val utteranceId = "utt_${UUID.randomUUID()}"
        val durationMs = (rawPcm.size.toLong() * 1000L) / SAMPLE_RATE
        // Always persist RAW pre-denoised 16 kHz PCM to RawWavVault
        val wavFile = wavVault.saveRawPcmAsWav(utteranceId, rawPcm, SAMPLE_RATE)
        val wavBytes = wavFile.readBytes()
        val audioBase64 = Base64.encodeToString(wavBytes, Base64.NO_WRAP)

        val cfg = currentScenario
        val speakerAssignment = vadDiarizer.assignSpeaker(
            pcm16k = analysisPcm,
            maxSpeakers = cfg.maxSpeakers,
            clusterThreshold = cfg.clusterThreshold
        )

        val clip = UtteranceClipRecord(
            id = utteranceId,
            sessionId = sessionId,
            speakerLabel = speakerAssignment.speakerLabel,
            scenario = cfg.id,
            createdAt = audioEndMs,
            durationMs = durationMs,
            rawWavPath = wavFile.absolutePath,
            whisperTranscript = null,
            gemmaTranslation = null,
            correctedTranscript = null,
            correctedTranslation = null,
            verificationStatus = UtteranceVaultStore.STATUS_UNVERIFIED,
            latencyJson = "{\"audio_end_ms\":$audioEndMs}"
        )
        vaultStore.insertClip(clip)
        wavVault.enforceStorageBudget(vaultStore)

        val event = LiveSegmentEvent(
            clip = clip,
            audioBase64 = audioBase64,
            reason = reason,
            audioEndMs = audioEndMs,
            clusterId = speakerAssignment.clusterId
        )
        LiveListenServiceBridge.listener?.onSegmentCaptured(event)
        return event
    }

    private fun appendPreSpeechLocked(
        rawFrame: ShortArray,
        analysisFrame: ShortArray,
        preSpeechMs: Int
    ) {
        val maxSamples = ((preSpeechMs.toLong() * SAMPLE_RATE) / 1000L).toInt().coerceAtLeast(FRAME_SAMPLES)
        preSpeechRawChunks.addLast(rawFrame)
        preSpeechAnalysisChunks.addLast(analysisFrame)
        preSpeechSamples += rawFrame.size
        while (preSpeechRawChunks.size > 1 && preSpeechSamples - preSpeechRawChunks.first().size >= maxSamples) {
            val removed = preSpeechRawChunks.removeFirst()
            if (preSpeechAnalysisChunks.isNotEmpty()) {
                preSpeechAnalysisChunks.removeFirst()
            }
            preSpeechSamples -= removed.size
        }
    }

    private fun resetSegmenter() {
        synchronized(segmentLock) {
            resetSegmenterLocked()
        }
        vadDiarizer.clearVadState()
    }

    private fun resetSegmenterLocked() {
        preSpeechRawChunks.clear()
        preSpeechAnalysisChunks.clear()
        preSpeechSamples = 0
        activeRawChunks.clear()
        activeAnalysisChunks.clear()
        activeTotalSamples = 0
        activeSpeechMs = 0L
        trailingSilenceMs = 0L
        isSpeaking = false
    }

    private fun concatChunks(chunks: List<ShortArray>, totalSamples: Int): ShortArray {
        val out = ShortArray(totalSamples)
        var offset = 0
        for (chunk in chunks) {
            val copyLen = chunk.size.coerceAtMost(totalSamples - offset)
            if (copyLen <= 0) break
            System.arraycopy(chunk, 0, out, offset, copyLen)
            offset += copyLen
        }
        return out
    }

    private fun computeRms(frame: ShortArray): Double {
        if (frame.isEmpty()) return 0.0
        var sumSq = 0.0
        for (s in frame) {
            val norm = s / 32768.0
            sumSq += norm * norm
        }
        return sqrt(sumSq / frame.size)
    }

    private fun stopAudioRecord() {
        val rec = audioRecord
        audioRecord = null
        if (rec != null) {
            try {
                if (rec.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                    rec.stop()
                }
            } catch (_: Exception) {
                // ignore
            }
            try {
                rec.release()
            } catch (_: Exception) {
                // ignore
            }
        }
    }

    private fun emitTelemetry(level: Double, speaking: Boolean, speechMs: Long) {
        LiveListenServiceBridge.listener?.onTelemetry(
            LiveTelemetryEvent(
                level = level,
                isSpeaking = speaking,
                activeSpeechMs = speechMs,
                bufferedMs = ringBuffer.bufferedDurationMs(),
                paused = paused.get(),
                scenario = currentScenario.id,
                audioSource = activeAudioSourceName,
                bluetoothRouted = bluetoothRouted,
                denoiserActive = isDenoiserActive(),
                denoiserBackend = denoiser.backendName,
                vadBackend = vadDiarizer.vadBackendName,
                diarizerBackend = vadDiarizer.diarizerBackendName
            )
        )
    }

    private fun emitStateChanged() {
        LiveListenServiceBridge.listener?.onStateChanged(
            running = running.get(),
            paused = paused.get(),
            sessionId = currentSessionId,
            scenario = currentScenario.id
        )
    }

    private fun ensureNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "Sinhaline Live Listen",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Active microphone capture for offline Sinhala Live Listen"
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    private fun updateNotification() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        nm.notify(NOTIFICATION_ID, buildNotification(paused.get()))
    }

    private fun buildNotification(isPaused: Boolean): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentPending = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val toggleAction = if (isPaused) ACTION_RESUME else ACTION_PAUSE
        val toggleLabel = if (isPaused) "Resume" else "Pause"
        val toggleIntent = Intent(this, SinhalineLiveListenService::class.java).apply {
            action = toggleAction
        }
        val togglePending = PendingIntent.getService(
            this,
            1,
            toggleIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val stopIntent = Intent(this, SinhalineLiveListenService::class.java).apply {
            action = ACTION_STOP
        }
        val stopPending = PendingIntent.getService(
            this,
            2,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val statusText = if (isPaused) {
            "Paused · ${currentScenario.id}"
        } else {
            "Listening offline · ${currentScenario.id}"
        }

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Sinhaline Live Listen")
            .setContentText(statusText)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(contentPending)
            .addAction(0, toggleLabel, togglePending)
            .addAction(0, "Stop", stopPending)
            .build()
    }

    override fun onDestroy() {
        running.set(false)
        stopAudioRecord()
        releaseBluetoothRouting()
        if (LiveListenServiceBridge.activeService === this) {
            LiveListenServiceBridge.activeService = null
        }
        denoiser.unload()
        vadDiarizer.unload()
        ioExecutor.shutdown()
        vaultStore.close()
        super.onDestroy()
    }

    companion object {
        const val SAMPLE_RATE = 16_000
        const val FRAME_SAMPLES = 512 // 32 ms at 16 kHz
        const val RING_BUFFER_SECONDS = 15

        const val ACTION_START = "lk.sinhaline.app.live.START"
        const val ACTION_PAUSE = "lk.sinhaline.app.live.PAUSE"
        const val ACTION_RESUME = "lk.sinhaline.app.live.RESUME"
        const val ACTION_STOP = "lk.sinhaline.app.live.STOP"

        const val EXTRA_SESSION_ID = "sessionId"
        const val EXTRA_SCENARIO = "scenario"
        const val EXTRA_PREFER_BT = "preferBluetoothMic"
        const val EXTRA_DENOISER_MODE = "denoiserMode"
        const val EXTRA_MIN_SILENCE_MS = "minSilenceMs"
        const val EXTRA_MAX_SPEAKERS = "maxSpeakers"
        const val EXTRA_CLUSTER_THRESHOLD = "clusterThreshold"

        private const val CHANNEL_ID = "sinhaline_live_listen"
        private const val NOTIFICATION_ID = 4107
    }
}
