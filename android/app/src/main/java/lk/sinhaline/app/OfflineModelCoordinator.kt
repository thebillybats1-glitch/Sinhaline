package lk.sinhaline.app

import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.content.Context
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Process-wide memory arbiter that serializes on-device inference between
 * offline STT (`sherpa-onnx` / `whisper.cpp`) and offline translation
 * (`NllbOnnxTranslateBackend` / `LiteRtLmTranslateBackend`).
 *
 * Target device: Samsung Galaxy S24 (Exynos 2400, 8 GB RAM).
 * - **Co-residency mode (low battery / low latency):** When the combined STT +
 *   Translate footprint fits within [CO_RESIDENT_BUDGET_MB] (e.g. SinhaSpeech-small
 *   ~650 MB + NLLB-200 ~650 MB = ~1.3 GB) AND device `availMem >= 2.5 GB`, both
 *   models stay warm in RAM across turns while inference remains strictly serialized
 *   on [inferenceLock]. This eliminates ~3.7 s/turn reload latency and repeated
 *   mmap/alloc CPU & battery burn during continuous Live Listen.
 * - **Exclusive eviction mode:** Whenever a heavy model (> 2 GB, e.g. Gemma 4 E2B)
 *   is active or available RAM drops below [MIN_AVAIL_MEM_FOR_CORESIDENCY_BYTES],
 *   entering STT unloads Translate first and vice versa.
 * - **Idle unload timer:** Automatically unloads resident models after
 *   [idleUnloadDelayMs] (default 90 s) of inactivity to protect background battery/RAM.
 */
object OfflineModelCoordinator {

    enum class ActiveHeavyModel {
        NONE,
        STT,
        TRANSLATE,
        BOTH
    }

    const val CO_RESIDENT_BUDGET_MB = 1_800
    const val MIN_AVAIL_MEM_FOR_CORESIDENCY_BYTES = 1_200L * 1024L * 1024L
    const val DEFAULT_IDLE_UNLOAD_MS = 90_000L

    private val inferenceLock = ReentrantLock(true)
    private val idleScheduler = Executors.newSingleThreadScheduledExecutor { r ->
        Thread(r, "SinhalineIdleUnload").apply { isDaemon = true }
    }

    @Volatile
    private var idleTask: ScheduledFuture<*>? = null

    @Volatile
    internal var idleUnloadDelayMs: Long = DEFAULT_IDLE_UNLOAD_MS

    @Volatile
    private var sttUnloader: (() -> Unit)? = null

    @Volatile
    private var translateUnloader: (() -> Unit)? = null

    @Volatile
    private var availMemBytesProvider: (() -> Long)? = null

    @Volatile
    private var sttFootprintMb: Int = 650

    @Volatile
    private var translateFootprintMb: Int = 650

    @Volatile
    var sttResident: Boolean = false
        private set

    @Volatile
    var translateResident: Boolean = false
        private set

    @Volatile
    var activeHeavyModel: ActiveHeavyModel = ActiveHeavyModel.NONE
        private set

    fun bindContext(context: Context) {
        val appCtx = context.applicationContext
        availMemBytesProvider = {
            try {
                val am = appCtx.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                if (am != null) {
                    val info = ActivityManager.MemoryInfo()
                    am.getMemoryInfo(info)
                    if (info.lowMemory) 0L else info.availMem
                } else {
                    0L
                }
            } catch (_: Exception) {
                0L
            }
        }
    }

    internal fun setAvailMemProviderForTest(provider: (() -> Long)?) {
        availMemBytesProvider = provider
    }

    fun setSttFootprintMb(footprintMb: Int) {
        sttFootprintMb = footprintMb.coerceAtLeast(64)
    }

    fun setTranslateFootprintMb(footprintMb: Int) {
        translateFootprintMb = footprintMb.coerceAtLeast(64)
    }

    fun registerSttUnloader(unloader: (() -> Unit)?) {
        sttUnloader = unloader
    }

    fun registerTranslateUnloader(unloader: (() -> Unit)?) {
        translateUnloader = unloader
    }

    fun canCoReside(): Boolean {
        if (sttFootprintMb + translateFootprintMb > CO_RESIDENT_BUDGET_MB) {
            return false
        }
        val availBytes = availMemBytesProvider?.invoke() ?: return false
        return availBytes >= MIN_AVAIL_MEM_FOR_CORESIDENCY_BYTES
    }

    /**
     * Acquires serialized inference access for STT. Unloads Translate first only
     * if co-residency is not permitted by memory budget / available RAM.
     */
    fun <T> withSttExclusive(block: () -> T): T {
        return inferenceLock.withLock {
            cancelIdleUnloadLocked()
            if (translateResident && !canCoReside()) {
                unloadTranslateQuietly()
                translateResident = false
            }
            sttResident = true
            updateActiveStateLocked()
            try {
                block()
            } finally {
                scheduleIdleUnloadLocked()
            }
        }
    }

    /**
     * Acquires serialized inference access for Translation. Unloads STT first only
     * if co-residency is not permitted by memory budget / available RAM.
     */
    fun <T> withTranslateExclusive(block: () -> T): T {
        return inferenceLock.withLock {
            cancelIdleUnloadLocked()
            if (sttResident && !canCoReside()) {
                unloadSttQuietly()
                sttResident = false
            }
            translateResident = true
            updateActiveStateLocked()
            try {
                block()
            } finally {
                scheduleIdleUnloadLocked()
            }
        }
    }

    fun markSttUnloaded() {
        inferenceLock.withLock {
            sttResident = false
            updateActiveStateLocked()
            if (!sttResident && !translateResident) {
                cancelIdleUnloadLocked()
            }
        }
    }

    fun markTranslateUnloaded() {
        inferenceLock.withLock {
            translateResident = false
            updateActiveStateLocked()
            if (!sttResident && !translateResident) {
                cancelIdleUnloadLocked()
            }
        }
    }

    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            unloadAllNow()
        }
    }

    fun unloadAllNow() {
        inferenceLock.withLock {
            cancelIdleUnloadLocked()
            if (translateResident) {
                unloadTranslateQuietly()
                translateResident = false
            }
            if (sttResident) {
                unloadSttQuietly()
                sttResident = false
            }
            updateActiveStateLocked()
        }
    }

    internal fun resetForTest() {
        inferenceLock.withLock {
            cancelIdleUnloadLocked()
            sttUnloader = null
            translateUnloader = null
            availMemBytesProvider = null
            sttFootprintMb = 650
            translateFootprintMb = 650
            sttResident = false
            translateResident = false
            activeHeavyModel = ActiveHeavyModel.NONE
            idleUnloadDelayMs = DEFAULT_IDLE_UNLOAD_MS
        }
    }

    private fun updateActiveStateLocked() {
        activeHeavyModel = when {
            sttResident && translateResident -> ActiveHeavyModel.BOTH
            sttResident -> ActiveHeavyModel.STT
            translateResident -> ActiveHeavyModel.TRANSLATE
            else -> ActiveHeavyModel.NONE
        }
    }

    private fun cancelIdleUnloadLocked() {
        idleTask?.cancel(false)
        idleTask = null
    }

    private fun scheduleIdleUnloadLocked() {
        val delay = idleUnloadDelayMs
        if (delay <= 0L) return
        if (!sttResident && !translateResident) return
        idleTask?.cancel(false)
        idleTask = idleScheduler.schedule(
            {
                if (inferenceLock.tryLock()) {
                    try {
                        if (translateResident) {
                            unloadTranslateQuietly()
                            translateResident = false
                        }
                        if (sttResident) {
                            unloadSttQuietly()
                            sttResident = false
                        }
                        updateActiveStateLocked()
                        idleTask = null
                    } finally {
                        inferenceLock.unlock()
                    }
                }
            },
            delay,
            TimeUnit.MILLISECONDS
        )
    }

    private fun unloadSttQuietly() {
        try {
            sttUnloader?.invoke()
        } catch (_: Exception) {
            // Ignore teardown errors during serialized swap / trimMemory / idle unload
        }
    }

    private fun unloadTranslateQuietly() {
        try {
            translateUnloader?.invoke()
        } catch (_: Exception) {
            // Ignore teardown errors during serialized swap / trimMemory / idle unload
        }
    }
}
