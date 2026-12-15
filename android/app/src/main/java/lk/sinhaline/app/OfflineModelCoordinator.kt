package lk.sinhaline.app

import android.content.ComponentCallbacks2
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Process-wide memory arbiter that strictly serializes heavy on-device inference
 * between `whisper.cpp` (STT) and `LiteRtLmTranslateBackend` (Gemma 4 E2B).
 *
 * Target device: Samsung Galaxy S24 (Exynos 2400, 8 GB RAM).
 * Whisper and Gemma are NEVER held resident in RAM concurrently: entering STT
 * unloads any resident translation model first, and entering Translation unloads
 * any resident Whisper context first.
 */
object OfflineModelCoordinator {

    enum class ActiveHeavyModel {
        NONE,
        STT,
        TRANSLATE
    }

    private val inferenceLock = ReentrantLock(true)

    @Volatile
    private var sttUnloader: (() -> Unit)? = null

    @Volatile
    private var translateUnloader: (() -> Unit)? = null

    @Volatile
    var activeHeavyModel: ActiveHeavyModel = ActiveHeavyModel.NONE
        private set

    fun registerSttUnloader(unloader: (() -> Unit)?) {
        sttUnloader = unloader
    }

    fun registerTranslateUnloader(unloader: (() -> Unit)?) {
        translateUnloader = unloader
    }

    /**
     * Acquires exclusive heavy-model access for `whisper.cpp` STT, unloading any
     * resident LiteRT-LM / translation model before [block] runs.
     */
    fun <T> withSttExclusive(block: () -> T): T {
        return inferenceLock.withLock {
            if (activeHeavyModel == ActiveHeavyModel.TRANSLATE) {
                unloadTranslateQuietly()
            }
            activeHeavyModel = ActiveHeavyModel.STT
            block()
        }
    }

    /**
     * Acquires exclusive heavy-model access for on-device translation (`LiteRtLmTranslateBackend`),
     * unloading any resident `whisper.cpp` context before [block] runs.
     */
    fun <T> withTranslateExclusive(block: () -> T): T {
        return inferenceLock.withLock {
            if (activeHeavyModel == ActiveHeavyModel.STT) {
                unloadSttQuietly()
            }
            activeHeavyModel = ActiveHeavyModel.TRANSLATE
            block()
        }
    }

    fun markSttUnloaded() {
        inferenceLock.withLock {
            if (activeHeavyModel == ActiveHeavyModel.STT) {
                activeHeavyModel = ActiveHeavyModel.NONE
            }
        }
    }

    fun markTranslateUnloaded() {
        inferenceLock.withLock {
            if (activeHeavyModel == ActiveHeavyModel.TRANSLATE) {
                activeHeavyModel = ActiveHeavyModel.NONE
            }
        }
    }

    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            inferenceLock.withLock {
                unloadTranslateQuietly()
                unloadSttQuietly()
                activeHeavyModel = ActiveHeavyModel.NONE
            }
        }
    }

    private fun unloadSttQuietly() {
        try {
            sttUnloader?.invoke()
        } catch (_: Exception) {
            // Ignore teardown errors during serialized swap / trimMemory
        }
    }

    private fun unloadTranslateQuietly() {
        try {
            translateUnloader?.invoke()
        } catch (_: Exception) {
            // Ignore teardown errors during serialized swap / trimMemory
        }
    }
}
