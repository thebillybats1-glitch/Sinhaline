package lk.sinhaline.app

import android.content.ComponentCallbacks2
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.atomic.AtomicInteger

class OfflineModelCoordinatorTest {

    @Before
    fun setUp() {
        OfflineModelCoordinator.resetForTest()
    }

    @After
    fun tearDown() {
        OfflineModelCoordinator.resetForTest()
    }

    @Test
    fun `keeps STT and NLLB co-resident when memory and budget allow`() {
        val sttUnloads = AtomicInteger(0)
        val trUnloads = AtomicInteger(0)
        OfflineModelCoordinator.idleUnloadDelayMs = 0L // disable timer for deterministic test
        OfflineModelCoordinator.setAvailMemProviderForTest { 4_000L * 1024L * 1024L } // 4 GB free
        OfflineModelCoordinator.setSttFootprintMb(650)
        OfflineModelCoordinator.setTranslateFootprintMb(650)
        OfflineModelCoordinator.registerSttUnloader { sttUnloads.incrementAndGet() }
        OfflineModelCoordinator.registerTranslateUnloader { trUnloads.incrementAndGet() }

        assertTrue(OfflineModelCoordinator.canCoReside())
        OfflineModelCoordinator.withSttExclusive { "stt" }
        OfflineModelCoordinator.withTranslateExclusive { "tr" }
        OfflineModelCoordinator.withSttExclusive { "stt2" }

        assertEquals(0, sttUnloads.get())
        assertEquals(0, trUnloads.get())
        assertEquals(OfflineModelCoordinator.ActiveHeavyModel.BOTH, OfflineModelCoordinator.activeHeavyModel)
    }

    @Test
    fun `evicts peer model when heavy translate model exceeds co-residency budget`() {
        val sttUnloads = AtomicInteger(0)
        val trUnloads = AtomicInteger(0)
        OfflineModelCoordinator.idleUnloadDelayMs = 0L
        OfflineModelCoordinator.setAvailMemProviderForTest { 4_000L * 1024L * 1024L }
        OfflineModelCoordinator.setSttFootprintMb(650)
        OfflineModelCoordinator.setTranslateFootprintMb(2_800) // Gemma 4 E2B
        OfflineModelCoordinator.registerSttUnloader { sttUnloads.incrementAndGet() }
        OfflineModelCoordinator.registerTranslateUnloader { trUnloads.incrementAndGet() }

        assertFalse(OfflineModelCoordinator.canCoReside())
        OfflineModelCoordinator.withSttExclusive { "stt" }
        OfflineModelCoordinator.withTranslateExclusive { "tr" }

        assertEquals(1, sttUnloads.get())
        assertEquals(0, trUnloads.get())
        assertEquals(OfflineModelCoordinator.ActiveHeavyModel.TRANSLATE, OfflineModelCoordinator.activeHeavyModel)
    }

    @Test
    fun `unloads both models on TRIM_MEMORY_RUNNING_LOW`() {
        val sttUnloads = AtomicInteger(0)
        val trUnloads = AtomicInteger(0)
        OfflineModelCoordinator.idleUnloadDelayMs = 0L
        OfflineModelCoordinator.setAvailMemProviderForTest { 4_000L * 1024L * 1024L }
        OfflineModelCoordinator.registerSttUnloader { sttUnloads.incrementAndGet() }
        OfflineModelCoordinator.registerTranslateUnloader { trUnloads.incrementAndGet() }

        OfflineModelCoordinator.withSttExclusive { "stt" }
        OfflineModelCoordinator.withTranslateExclusive { "tr" }
        OfflineModelCoordinator.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW)

        assertEquals(1, sttUnloads.get())
        assertEquals(1, trUnloads.get())
        assertEquals(OfflineModelCoordinator.ActiveHeavyModel.NONE, OfflineModelCoordinator.activeHeavyModel)
    }

    @Test
    fun `idle timer automatically unloads resident models after inactivity`() {
        val sttUnloads = AtomicInteger(0)
        val trUnloads = AtomicInteger(0)
        OfflineModelCoordinator.idleUnloadDelayMs = 150L
        OfflineModelCoordinator.setAvailMemProviderForTest { 4_000L * 1024L * 1024L }
        OfflineModelCoordinator.registerSttUnloader { sttUnloads.incrementAndGet() }
        OfflineModelCoordinator.registerTranslateUnloader { trUnloads.incrementAndGet() }

        OfflineModelCoordinator.withSttExclusive { "stt" }
        OfflineModelCoordinator.withTranslateExclusive { "tr" }
        Thread.sleep(350L)

        assertEquals(1, sttUnloads.get())
        assertEquals(1, trUnloads.get())
        assertEquals(OfflineModelCoordinator.ActiveHeavyModel.NONE, OfflineModelCoordinator.activeHeavyModel)
    }
}
