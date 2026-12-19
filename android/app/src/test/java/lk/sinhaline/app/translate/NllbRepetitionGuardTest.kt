package lk.sinhaline.app.translate

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NllbRepetitionGuardTest {

    @Test
    fun `computeBannedNextTokens blocks 3x identical token`() {
        val banned = NllbOnnxTranslateBackend.computeBannedNextTokens(listOf(256047, 42, 42))
        assertTrue(42 in banned)
        assertFalse(NllbTokenizerBridge.TOKEN_ID_EOS in banned)
    }

    @Test
    fun `computeBannedNextTokens blocks 2-token alternating loop like again comma`() {
        // [a, b, a, b] -> should ban a
        val banned = NllbOnnxTranslateBackend.computeBannedNextTokens(listOf(256047, 10, 20, 10, 20))
        assertTrue(10 in banned)
        assertFalse(20 in banned)
    }

    @Test
    fun `computeBannedNextTokens blocks repeated 4-gram`() {
        // [100, 101, 102, 103, ..., 100, 101, 102] -> should ban 103
        val ids = listOf(256047, 100, 101, 102, 103, 55, 66, 100, 101, 102)
        val banned = NllbOnnxTranslateBackend.computeBannedNextTokens(ids)
        assertTrue(103 in banned)
        assertFalse(55 in banned)
    }

    @Test
    fun `computeBannedNextTokens never bans EOS`() {
        val eos = NllbTokenizerBridge.TOKEN_ID_EOS
        val banned = NllbOnnxTranslateBackend.computeBannedNextTokens(listOf(256047, eos, eos))
        assertFalse(eos in banned)
    }

    @Test
    fun `collapseSttRepetitions preserves natural 2x Sinhala reduplication`() {
        assertEquals("ටික ටික එන්න", NllbOnnxTranslateBackend.collapseSttRepetitions("ටික ටික එන්න"))
        assertEquals("හෙමින් හෙමින් යමු", NllbOnnxTranslateBackend.collapseSttRepetitions("හෙමින් හෙමින් යමු"))
    }

    @Test
    fun `collapseSttRepetitions collapses 3+ word and bigram Whisper loops`() {
        assertEquals(
            "පුරුදු පුරුද",
            NllbOnnxTranslateBackend.collapseSttRepetitions("පුරුදු පුරුදු පුරුදු පුරුදු පුරුදු පුරුද")
        )
        assertEquals(
            "දෙන්න ඕන. ආයේ තමයි ආයේ තියෙන්නේ.",
            NllbOnnxTranslateBackend.collapseSttRepetitions(
                "දෙන්න ඕන. ආයේ තමයි ආයේ තමයි ආයේ තමයි ආයේ තමයි ආයේ තියෙන්නේ."
            )
        )
    }
}
