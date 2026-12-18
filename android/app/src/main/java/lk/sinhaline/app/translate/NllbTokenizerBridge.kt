package lk.sinhaline.app.translate

import android.util.Log
import java.io.File

/**
 * Thread-safe native tokenizer bridge backed by SentencePiece Lite (.spm.fb)
 * via `libsinhaline_nllb_tok.so` (C++20, zero dependencies, mmap startup).
 *
 * Initialized once on a background thread alongside [NllbOnnxTranslateBackend],
 * reused safely across `translate()` calls, and closed on `unload()` / `trimMemory()`.
 */
class NllbTokenizerBridge(private val modelFilePath: String) : AutoCloseable {

    private val lock = Any()

    @Volatile
    private var nativeHandle: Long = 0L

    init {
        val file = File(modelFilePath)
        if (!file.exists() || !file.isFile || file.length() <= 0L) {
            throw IllegalArgumentException("Tokenizer file not found or empty: $modelFilePath")
        }
        if (!isNativeLinked()) {
            throw UnsatisfiedLinkError("libsinhaline_nllb_tok.so (SentencePiece Lite) is not compiled/linked in this APK build.")
        }
        val handle = nativeLoad(file.absolutePath)
        if (handle == 0L) {
            Log.e(TAG, "Failed to load SentencePiece Lite tokenizer from ${file.absolutePath}")
            throw IllegalStateException("Failed to load NLLB SentencePiece tokenizer from ${file.name}")
        }
        nativeHandle = handle
    }

    /**
     * Normalizes (trim + collapse whitespace including NBSP) and encodes input text into
     * NLLB-200 model token IDs: `[srcLangId, ...remappedPieces (max maxLength-2)..., 2 (EOS)]`.
     */
    fun encode(text: String, srcLang: String, maxLength: Int = DEFAULT_MAX_LENGTH): IntArray {
        val normalized = normalizeWhitespace(text)
        synchronized(lock) {
            val handle = nativeHandle
            if (handle == 0L) {
                throw IllegalStateException("NllbTokenizerBridge is closed.")
            }
            return nativeEncode(handle, normalized, srcLang, maxLength)
                ?: run {
                    Log.e(TAG, "nativeEncode returned null for srcLang=$srcLang (len=${normalized.length})")
                    throw IllegalStateException("NLLB tokenization failed for srcLang=$srcLang")
                }
        }
    }

    /**
     * Decodes NLLB-200 model token IDs back to text.
     * Strips special tokens (`0`, `1`, `2`, `3/<unk>`, `>=256001`) when [stripSpecial] is true.
     */
    fun decode(ids: IntArray, stripSpecial: Boolean = true): String {
        synchronized(lock) {
            val handle = nativeHandle
            if (handle == 0L) {
                throw IllegalStateException("NllbTokenizerBridge is closed.")
            }
            return nativeDecode(handle, ids, stripSpecial)
                ?: run {
                    Log.e(TAG, "nativeDecode returned null for ${ids.size} token IDs")
                    throw IllegalStateException("NLLB detokenization failed.")
                }
        }
    }

    override fun close() {
        synchronized(lock) {
            val handle = nativeHandle
            if (handle != 0L) {
                nativeHandle = 0L
                nativeClose(handle)
            }
        }
    }

    companion object {
        private const val TAG = "NllbTokenizerBridge"
        private const val LIBRARY_NAME = "sinhaline_nllb_tok"
        const val DEFAULT_MAX_LENGTH = 512

        const val LANG_SIN_SINH = "sin_Sinh"
        const val LANG_ENG_LATN = "eng_Latn"
        const val TOKEN_ID_BOS = 0
        const val TOKEN_ID_PAD = 1
        const val TOKEN_ID_EOS = 2
        const val TOKEN_ID_UNK = 3
        const val TOKEN_ID_ENG_LATN = 256047
        const val TOKEN_ID_SIN_SINH = 256153

        private val WHITESPACE_COLLAPSE_REGEX = Regex("[\\s\\u00A0]+")

        @Volatile
        private var libraryLoadAttempted = false

        @Volatile
        private var libraryLoaded = false

        /**
         * Returns true only when `libsinhaline_nllb_tok.so` is loaded AND was compiled
         * with `SINHALINE_HAS_SP_LITE=1`.
         */
        fun isNativeLinked(): Boolean {
            if (!libraryLoadAttempted) {
                synchronized(this) {
                    if (!libraryLoadAttempted) {
                        libraryLoadAttempted = true
                        libraryLoaded = try {
                            System.loadLibrary(LIBRARY_NAME)
                            nativeIsCompiled()
                        } catch (t: Throwable) {
                            Log.w(TAG, "Native library $LIBRARY_NAME not available: ${t.message}")
                            false
                        }
                    }
                }
            }
            return libraryLoaded
        }

        internal fun normalizeWhitespace(raw: String): String {
            return raw.replace(WHITESPACE_COLLAPSE_REGEX, " ").trim()
        }

        @JvmStatic
        private external fun nativeIsCompiled(): Boolean

        @JvmStatic
        private external fun nativeLoad(modelPath: String): Long

        @JvmStatic
        private external fun nativeClose(handle: Long)

        @JvmStatic
        private external fun nativeEncode(
            handle: Long,
            text: String,
            srcLang: String,
            maxLength: Int
        ): IntArray?

        @JvmStatic
        private external fun nativeDecode(
            handle: Long,
            tokenIds: IntArray,
            stripSpecial: Boolean
        ): String?
    }
}
