package lk.sinhaline.app.translate

/**
 * Reserved native translation backend slot for fine-tuned NLLB-200 ONNX (`runtimeId = "nllb-onnx"`).
 *
 * Intentionally unimplemented (`isLinked() == false`) until the ONNX encoder/decoder +
 * SentencePiece tokenizer pipeline is wired. Kept registered as a reserved slot so the
 * manifest and Settings UI can surface `nllb-onnx` as "Coming soon" without breaking
 * runtime discovery.
 */
class NllbOnnxTranslateBackend : NativeTranslateBackend {
    override val runtimeId: String = RUNTIME_ID

    override fun isLinked(): Boolean = false

    override fun load(modelPath: String): Boolean = false

    override fun unload() {
        // No-op while unimplemented
    }

    override fun translate(
        text: String,
        sourceLang: String,
        targetLang: String,
        register: String?,
        contextPrompt: String?
    ): String {
        throw UnsupportedOperationException("NLLB-200 ONNX runtime ($RUNTIME_ID) is coming soon and not yet implemented.")
    }

    companion object {
        const val RUNTIME_ID = "nllb-onnx"
    }
}
