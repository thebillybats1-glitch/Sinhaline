package lk.sinhaline.app.stt

import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class SttModelValidatorTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun writePaddedFile(name: String, header: ByteArray, totalBytes: Int = 1_100_000): File {
        val file = tempFolder.newFile(name)
        FileOutputStream(file).use { out ->
            out.write(header)
            val remaining = totalBytes - header.size
            if (remaining > 0) {
                out.write(ByteArray(remaining))
            }
        }
        return file
    }

    @Test
    fun acceptsValidGgmlHeader() {
        val file = writePaddedFile("ggml-sinhaspeech-small-q5_1.bin", byteArrayOf(0x6C, 0x6D, 0x67, 0x67, 0, 0, 0, 0))
        val res = SttModelValidator.validate(file, file.name)
        assertTrue(res.valid)
    }

    @Test
    fun acceptsValidGgufHeader() {
        val file = writePaddedFile("whisper-small.gguf", "GGUF\u0003\u0000\u0000\u0000".toByteArray(Charsets.US_ASCII))
        val res = SttModelValidator.validate(file, file.name)
        assertTrue(res.valid)
    }

    @Test
    fun rejectsPyTorchZipCheckpoint() {
        val file = tempFolder.newFile("pytorch_model.bin")
        ZipOutputStream(FileOutputStream(file)).use { zip ->
            zip.putNextEntry(ZipEntry("archive/data.pkl"))
            zip.write(ByteArray(1_100_000))
            zip.closeEntry()
        }
        val res = SttModelValidator.validate(file, file.name)
        assertFalse(res.valid)
        assertTrue(res.errorMessage!!.contains("PyTorch", ignoreCase = true))
    }

    @Test
    fun rejectsLegacyPickleCheckpoint() {
        val file = writePaddedFile("legacy_pytorch.bin", byteArrayOf(0x80.toByte(), 0x04, 0x95.toByte(), 0, 0, 0, 0, 0))
        val res = SttModelValidator.validate(file, file.name)
        assertFalse(res.valid)
        assertTrue(res.errorMessage!!.contains("pickle", ignoreCase = true))
    }

    @Test
    fun rejectsHtmlErrorPage() {
        val file = writePaddedFile("ggml-sinhaspeech-small-q5_1.bin", "<!DOCTYPE html><html>401</html>".toByteArray(Charsets.US_ASCII))
        val res = SttModelValidator.validate(file, file.name)
        assertFalse(res.valid)
        assertTrue(res.errorMessage!!.contains("HTML", ignoreCase = true))
    }
}
