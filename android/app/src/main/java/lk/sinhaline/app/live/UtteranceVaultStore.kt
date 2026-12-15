package lk.sinhaline.app.live

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.getcapacitor.JSObject

data class UtteranceLatencyTelemetry(
    val audioEndMs: Long,
    val sttDoneMs: Long? = null,
    val translateDoneMs: Long? = null,
    val sttLatencyMs: Long? = null,
    val translateLatencyMs: Long? = null,
    val totalE2eMs: Long? = null,
    val sttEngine: String? = null,
    val translationEngine: String? = null
) {
    fun toJSObject(): JSObject {
        val obj = JSObject()
        obj.put("audio_end_ms", audioEndMs)
        sttDoneMs?.let { obj.put("stt_done_ms", it) }
        translateDoneMs?.let { obj.put("translate_done_ms", it) }
        val derivedSttLatency = sttLatencyMs ?: sttDoneMs?.let { (it - audioEndMs).coerceAtLeast(0L) }
        val derivedTranslateLatency = translateLatencyMs ?: if (sttDoneMs != null && translateDoneMs != null) {
            (translateDoneMs - sttDoneMs).coerceAtLeast(0L)
        } else {
            null
        }
        val derivedTotal = totalE2eMs ?: translateDoneMs?.let { (it - audioEndMs).coerceAtLeast(0L) }
        derivedSttLatency?.let { obj.put("stt_latency_ms", it) }
        derivedTranslateLatency?.let { obj.put("translate_latency_ms", it) }
        derivedTotal?.let { obj.put("total_e2e_ms", it) }
        sttEngine?.takeIf { it.isNotBlank() }?.let { obj.put("stt_engine", it) }
        translationEngine?.takeIf { it.isNotBlank() }?.let { obj.put("translation_engine", it) }
        return obj
    }

    fun toJson(): String = toJSObject().toString()
}

data class RecordingSessionRecord(
    val id: String,
    val scenario: String,
    val startedAt: Long,
    val endedAt: Long?,
    val notes: String?
)

data class UtteranceClipRecord(
    val id: String,
    val sessionId: String,
    val speakerLabel: String,
    val scenario: String,
    val createdAt: Long,
    val durationMs: Long,
    val rawWavPath: String,
    val whisperTranscript: String?,
    val gemmaTranslation: String?,
    val correctedTranscript: String?,
    val correctedTranslation: String?,
    val verificationStatus: String,
    val latencyJson: String?
) {
    fun toJSObject(): JSObject {
        val obj = JSObject()
        obj.put("id", id)
        obj.put("sessionId", sessionId)
        obj.put("speakerLabel", speakerLabel)
        obj.put("scenario", scenario)
        obj.put("createdAt", createdAt)
        obj.put("durationMs", durationMs)
        obj.put("rawWavPath", rawWavPath)
        obj.put("whisperTranscript", whisperTranscript ?: "")
        obj.put("gemmaTranslation", gemmaTranslation ?: "")
        obj.put("correctedTranscript", correctedTranscript ?: "")
        obj.put("correctedTranslation", correctedTranslation ?: "")
        obj.put("verificationStatus", verificationStatus)
        obj.put("latencyJson", latencyJson ?: "")
        return obj
    }
}

/**
 * Persistent SQLite store for Live Listen recording sessions and per-turn utterance clips,
 * supporting manual verification, speaker relabeling, and Phase 7f fine-tuning export.
 */
class UtteranceVaultStore(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $SESSIONS_TABLE (
                id TEXT PRIMARY KEY,
                scenario TEXT NOT NULL,
                started_at INTEGER NOT NULL,
                ended_at INTEGER,
                notes TEXT
            )
            """.trimIndent()
        )
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $CLIPS_TABLE (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                speaker_label TEXT NOT NULL,
                scenario TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                raw_wav_path TEXT NOT NULL,
                whisper_transcript TEXT,
                gemma_translation TEXT,
                corrected_transcript TEXT,
                corrected_translation TEXT,
                verification_status TEXT NOT NULL DEFAULT '$STATUS_UNVERIFIED',
                latency_json TEXT
            )
            """.trimIndent()
        )
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_clips_session ON $CLIPS_TABLE(session_id)")
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_clips_created ON $CLIPS_TABLE(created_at DESC)")
        db.execSQL("CREATE INDEX IF NOT EXISTS idx_clips_status ON $CLIPS_TABLE(verification_status)")
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        // Non-destructive migrations only for user-captured audio metadata
        onCreate(db)
    }

    @Synchronized
    fun createSession(id: String, scenario: String, startedAt: Long = System.currentTimeMillis(), notes: String? = null) {
        val cv = ContentValues().apply {
            put("id", id)
            put("scenario", scenario)
            put("started_at", startedAt)
            put("notes", notes)
        }
        writableDatabase.insertWithOnConflict(SESSIONS_TABLE, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    @Synchronized
    fun endSession(id: String, endedAt: Long = System.currentTimeMillis()) {
        val cv = ContentValues().apply {
            put("ended_at", endedAt)
        }
        writableDatabase.update(SESSIONS_TABLE, cv, "id = ?", arrayOf(id))
    }

    @Synchronized
    fun insertClip(clip: UtteranceClipRecord) {
        val cv = ContentValues().apply {
            put("id", clip.id)
            put("session_id", clip.sessionId)
            put("speaker_label", clip.speakerLabel)
            put("scenario", clip.scenario)
            put("created_at", clip.createdAt)
            put("duration_ms", clip.durationMs)
            put("raw_wav_path", clip.rawWavPath)
            put("whisper_transcript", clip.whisperTranscript)
            put("gemma_translation", clip.gemmaTranslation)
            put("corrected_transcript", clip.correctedTranscript)
            put("corrected_translation", clip.correctedTranslation)
            put("verification_status", clip.verificationStatus)
            put("latency_json", clip.latencyJson)
        }
        writableDatabase.insertWithOnConflict(CLIPS_TABLE, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    @Synchronized
    fun updateClip(
        id: String,
        speakerLabel: String? = null,
        whisperTranscript: String? = null,
        gemmaTranslation: String? = null,
        correctedTranscript: String? = null,
        correctedTranslation: String? = null,
        verificationStatus: String? = null,
        latencyJson: String? = null
    ): Boolean {
        val cv = ContentValues()
        speakerLabel?.let { cv.put("speaker_label", it) }
        whisperTranscript?.let { cv.put("whisper_transcript", it) }
        gemmaTranslation?.let { cv.put("gemma_translation", it) }
        correctedTranscript?.let { cv.put("corrected_transcript", it) }
        correctedTranslation?.let { cv.put("corrected_translation", it) }
        verificationStatus?.let { cv.put("verification_status", it) }
        latencyJson?.let { cv.put("latency_json", it) }
        if (cv.size() == 0) return false
        return writableDatabase.update(CLIPS_TABLE, cv, "id = ?", arrayOf(id)) > 0
    }

    @Synchronized
    fun updateClipLatency(id: String, telemetry: UtteranceLatencyTelemetry): Boolean {
        return updateClip(id = id, latencyJson = telemetry.toJson())
    }

    @Synchronized
    fun renameSpeakerInSession(sessionId: String, oldLabel: String, newLabel: String): Int {
        val cv = ContentValues().apply {
            put("speaker_label", newLabel)
        }
        return writableDatabase.update(
            CLIPS_TABLE,
            cv,
            "session_id = ? AND speaker_label = ?",
            arrayOf(sessionId, oldLabel)
        )
    }

    @Synchronized
    fun getClip(id: String): UtteranceClipRecord? {
        val sql = "SELECT $CLIP_COLUMNS FROM $CLIPS_TABLE WHERE id = ? LIMIT 1"
        readableDatabase.rawQuery(sql, arrayOf(id)).use { cursor ->
            return if (cursor.moveToFirst()) readClip(cursor) else null
        }
    }

    @Synchronized
    fun listClips(
        sessionId: String? = null,
        verificationStatus: String? = null,
        limit: Int = 200
    ): List<UtteranceClipRecord> {
        val whereParts = mutableListOf<String>()
        val args = mutableListOf<String>()
        if (!sessionId.isNullOrBlank()) {
            whereParts.add("session_id = ?")
            args.add(sessionId)
        }
        if (!verificationStatus.isNullOrBlank()) {
            whereParts.add("verification_status = ?")
            args.add(verificationStatus)
        }
        val whereClause = if (whereParts.isEmpty()) "" else "WHERE ${whereParts.joinToString(" AND ")}"
        val sql = """
            SELECT $CLIP_COLUMNS
            FROM $CLIPS_TABLE
            $whereClause
            ORDER BY created_at DESC
            LIMIT ?
        """.trimIndent()
        args.add(limit.coerceIn(1, 2000).toString())

        val out = mutableListOf<UtteranceClipRecord>()
        readableDatabase.rawQuery(sql, args.toTypedArray()).use { cursor ->
            while (cursor.moveToNext()) {
                out.add(readClip(cursor))
            }
        }
        return out
    }

    @Synchronized
    fun listClipsChronological(ids: List<String>? = null, onlyVerifiedOrEdited: Boolean = false): List<UtteranceClipRecord> {
        val whereParts = mutableListOf<String>()
        val args = mutableListOf<String>()
        if (!ids.isNullOrEmpty()) {
            val placeholders = ids.joinToString(",") { "?" }
            whereParts.add("id IN ($placeholders)")
            args.addAll(ids)
        }
        if (onlyVerifiedOrEdited) {
            whereParts.add("verification_status IN (?, ?)")
            args.add(STATUS_VERIFIED)
            args.add(STATUS_EDITED)
        }
        val whereClause = if (whereParts.isEmpty()) "" else "WHERE ${whereParts.joinToString(" AND ")}"
        val sql = """
            SELECT $CLIP_COLUMNS
            FROM $CLIPS_TABLE
            $whereClause
            ORDER BY created_at ASC
        """.trimIndent()
        val out = mutableListOf<UtteranceClipRecord>()
        readableDatabase.rawQuery(sql, args.toTypedArray()).use { cursor ->
            while (cursor.moveToNext()) {
                out.add(readClip(cursor))
            }
        }
        return out
    }

    @Synchronized
    fun getUnverifiedOldestClips(limit: Int = 100): List<UtteranceClipRecord> {
        val sql = """
            SELECT $CLIP_COLUMNS
            FROM $CLIPS_TABLE
            WHERE verification_status NOT IN (?, ?)
            ORDER BY created_at ASC
            LIMIT ?
        """.trimIndent()
        val out = mutableListOf<UtteranceClipRecord>()
        readableDatabase.rawQuery(
            sql,
            arrayOf(STATUS_VERIFIED, STATUS_EDITED, limit.coerceAtLeast(1).toString())
        ).use { cursor ->
            while (cursor.moveToNext()) {
                out.add(readClip(cursor))
            }
        }
        return out
    }

    @Synchronized
    fun countUnverifiedClips(): Int {
        val sql = "SELECT COUNT(*) FROM $CLIPS_TABLE WHERE verification_status NOT IN (?, ?)"
        readableDatabase.rawQuery(sql, arrayOf(STATUS_VERIFIED, STATUS_EDITED)).use { cursor ->
            return if (cursor.moveToFirst()) cursor.getInt(0) else 0
        }
    }

    @Synchronized
    fun deleteClip(id: String): Boolean {
        return writableDatabase.delete(CLIPS_TABLE, "id = ?", arrayOf(id)) > 0
    }

    private fun readClip(cursor: Cursor): UtteranceClipRecord {
        return UtteranceClipRecord(
            id = cursor.getString(0),
            sessionId = cursor.getString(1),
            speakerLabel = cursor.getString(2),
            scenario = cursor.getString(3),
            createdAt = cursor.getLong(4),
            durationMs = cursor.getLong(5),
            rawWavPath = cursor.getString(6),
            whisperTranscript = cursor.getString(7),
            gemmaTranslation = cursor.getString(8),
            correctedTranscript = cursor.getString(9),
            correctedTranslation = cursor.getString(10),
            verificationStatus = cursor.getString(11) ?: STATUS_UNVERIFIED,
            latencyJson = cursor.getString(12)
        )
    }

    companion object {
        private const val DB_NAME = "sinhaline_utterance_vault.db"
        private const val DB_VERSION = 1
        private const val SESSIONS_TABLE = "recording_sessions"
        private const val CLIPS_TABLE = "utterance_clips"

        const val STATUS_UNVERIFIED = "unverified"
        const val STATUS_VERIFIED = "verified"
        const val STATUS_EDITED = "edited"

        fun isProtectedStatus(status: String?): Boolean {
            return status == STATUS_VERIFIED || status == STATUS_EDITED
        }

        private const val CLIP_COLUMNS =
            "id, session_id, speaker_label, scenario, created_at, duration_ms, raw_wav_path, " +
                "whisper_transcript, gemma_translation, corrected_transcript, corrected_translation, " +
                "verification_status, latency_json"
    }
}
