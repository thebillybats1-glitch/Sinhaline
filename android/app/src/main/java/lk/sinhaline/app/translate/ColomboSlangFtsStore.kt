package lk.sinhaline.app.translate

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteException
import android.database.sqlite.SQLiteOpenHelper
import android.util.Log
import com.getcapacitor.JSObject
import java.util.Locale

data class ColomboSlangRecord(
    val id: String,
    val sinhala: String,
    val singlish: String,
    val variants: String,
    val english: String,
    val register: String,
    val context: String,
    val score: Double = 1.0,
    val source: String = SOURCE_COLOMBO_SLANG,
    val updatedAt: Long = 0L
) {
    fun toJSObject(): JSObject {
        val obj = JSObject()
        obj.put("id", id)
        obj.put("sinhala", sinhala)
        obj.put("singlish", singlish)
        obj.put("variants", variants)
        obj.put("english", english)
        obj.put("register", register)
        obj.put("context", context)
        obj.put("score", score)
        obj.put("source", source)
        obj.put("updatedAt", updatedAt)
        return obj
    }

    companion object {
        const val SOURCE_COLOMBO_SLANG = "colombo-slang"
        const val SOURCE_USER_SLANG = "user-slang"
    }
}

/**
 * Android SQLite FTS store for Colombo Sinhala/Singlish slang retrieval plus
 * persistent user-defined slang/corrections (`user_slang_fts`).
 *
 * Uses `CREATE VIRTUAL TABLE ... USING fts5(...)` when available and falls back
 * transparently to `fts4` (present across all Android SQLite builds) or a plain
 * `LIKE`-searchable table if neither FTS module is compiled into system SQLite.
 */
class ColomboSlangFtsStore(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
        createBuiltInTables(db)
        createUserSlangTables(db)
        seedDefaultEntries(db)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < 2) {
            // Non-destructive migration: add user_slang_meta + user_slang_fts tables
            createUserSlangTables(db)
        }
    }

    private fun createFtsTable(db: SQLiteDatabase, tableName: String) {
        val fts5Sql = """
            CREATE VIRTUAL TABLE IF NOT EXISTS $tableName USING fts5(
                entry_id UNINDEXED,
                sinhala,
                singlish,
                variants,
                english,
                context,
                register
            )
        """.trimIndent()
        val fts4Sql = """
            CREATE VIRTUAL TABLE IF NOT EXISTS $tableName USING fts4(
                entry_id,
                sinhala,
                singlish,
                variants,
                english,
                context,
                register,
                notindexed=entry_id
            )
        """.trimIndent()
        try {
            db.execSQL(fts5Sql)
        } catch (e: SQLiteException) {
            Log.w(TAG, "SQLite fts5 unavailable for $tableName (${e.message}); falling back to fts4")
            try {
                db.execSQL(fts4Sql)
            } catch (e2: SQLiteException) {
                Log.w(TAG, "SQLite fts4 unavailable for $tableName (${e2.message}); falling back to plain table")
                db.execSQL(
                    """
                    CREATE TABLE IF NOT EXISTS $tableName (
                        entry_id TEXT,
                        sinhala TEXT,
                        singlish TEXT,
                        variants TEXT,
                        english TEXT,
                        context TEXT,
                        register TEXT
                    )
                    """.trimIndent()
                )
            }
        }
    }

    private fun createBuiltInTables(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $META_TABLE (
                entry_id TEXT PRIMARY KEY,
                norm_sinhala TEXT NOT NULL,
                norm_singlish TEXT NOT NULL,
                norm_variants TEXT NOT NULL,
                norm_english TEXT NOT NULL,
                sinhala TEXT NOT NULL,
                singlish TEXT NOT NULL,
                variants TEXT NOT NULL,
                english TEXT NOT NULL,
                register TEXT NOT NULL,
                context TEXT NOT NULL
            )
            """.trimIndent()
        )
        createFtsTable(db, FTS_TABLE)
    }

    private fun createUserSlangTables(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS $USER_META_TABLE (
                entry_id TEXT PRIMARY KEY,
                norm_sinhala TEXT NOT NULL,
                norm_singlish TEXT NOT NULL,
                norm_variants TEXT NOT NULL,
                norm_english TEXT NOT NULL,
                sinhala TEXT NOT NULL,
                singlish TEXT NOT NULL,
                variants TEXT NOT NULL,
                english TEXT NOT NULL,
                register TEXT NOT NULL,
                context TEXT NOT NULL,
                updated_at INTEGER NOT NULL
            )
            """.trimIndent()
        )
        createFtsTable(db, USER_FTS_TABLE)
    }

    @Synchronized
    fun seedDefaultEntries(db: SQLiteDatabase = writableDatabase) {
        val count = db.rawQuery("SELECT COUNT(*) FROM $META_TABLE", null).use { cursor ->
            if (cursor.moveToFirst()) cursor.getInt(0) else 0
        }
        if (count > 0) return

        for (item in DEFAULT_CORPUS) {
            upsertInternal(
                db = db,
                id = item[0],
                sinhala = item[1],
                singlish = item[2],
                variants = item[3],
                english = item[4],
                register = item[5],
                context = item[6]
            )
        }
    }

    @Synchronized
    fun upsertEntry(
        id: String,
        sinhala: String,
        singlish: String,
        variants: String,
        english: String,
        register: String,
        context: String
    ) {
        val db = writableDatabase
        upsertInternal(db, id, sinhala, singlish, variants, english, register, context)
    }

    private fun upsertInternal(
        db: SQLiteDatabase,
        id: String,
        sinhala: String,
        singlish: String,
        variants: String,
        english: String,
        register: String,
        context: String
    ) {
        val cv = ContentValues().apply {
            put("entry_id", id)
            put("norm_sinhala", normalize(sinhala))
            put("norm_singlish", normalize(singlish))
            put("norm_variants", normalize(variants))
            put("norm_english", normalize(english))
            put("sinhala", sinhala)
            put("singlish", singlish)
            put("variants", variants)
            put("english", english)
            put("register", register)
            put("context", context)
        }
        db.insertWithOnConflict(META_TABLE, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        db.delete(FTS_TABLE, "entry_id = ?", arrayOf(id))

        val ftsCv = ContentValues().apply {
            put("entry_id", id)
            put("sinhala", sinhala)
            put("singlish", singlish)
            put("variants", variants)
            put("english", english)
            put("context", context)
            put("register", register)
        }
        db.insert(FTS_TABLE, null, ftsCv)
    }

    /**
     * Upserts a user-defined slang/correction record into `user_slang_meta` and `user_slang_fts`.
     */
    @Synchronized
    fun upsertUserSlang(
        id: String,
        sinhala: String,
        singlish: String,
        variants: String,
        english: String,
        register: String = "casual",
        context: String = ""
    ): ColomboSlangRecord {
        val now = System.currentTimeMillis()
        val cleanId = id.trim()
        val cleanSinhala = sinhala.trim()
        val cleanSinglish = singlish.trim()
        val cleanVariants = variants.trim()
        val cleanEnglish = english.trim()
        val cleanRegister = register.trim().ifEmpty { "casual" }
        val cleanContext = context.trim()

        val db = writableDatabase
        val cv = ContentValues().apply {
            put("entry_id", cleanId)
            put("norm_sinhala", normalize(cleanSinhala))
            put("norm_singlish", normalize(cleanSinglish))
            put("norm_variants", normalize(cleanVariants))
            put("norm_english", normalize(cleanEnglish))
            put("sinhala", cleanSinhala)
            put("singlish", cleanSinglish)
            put("variants", cleanVariants)
            put("english", cleanEnglish)
            put("register", cleanRegister)
            put("context", cleanContext)
            put("updated_at", now)
        }
        db.insertWithOnConflict(USER_META_TABLE, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        db.delete(USER_FTS_TABLE, "entry_id = ?", arrayOf(cleanId))

        val ftsCv = ContentValues().apply {
            put("entry_id", cleanId)
            put("sinhala", cleanSinhala)
            put("singlish", cleanSinglish)
            put("variants", cleanVariants)
            put("english", cleanEnglish)
            put("context", cleanContext)
            put("register", cleanRegister)
        }
        db.insert(USER_FTS_TABLE, null, ftsCv)

        return ColomboSlangRecord(
            id = cleanId,
            sinhala = cleanSinhala,
            singlish = cleanSinglish,
            variants = cleanVariants,
            english = cleanEnglish,
            register = cleanRegister,
            context = cleanContext,
            score = 1.5,
            source = ColomboSlangRecord.SOURCE_USER_SLANG,
            updatedAt = now
        )
    }

    @Synchronized
    fun deleteUserSlang(id: String): Boolean {
        val cleanId = id.trim()
        if (cleanId.isEmpty()) return false
        val db = writableDatabase
        db.delete(USER_FTS_TABLE, "entry_id = ?", arrayOf(cleanId))
        return db.delete(USER_META_TABLE, "entry_id = ?", arrayOf(cleanId)) > 0
    }

    @Synchronized
    fun listUserSlang(limit: Int = 200): List<ColomboSlangRecord> {
        val db = readableDatabase
        val out = mutableListOf<ColomboSlangRecord>()
        val sql = """
            SELECT entry_id, sinhala, singlish, variants, english, register, context, updated_at
            FROM $USER_META_TABLE
            ORDER BY updated_at DESC
            LIMIT ?
        """.trimIndent()

        db.rawQuery(sql, arrayOf(limit.coerceIn(1, 1000).toString())).use { cursor ->
            while (cursor.moveToNext()) {
                out.add(
                    ColomboSlangRecord(
                        id = cursor.getString(0),
                        sinhala = cursor.getString(1),
                        singlish = cursor.getString(2),
                        variants = cursor.getString(3),
                        english = cursor.getString(4),
                        register = cursor.getString(5),
                        context = cursor.getString(6),
                        score = 1.5,
                        source = ColomboSlangRecord.SOURCE_USER_SLANG,
                        updatedAt = cursor.getLong(7)
                    )
                )
            }
        }
        return out
    }

    @Synchronized
    fun lookupUserSlangExact(query: String): ColomboSlangRecord? {
        val norm = normalize(query)
        if (norm.isEmpty()) return null

        val db = readableDatabase
        val sql = """
            SELECT entry_id, sinhala, singlish, variants, english, register, context, updated_at
            FROM $USER_META_TABLE
            WHERE norm_sinhala = ?
               OR norm_singlish = ?
               OR norm_english = ?
               OR (' ' || norm_variants || ' ') LIKE ?
            ORDER BY updated_at DESC
            LIMIT 1
        """.trimIndent()
        val likePattern = "% $norm %"

        db.rawQuery(sql, arrayOf(norm, norm, norm, likePattern)).use { cursor ->
            if (!cursor.moveToFirst()) return null
            return ColomboSlangRecord(
                id = cursor.getString(0),
                sinhala = cursor.getString(1),
                singlish = cursor.getString(2),
                variants = cursor.getString(3),
                english = cursor.getString(4),
                register = cursor.getString(5),
                context = cursor.getString(6),
                score = 1.5,
                source = ColomboSlangRecord.SOURCE_USER_SLANG,
                updatedAt = cursor.getLong(7)
            )
        }
    }

    @Synchronized
    fun searchUserSlangFts(query: String, limit: Int = 5): List<ColomboSlangRecord> {
        val norm = normalize(query)
        if (norm.isEmpty()) return emptyList()
        val tokens = norm.split(" ").filter { it.isNotBlank() }
        if (tokens.isEmpty()) return emptyList()

        val matchExpr = tokens.joinToString(" OR ") { tok ->
            "\"${tok.replace("\"", "\"\"")}\""
        }

        val db = readableDatabase
        val safeLimit = limit.coerceAtLeast(1)
        val out = mutableListOf<ColomboSlangRecord>()
        val sql = """
            SELECT m.entry_id, m.sinhala, m.singlish, m.variants, m.english, m.register, m.context, m.updated_at
            FROM $USER_FTS_TABLE f
            INNER JOIN $USER_META_TABLE m ON m.entry_id = f.entry_id
            WHERE $USER_FTS_TABLE MATCH ?
            ORDER BY m.updated_at DESC
            LIMIT ?
        """.trimIndent()

        try {
            db.rawQuery(sql, arrayOf(matchExpr, safeLimit.toString())).use { cursor ->
                var rankIdx = 0
                while (cursor.moveToNext()) {
                    val score = 1.5 / (1.0 + rankIdx)
                    rankIdx++
                    out.add(
                        ColomboSlangRecord(
                            id = cursor.getString(0),
                            sinhala = cursor.getString(1),
                            singlish = cursor.getString(2),
                            variants = cursor.getString(3),
                            english = cursor.getString(4),
                            register = cursor.getString(5),
                            context = cursor.getString(6),
                            score = score,
                            source = ColomboSlangRecord.SOURCE_USER_SLANG,
                            updatedAt = cursor.getLong(7)
                        )
                    )
                }
            }
        } catch (e: SQLiteException) {
            // Fallback for plain table when neither fts5 nor fts4 is available
            val likePattern = "%$norm%"
            val likeSql = """
                SELECT entry_id, sinhala, singlish, variants, english, register, context, updated_at
                FROM $USER_META_TABLE
                WHERE norm_sinhala LIKE ?
                   OR norm_singlish LIKE ?
                   OR norm_variants LIKE ?
                   OR norm_english LIKE ?
                ORDER BY updated_at DESC
                LIMIT ?
            """.trimIndent()
            db.rawQuery(
                likeSql,
                arrayOf(likePattern, likePattern, likePattern, likePattern, safeLimit.toString())
            ).use { cursor ->
                var rankIdx = 0
                while (cursor.moveToNext()) {
                    val score = 1.5 / (1.0 + rankIdx)
                    rankIdx++
                    out.add(
                        ColomboSlangRecord(
                            id = cursor.getString(0),
                            sinhala = cursor.getString(1),
                            singlish = cursor.getString(2),
                            variants = cursor.getString(3),
                            english = cursor.getString(4),
                            register = cursor.getString(5),
                            context = cursor.getString(6),
                            score = score,
                            source = ColomboSlangRecord.SOURCE_USER_SLANG,
                            updatedAt = cursor.getLong(7)
                        )
                    )
                }
            }
        }
        return out
    }

    @Synchronized
    fun lookupExact(query: String): ColomboSlangRecord? {
        // User-defined slang corrections always take priority over built-in defaults
        lookupUserSlangExact(query)?.let { return it }

        val norm = normalize(query)
        if (norm.isEmpty()) return null

        val db = readableDatabase
        val sql = """
            SELECT entry_id, sinhala, singlish, variants, english, register, context
            FROM $META_TABLE
            WHERE norm_sinhala = ?
               OR norm_singlish = ?
               OR norm_english = ?
               OR (' ' || norm_variants || ' ') LIKE ?
            LIMIT 1
        """.trimIndent()
        val likePattern = "% $norm %"

        db.rawQuery(sql, arrayOf(norm, norm, norm, likePattern)).use { cursor ->
            if (!cursor.moveToFirst()) return null
            return ColomboSlangRecord(
                id = cursor.getString(0),
                sinhala = cursor.getString(1),
                singlish = cursor.getString(2),
                variants = cursor.getString(3),
                english = cursor.getString(4),
                register = cursor.getString(5),
                context = cursor.getString(6),
                score = 1.0,
                source = ColomboSlangRecord.SOURCE_COLOMBO_SLANG
            )
        }
    }

    @Synchronized
    fun searchFts(query: String, limit: Int = 5): List<ColomboSlangRecord> {
        val norm = normalize(query)
        if (norm.isEmpty()) return emptyList()
        val tokens = norm.split(" ").filter { it.isNotBlank() }
        if (tokens.isEmpty()) return emptyList()

        val matchExpr = tokens.joinToString(" OR ") { tok ->
            "\"${tok.replace("\"", "\"\"")}\""
        }

        val db = readableDatabase
        val safeLimit = limit.coerceAtLeast(1)
        val out = mutableListOf<ColomboSlangRecord>()
        val sql = """
            SELECT m.entry_id, m.sinhala, m.singlish, m.variants, m.english, m.register, m.context
            FROM $FTS_TABLE f
            INNER JOIN $META_TABLE m ON m.entry_id = f.entry_id
            WHERE $FTS_TABLE MATCH ?
            LIMIT ?
        """.trimIndent()

        try {
            db.rawQuery(sql, arrayOf(matchExpr, safeLimit.toString())).use { cursor ->
                var rankIdx = 0
                while (cursor.moveToNext()) {
                    val score = 1.0 / (1.0 + rankIdx)
                    rankIdx++
                    out.add(
                        ColomboSlangRecord(
                            id = cursor.getString(0),
                            sinhala = cursor.getString(1),
                            singlish = cursor.getString(2),
                            variants = cursor.getString(3),
                            english = cursor.getString(4),
                            register = cursor.getString(5),
                            context = cursor.getString(6),
                            score = score,
                            source = ColomboSlangRecord.SOURCE_COLOMBO_SLANG
                        )
                    )
                }
            }
        } catch (e: SQLiteException) {
            // Fallback for plain table when neither fts5 nor fts4 is available
            val likePattern = "%$norm%"
            val likeSql = """
                SELECT entry_id, sinhala, singlish, variants, english, register, context
                FROM $META_TABLE
                WHERE norm_sinhala LIKE ?
                   OR norm_singlish LIKE ?
                   OR norm_variants LIKE ?
                   OR norm_english LIKE ?
                LIMIT ?
            """.trimIndent()
            db.rawQuery(
                likeSql,
                arrayOf(likePattern, likePattern, likePattern, likePattern, safeLimit.toString())
            ).use { cursor ->
                var rankIdx = 0
                while (cursor.moveToNext()) {
                    val score = 1.0 / (1.0 + rankIdx)
                    rankIdx++
                    out.add(
                        ColomboSlangRecord(
                            id = cursor.getString(0),
                            sinhala = cursor.getString(1),
                            singlish = cursor.getString(2),
                            variants = cursor.getString(3),
                            english = cursor.getString(4),
                            register = cursor.getString(5),
                            context = cursor.getString(6),
                            score = score,
                            source = ColomboSlangRecord.SOURCE_COLOMBO_SLANG
                        )
                    )
                }
            }
        }
        return out
    }

    /**
     * Searches `user_slang_fts` first and merges non-duplicate results from built-in
     * `colombo_slang_fts`, preserving user-defined corrections at top priority.
     */
    @Synchronized
    fun searchCombinedSlang(query: String, limit: Int = 5): List<ColomboSlangRecord> {
        val safeLimit = limit.coerceIn(1, 20)
        val combined = mutableListOf<ColomboSlangRecord>()
        val seenKeys = mutableSetOf<String>()

        fun addUnique(record: ColomboSlangRecord) {
            val key = normalize(record.singlish).ifEmpty { normalize(record.sinhala) }.ifEmpty { record.id }
            if (seenKeys.add(key)) {
                combined.add(record)
            }
        }

        lookupUserSlangExact(query)?.let { addUnique(it) }
        for (hit in searchUserSlangFts(query, safeLimit)) {
            if (combined.size >= safeLimit) break
            addUnique(hit)
        }
        for (hit in searchFts(query, safeLimit)) {
            if (combined.size >= safeLimit) break
            addUnique(hit)
        }
        return combined.take(safeLimit)
    }

    /**
     * Formats prioritized user slang + Colombo slang hits into a concise glossary block
     * injected into on-device LiteRT-LM prompts.
     */
    @Synchronized
    fun formatSlangHintsForPrompt(query: String, limit: Int = 4): String {
        val hits = searchCombinedSlang(query, limit)
        if (hits.isEmpty()) return ""
        return buildString {
            append("Slang & User Glossary Hints:")
            for (hit in hits) {
                val tag = if (hit.source == ColomboSlangRecord.SOURCE_USER_SLANG) "[User]" else "[Colombo]"
                val term = listOf(hit.sinhala, hit.singlish).filter { it.isNotBlank() }.joinToString(" / ")
                append("\n- $tag $term = ${hit.english} (${hit.register})")
            }
        }
    }

    override fun close() {
        super.close()
    }

    private fun normalize(raw: String): String {
        return raw.lowercase(Locale.ROOT)
            .replace(Regex("[.,!?;:'\"()\\[\\]{}\\-–—…/\\\\|_*]+"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
    }

    companion object {
        private const val TAG = "ColomboSlangFtsStore"
        private const val DB_NAME = "sinhaline_colombo_slang_fts.db"
        private const val DB_VERSION = 2
        private const val META_TABLE = "colombo_slang_meta"
        private const val FTS_TABLE = "colombo_slang_fts"
        private const val USER_META_TABLE = "user_slang_meta"
        private const val USER_FTS_TABLE = "user_slang_fts"

        private val DEFAULT_CORPUS: List<List<String>> = listOf(
            listOf(
                "cmb_machan",
                "මචං",
                "machan",
                "machang mchn macho මචන්",
                "bro buddy mate",
                "casual",
                "Friendly address between peers in Colombo."
            ),
            listOf(
                "cmb_ela",
                "එළ",
                "ela",
                "ela kiri elakiri elaz එළකිරි",
                "awesome cool great",
                "casual",
                "Colombo approval or excitement."
            ),
            listOf(
                "cmb_patta",
                "පට්ට",
                "patta",
                "patta scene patta wadak පට්ටයි",
                "intense epic really good",
                "casual",
                "Colombo intensifier for events, food, or traffic."
            ),
            listOf(
                "cmb_awlak_na",
                "අවුලක් නෑ",
                "awlak na",
                "aulak na awulak nae අවුලක් නැහැ",
                "no problem no worries all good",
                "casual",
                "Reassuring someone there is no issue."
            ),
            listOf(
                "cmb_scene_eka",
                "සීන් එක",
                "scene eka",
                "seen eka mokakda scene eka මොකක්ද සීන් එක",
                "situation what's going on",
                "casual",
                "Colombo Singlish for situation or what is happening."
            ),
            listOf(
                "cmb_sirawata",
                "සිරාවට",
                "sirawata",
                "siraawatama sira da sirada සිරාවටම",
                "seriously for real",
                "casual",
                "Checking if a statement is genuine."
            )
        )
    }
}
