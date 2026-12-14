package lk.sinhaline.app.translate

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.util.Locale

data class ColomboSlangRecord(
    val id: String,
    val sinhala: String,
    val singlish: String,
    val variants: String,
    val english: String,
    val register: String,
    val context: String,
    val score: Double = 1.0
)

/**
 * Android SQLite FTS5 store for Colombo Sinhala/Singlish slang retrieval.
 * Uses `CREATE VIRTUAL TABLE ... USING fts5(...)` with exact normalized lookup
 * and FTS5 `MATCH` queries, safe for thread-confined or synchronized use.
 */
class ColomboSlangFtsStore(context: Context) :
    SQLiteOpenHelper(context.applicationContext, DB_NAME, null, DB_VERSION) {

    override fun onCreate(db: SQLiteDatabase) {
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
        db.execSQL(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS $FTS_TABLE USING fts5(
                entry_id UNINDEXED,
                sinhala,
                singlish,
                variants,
                english,
                context,
                register
            )
            """.trimIndent()
        )
        seedDefaultEntries(db)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        if (oldVersion < newVersion) {
            db.execSQL("DROP TABLE IF EXISTS $FTS_TABLE")
            db.execSQL("DROP TABLE IF EXISTS $META_TABLE")
            onCreate(db)
        }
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

    @Synchronized
    fun lookupExact(query: String): ColomboSlangRecord? {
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
                score = 1.0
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
        val out = mutableListOf<ColomboSlangRecord>()
        val sql = """
            SELECT m.entry_id, m.sinhala, m.singlish, m.variants, m.english, m.register, m.context
            FROM $FTS_TABLE f
            INNER JOIN $META_TABLE m ON m.entry_id = f.entry_id
            WHERE $FTS_TABLE MATCH ?
            LIMIT ?
        """.trimIndent()

        db.rawQuery(sql, arrayOf(matchExpr, limit.coerceAtLeast(1).toString())).use { cursor ->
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
                        score = score
                    )
                )
            }
        }
        return out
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
        private const val DB_NAME = "sinhaline_colombo_slang_fts.db"
        private const val DB_VERSION = 1
        private const val META_TABLE = "colombo_slang_meta"
        private const val FTS_TABLE = "colombo_slang_fts"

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
