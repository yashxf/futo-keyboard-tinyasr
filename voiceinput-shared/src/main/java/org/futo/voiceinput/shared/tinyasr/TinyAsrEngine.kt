package org.futo.voiceinput.shared.tinyasr

import android.content.Context
import android.util.Log
import kotlinx.coroutines.DelicateCoroutinesApi
import kotlinx.coroutines.newSingleThreadContext
import kotlinx.coroutines.withContext
import org.futo.voiceinput.shared.ggml.DecodingMode
import org.futo.voiceinput.shared.ggml.InferenceCancelledException
import org.futo.voiceinput.shared.ggml.InvalidModelException
import org.futo.voiceinput.shared.types.SpeechModel
import org.json.JSONArray
import org.json.JSONException
import java.io.File
import java.io.FileOutputStream

@OptIn(DelicateCoroutinesApi::class)
val tinyAsrInferenceContext = newSingleThreadContext("tinyasr-inference")

object TinyAsrEngine {
    private const val TAG = "FutoTinyASR"
    private const val ASSET_DIR = "tinyasr"
    private const val MODEL_FILE = "en-fa.tzf"
    private const val VAD_FILE = "silero_vad.onnx"
    private const val PARA_FILE = "tinypar.tpar"

    init {
        System.loadLibrary("tinyasr_futo")
    }

    @Volatile
    private var cachedModelsHandle: Long = 0L

    private fun extractAssetsIfNeeded(context: Context): File {
        val outDir = File(context.filesDir, "tinyasr")
        outDir.mkdirs()
        val files = listOf(MODEL_FILE, VAD_FILE, PARA_FILE)
        val am = context.assets
        for (name in files) {
            val out = File(outDir, name)
            if (out.exists() && out.length() > 0L) continue
            val tmp = File(outDir, "$name.tmp")
            am.open("$ASSET_DIR/$name").use { input ->
                FileOutputStream(tmp).use { output ->
                    val buf = ByteArray(65536)
                    while (true) {
                        val r = input.read(buf)
                        if (r <= 0) break
                        output.write(buf, 0, r)
                    }
                }
            }
            if (!tmp.renameTo(out)) {
                tmp.copyTo(out, overwrite = true)
                tmp.delete()
            }
        }
        return outDir
    }

    @Synchronized
    fun ensureLoaded(context: Context): Long {
        if (cachedModelsHandle != 0L) return cachedModelsHandle
        val dir = extractAssetsIfNeeded(context)
        val paraFile = File(dir, PARA_FILE)
        val handle = nativeLoad(
            File(dir, MODEL_FILE).absolutePath,
            File(dir, VAD_FILE).absolutePath,
            if (paraFile.exists()) paraFile.absolutePath else null
        )
        if (handle == 0L) {
            throw InvalidModelException()
        }
        cachedModelsHandle = handle
        return handle
    }

    fun newCancelFlag(): Long = nativeNewCancelFlag()
    fun setCancelFlag(ptr: Long) = nativeSetCancelFlag(ptr)
    fun freeCancelFlag(ptr: Long) = nativeFreeCancelFlag(ptr)

    fun infer(handle: Long, samples: FloatArray, lang: String, beam: Int, cancelPtr: Long): String {
        return nativeInfer(handle, samples, lang, beam, cancelPtr)
    }

    fun sessionNew(handle: Long, lang: String = "en", beam: Int = 4): Long =
        nativeSessionNew(handle, lang, beam)

    fun sessionPush(session: Long, samples: FloatArray): String =
        nativeSessionPush(session, samples)

    fun sessionFinish(session: Long): String =
        nativeSessionFinish(session)

    fun sessionFree(session: Long) =
        nativeSessionFree(session)

    @JvmStatic
    private external fun nativeLoad(asrPath: String, vadPath: String, paraPath: String?): Long

    @JvmStatic
    private external fun nativeFree(models: Long)

    @JvmStatic
    private external fun nativeNewCancelFlag(): Long

    @JvmStatic
    private external fun nativeSetCancelFlag(ptr: Long)

    @JvmStatic
    private external fun nativeFreeCancelFlag(ptr: Long)

    @JvmStatic
    private external fun nativeInfer(
        models: Long,
        samples: FloatArray,
        lang: String,
        beam: Int,
        cancelPtr: Long
    ): String

    @JvmStatic
    private external fun nativeSessionNew(models: Long, lang: String, beam: Int): Long

    @JvmStatic
    private external fun nativeSessionPush(session: Long, samples: FloatArray): String

    @JvmStatic
    private external fun nativeSessionFinish(session: Long): String

    @JvmStatic
    private external fun nativeSessionFree(session: Long)
}

/**
 * Stateful streaming session wrapper for TinyASR. All native calls run sequentially on
 * [tinyAsrInferenceContext]. Emits live partial text and detects end-of-utterance (eou).
 */
class TinyAsrStreamSession(private val modelsHandle: Long, lang: String = "en") {
    private var sessionHandle: Long = TinyAsrEngine.sessionNew(modelsHandle, lang, 4)
    private val committed = StringBuilder()
    private var partial = ""
    var eouDetected: Boolean = false
        private set

    fun isOpen(): Boolean = sessionHandle != 0L

    fun push(samples: FloatArray): String {
        if (sessionHandle == 0L || samples.isEmpty()) return currentText()
        parseEvents(TinyAsrEngine.sessionPush(sessionHandle, samples))
        return currentText()
    }

    fun finish(): String {
        if (sessionHandle == 0L) return committed.toString().trim()
        parseEvents(TinyAsrEngine.sessionFinish(sessionHandle))
        val text = committed.toString().trim()
        Log.i("FutoTinyASR", "tinyasr stream final(${text.length}): $text")
        close()
        return text
    }

    fun close() {
        if (sessionHandle != 0L) {
            TinyAsrEngine.sessionFree(sessionHandle)
            sessionHandle = 0L
        }
    }

    fun currentText(): String {
        val c = committed.toString()
        return if (partial.isEmpty()) c.trim()
        else if (c.isEmpty()) partial.trim()
        else "$c $partial".trim()
    }

    private fun parseEvents(json: String) {
        if (json.isEmpty() || json == "[]") return
        try {
            val arr = JSONArray(json)
            for (i in 0 until arr.length()) {
                val o = arr.optJSONObject(i) ?: continue
                when (o.optString("type")) {
                    "commit", "replace" -> {
                        if (o.optString("type") == "replace") committed.setLength(0)
                        appendWords(committed, o.optJSONArray("words"))
                    }
                    "partial" -> {
                        val sb = StringBuilder()
                        appendWords(sb, o.optJSONArray("open"))
                        appendWords(sb, o.optJSONArray("tail"))
                        partial = sb.toString()
                    }
                    "eou" -> {
                        if (o.optDouble("p", 0.0) > 0.5) {
                            eouDetected = true
                        }
                    }
                }
            }
        } catch (e: JSONException) {
            Log.w("FutoTinyASR", "bad event json: ${e.message}")
        }
    }

    private fun appendWords(sb: StringBuilder, words: JSONArray?) {
        if (words == null) return
        for (i in 0 until words.length()) {
            val w = words.optJSONObject(i) ?: continue
            val t = w.optString("text", "")
            if (t.isEmpty()) continue
            if (sb.length > 0 && !t.startsWith("\n") && !isPunctOnly(t)) sb.append(' ')
            sb.append(t.trim())
        }
    }

    private fun isPunctOnly(t: String): Boolean {
        val s = t.trim()
        return s.length == 1 && ".,!?;:)]}%".indexOf(s[0]) >= 0
    }
}

class TinyAsrModel(context: Context) : SpeechModel {
    private val appContext = context.applicationContext
    private val handle: Long = TinyAsrEngine.ensureLoaded(appContext)

    @Volatile
    private var activeCancelPtr: Long = 0L

    fun createStreamSession(lang: String = "en"): TinyAsrStreamSession =
        TinyAsrStreamSession(handle, lang)

    override suspend fun infer(
        samples: FloatArray,
        prompt: String,
        languages: Array<String>,
        bailLanguages: Array<String>,
        decodingMode: DecodingMode,
        suppressNonSpeechTokens: Boolean,
        partialResultCallback: (String) -> Unit
    ): String = withContext(tinyAsrInferenceContext) {
        val lang = if (languages.contains("en") || languages.isEmpty()) "en" else "en"
        val cancelPtr = TinyAsrEngine.newCancelFlag()
        activeCancelPtr = cancelPtr
        try {
            val result = TinyAsrEngine.infer(handle, samples, lang, 4, cancelPtr).trim()
            if (result == "<>CANCELLED<>") {
                throw InferenceCancelledException()
            }
            return@withContext result
        } finally {
            activeCancelPtr = 0L
            TinyAsrEngine.freeCancelFlag(cancelPtr)
        }
    }

    override fun cancel() {
        val ptr = activeCancelPtr
        if (ptr != 0L) {
            TinyAsrEngine.setCancelFlag(ptr)
        }
    }

    override suspend fun close() {
        // Native TinyASR handle stays process-cached in TinyAsrEngine for instant reuse.
    }
}
