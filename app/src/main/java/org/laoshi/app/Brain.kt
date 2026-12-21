package org.laoshi.app

import android.util.Log
import org.json.JSONObject
import java.io.File

/** One character of a phrase with its pinyin. */
data class CharPinyin(val zh: String, val pinyin: String)

/** A chunk of a phrase and what it means, e.g. 洗手间 = bathroom. */
data class Part(val zh: String, val en: String)

/** The phrase the learner is working on (it also becomes a card in their deck). */
data class Phrase(val zh: String, val en: String, val pinyin: String, val chars: List<CharPinyin>, val parts: List<Part> = emptyList()) {
    companion object {
        /** Builds a phrase from the model's JSON; pinyin must have one syllable per character or we make our own. */
        fun from(o: JSONObject?): Phrase? {
            val zh = o?.optString("zh")?.trim()?.takeIf { hasChinese(it) } ?: return null
            val han = zh.filter { Character.UnicodeScript.of(it.code) == Character.UnicodeScript.HAN }.map { it.toString() }
            val given = o.optJSONArray("chars")?.let { a -> (0 until a.length()).map { a.getJSONObject(it).optString("pinyin") } }
                ?: o.optString("pinyin").split(Regex("[\\s,]+")).filter { it.isNotEmpty() }
            val syl = if (given.size == han.size) given else han.map { Pinyin.of(it) }
            val parts = o.optJSONArray("parts")?.let { a ->
                (0 until a.length()).map { a.getJSONObject(it) }.map { Part(it.optString("zh"), it.optString("en")) }.filter { it.zh.isNotBlank() }
            } ?: emptyList()
            return Phrase(zh, o.optString("en").trim(), syl.joinToString(" "), han.zip(syl) { c, s -> CharPinyin(c, s) }, parts)
        }
    }
}

/** A Mandarin piece inside the tutor's sentence, with pinyin for the subtitle. */
data class ChineseBit(val zh: String, val pinyin: String)

/** One thing the tutor says (English with Mandarin mixed in), the phrase being learned, and the verdict. */
data class TutorLine(
    val say: String,
    val phrase: Phrase? = null,
    val focus: String = "",       // the chunk of the phrase to say next ("" = all of it)
    val verdict: String = "",
    val raw: String = "",
    val hidden: Boolean = false,  // review: the learner sees only the English and recalls the Chinese
    val reviewLeft: Int = 0,      // review phrases still to come after this one
)

private val HAN = Regex("[\\u4e00-\\u9fff]+")

fun hasChinese(text: String) = HAN.containsMatchIn(text)

/** The Mandarin pieces of a sentence with pinyin (used when the phone does the work). */
fun chineseBits(text: String): List<ChineseBit> =
    HAN.findAll(text).map { it.value }.distinct().map { ChineseBit(it, Pinyin.of(it)) }.toList()

/** A turn in the conversation, kept so the tutor remembers what was said. */
data class Turn(val fromLearner: Boolean, val text: String)

/** Qwen (GGUF) through llama.cpp, running on the phone's CPU. */
class Brain(private val modelFile: File, private val systemPrompt: String) {
    private var handle = 0L

    val available: Boolean get() = modelFile.exists()

    /** Loads the model ahead of time (takes several seconds) so the first reply isn't slower. */
    @Synchronized
    fun warmUp() {
        if (handle != 0L) return
        require(modelFile.exists()) { "Tutor brain not downloaded yet." }
        val t0 = System.nanoTime()
        handle = nativeOpen(modelFile.absolutePath)
        check(handle != 0L) { "Couldn't load the tutor brain." }
        Log.i("LaoshiBrain", "loaded in ${(System.nanoTime() - t0) / 1_000_000} ms")
    }

    @Synchronized
    fun reply(tutorName: String, history: List<Turn>, learnerSaid: String): TutorLine {
        warmUp()
        val prompt = buildPrompt(tutorName, history.takeLast(24), learnerSaid)
        val t0 = System.nanoTime()
        val raw = nativeGenerate(handle, prompt, 400)
        Log.i("LaoshiBrain", "reply in ${(System.nanoTime() - t0) / 1_000_000} ms: $raw")
        val line = parse(raw) ?: return TutorLine("Sorry, I didn't quite get that. Could you say it again?")
        // Verdicts only judge the learner's Mandarin.
        return line.copy(verdict = if (hasChinese(learnerSaid)) line.verdict else "", raw = raw.trim())
    }

    private fun buildPrompt(tutorName: String, history: List<Turn>, learnerSaid: String): String = buildString {
        append("<|im_start|>system\n")
        append(systemPrompt.replace("{name}", tutorName))
        append("<|im_end|>\n")
        for (turn in history) {
            if (turn.fromLearner) append("<|im_start|>user\n${turn.text}<|im_end|>\n")
            else append("<|im_start|>assistant\n<think>\n\n</think>\n\n${turn.text}<|im_end|>\n")
        }
        append("<|im_start|>user\n$learnerSaid<|im_end|>\n")
        append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    private fun parse(raw: String): TutorLine? {
        val start = raw.indexOf('{')
        val end = raw.lastIndexOf('}')
        if (start < 0 || end <= start) return null
        return try {
            val json = JSONObject(raw.substring(start, end + 1))
            val say = json.optString("say").trim()
            if (say.isEmpty()) return null
            val phrase = Phrase.from(json.optJSONObject("phrase"))
            val focus = json.optString("focus").trim().takeIf { phrase != null && it.isNotEmpty() && phrase.zh.contains(it) } ?: ""
            val verdict = json.optString("verdict").takeIf { it in setOf("correct", "close", "wrong") } ?: ""
            TutorLine(say, phrase, focus, verdict)
        } catch (e: Exception) {
            Log.w("LaoshiBrain", "bad JSON: $raw", e)
            null
        }
    }

    private external fun nativeOpen(modelPath: String): Long
    private external fun nativeGenerate(handle: Long, prompt: String, maxTokens: Int): String
    private external fun nativeClose(handle: Long)

    companion object {
        init { System.loadLibrary("laoshi_llama") }
    }
}
