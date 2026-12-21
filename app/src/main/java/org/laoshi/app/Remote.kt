package org.laoshi.app

import android.util.Base64
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * One syllable of the phrase after a try: level "ok" came through, "near" almost, "miss" didn't.
 * Tone: toneOk true/false, or null when unclear; shape = target pitch (Chao 1-5), curve = the learner's pitch
 * in semitones around their own middle voice.
 */
data class SyllableCheck(
    val zh: String, val pinyin: String, val level: String,
    val tone: Int = 0, val toneOk: Boolean? = null, val toneChanged: Boolean = false,
    val shape: List<Int> = emptyList(), val curve: List<Float> = emptyList(),
)

/** One message in the visible chat. who = "tutor" or "me". */
data class ChatMsg(
    val id: String,
    val who: String,
    val text: String,
    val verdict: String = "",
    val phrase: Phrase? = null,       // a phrase card inside her message
    val focus: String = "",
    val hidden: Boolean = false,      // review card: English only until shown
    val reviewLeft: Int = 0,
    val newCard: Boolean = false,
    val words: List<ChineseBit> = emptyList(),  // every Chinese word in her message, with pinyin
    val attempt: Boolean = false,     // my message was a try at the phrase (show colours, not the raw text)
    val check: List<SyllableCheck> = emptyList(),
    val typed: Boolean = false,
)

/** A phrase saved in the learner's deck (kept on the PC). */
data class Card(val id: String, val phrase: Phrase, val best: Double, val tries: Int)

/** What the PC sends back for one turn: the reply, its subtitles and her voice. */
class RemoteTurn(
    val heard: String,
    val attempt: Boolean,             // the learner was trying to say the phrase (show colours, not the raw text)
    val check: List<SyllableCheck>,
    val checked: String,              // what the try was checked against (the phrase, or the chunk in focus)
    val line: TutorLine,
    val newCard: Boolean,
    val bits: List<ChineseBit>,
    val samples: FloatArray,
    val sampleRate: Int,
    val messages: List<ChatMsg> = emptyList(),
)

/**
 * Client for the Laoshi server on the user's PC (over Tailscale).
 * Config: server.json in the app's external files dir: {"url": "http://100.x.y.z:8790", "token": "..."}.
 */
class Remote(configFile: File) {
    private val url: String?
    private val token: String?

    init {
        val cfg = runCatching { JSONObject(configFile.readText()) }.getOrNull()
        url = cfg?.optString("url")?.trimEnd('/')?.takeIf { it.isNotEmpty() }
        token = cfg?.optString("token")?.takeIf { it.isNotEmpty() }
    }

    val configured get() = url != null && token != null

    /** Quick reachability check so we can fall back to the phone's own models. */
    fun reachable(): Boolean = configured && runCatching {
        request("GET", "/v1/health", null, timeoutMs = 2_500).optBoolean("ok")
    }.getOrElse { Log.i(TAG, "PC not reachable: ${it.message}"); false }

    fun turn(tutor: String, audio: FloatArray?, text: String?, revealed: Boolean = false): RemoteTurn {
        val body = JSONObject().put("tutor", tutor).put("revealed", revealed)
        if (text != null) body.put("text", text)
        if (audio != null) body.put("audio_pcm16", encodePcm16(audio))
        val r = request("POST", "/v1/turn", body, timeoutMs = 90_000)
        val heard = r.optString("heard")
        if (heard.isEmpty()) return RemoteTurn("", false, emptyList(), "", TutorLine(""), false, emptyList(), FloatArray(0), 0)
        val checks = checks(r.optJSONArray("check"))
        return RemoteTurn(heard, r.optBoolean("attempt"), checks, r.optString("checked"), line(r), r.optBoolean("new_card"),
            bits(r), decodePcm16(r.getString("audio_pcm16")), r.getInt("sample_rate"), messages(r))
    }

    /** Her opening line (also says what you learned last time). */
    fun hello(tutor: String, switch: Boolean = false): Spoken =
        spoken(request("GET", "/v1/hello?tutor=" + java.net.URLEncoder.encode(tutor, "UTF-8") + "&switch=$switch", null, 30_000))

    /** Make a deck card the phrase being practised. */
    fun practise(cardId: String): Spoken = spoken(request("POST", "/v1/phrase", JSONObject().put("id", cardId), 30_000))

    fun deck(): List<Card> = cards(request("GET", "/v1/deck", null, 10_000))

    /** Start recalling phrases from the deck (due ones first). */
    fun review(): Spoken = spoken(request("POST", "/v1/review", null, 30_000))

    /** A few things to learn next, built on the deck. */
    fun ideas(): List<String> {
        val a = request("GET", "/v1/ideas", null, 90_000).getJSONArray("ideas")
        return (0 until a.length()).map { a.getString(it) }
    }

    fun deleteCard(cardId: String): List<Card> = cards(request("DELETE", "/v1/deck/$cardId", null, 10_000))

    fun speak(text: String, speed: Float = 1f): Triple<List<ChineseBit>, FloatArray, Int> {
        val r = request("POST", "/v1/speak", JSONObject().put("text", text).put("speed", speed.toDouble()), timeoutMs = 30_000)
        return Triple(bits(r), decodePcm16(r.getString("audio_pcm16")), r.getInt("sample_rate"))
    }

    class Spoken(val line: TutorLine, val bits: List<ChineseBit>, val samples: FloatArray, val sampleRate: Int, val messages: List<ChatMsg>,
                 val replaced: String = "")  // id of an earlier greeting this one replaces

    private fun spoken(r: JSONObject) =
        Spoken(line(r), bits(r), decodePcm16(r.getString("audio_pcm16")), r.getInt("sample_rate"), messages(r), r.optString("replaced"))

    /** The saved chat (last 200 messages). */
    fun chat(): List<ChatMsg> = messages(request("GET", "/v1/chat", null, 10_000))

    fun translate(text: String): String =
        request("POST", "/v1/translate", JSONObject().put("text", text), 90_000).optString("translation")

    /** Save any Chinese from the chat as a deck card. Returns false if it was already there. */
    fun addCard(text: String): Boolean =
        request("POST", "/v1/deck/add", JSONObject().put("text", text), 90_000).optBoolean("added")

    private fun messages(r: JSONObject): List<ChatMsg> {
        val a = r.optJSONArray("messages") ?: return emptyList()
        return (0 until a.length()).map { a.getJSONObject(it) }.map { o ->
            ChatMsg(
                id = o.getString("id"), who = o.optString("who"), text = o.optString("text"),
                verdict = o.optString("verdict"), phrase = Phrase.from(o.optJSONObject("phrase")),
                focus = o.optString("focus"), hidden = o.optBoolean("hidden"), reviewLeft = o.optInt("review_left"),
                newCard = o.optBoolean("new_card"),
                words = o.optJSONArray("words")?.let { w -> (0 until w.length()).map { w.getJSONObject(it) }.map { ChineseBit(it.getString("zh"), it.optString("pinyin")) } } ?: emptyList(),
                attempt = o.optBoolean("attempt"), check = checks(o.optJSONArray("check")), typed = o.optBoolean("typed"),
            )
        }
    }

    private fun checks(arr: JSONArray?): List<SyllableCheck> {
        if (arr == null) return emptyList()
        return (0 until arr.length()).map { i ->
            arr.getJSONObject(i).let { o ->
                SyllableCheck(
                    o.getString("zh"), o.optString("pinyin"), o.optString("level"),
                    tone = o.optInt("tone"),
                    toneOk = if (o.has("tone_ok") && !o.isNull("tone_ok")) o.getBoolean("tone_ok") else null,
                    toneChanged = o.optBoolean("tone_changed"),
                    shape = o.optJSONArray("shape")?.let { a -> (0 until a.length()).map { a.getInt(it) } } ?: emptyList(),
                    curve = o.optJSONArray("curve")?.let { a -> (0 until a.length()).map { a.getDouble(it).toFloat() } } ?: emptyList(),
                )
            }
        }
    }

    private fun line(r: JSONObject) = TutorLine(
        r.getString("say"), Phrase.from(r.optJSONObject("phrase")), r.optString("focus"), r.optString("verdict"),
        hidden = r.optBoolean("hidden"), reviewLeft = r.optInt("review_left"),
    )

    private fun cards(r: JSONObject): List<Card> {
        val a = r.getJSONArray("deck")
        return (0 until a.length()).map { a.getJSONObject(it) }.mapNotNull { c ->
            Phrase.from(c)?.let { Card(c.getString("id"), it, c.optDouble("best"), c.optInt("tries")) }
        }
    }

    private fun bits(r: JSONObject): List<ChineseBit> {
        val arr = r.optJSONArray("bits") ?: return emptyList()
        return (0 until arr.length()).map { arr.getJSONObject(it).let { b -> ChineseBit(b.getString("zh"), b.optString("pinyin")) } }
    }

    private fun request(method: String, path: String, body: JSONObject?, timeoutMs: Int): JSONObject {
        val conn = URL(url + path).openConnection() as HttpURLConnection
        try {
            conn.requestMethod = method
            conn.connectTimeout = minOf(timeoutMs, 3_000)
            conn.readTimeout = timeoutMs
            conn.setRequestProperty("Authorization", "Bearer $token")
            if (body != null) {
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/json")
                conn.outputStream.use { it.write(body.toString().toByteArray()) }
            }
            val code = conn.responseCode
            val text = (if (code in 200..299) conn.inputStream else conn.errorStream)?.bufferedReader()?.use { it.readText() } ?: ""
            check(code in 200..299) { "PC server error $code: $text" }
            return JSONObject(text)
        } finally {
            conn.disconnect()
        }
    }

    companion object {
        private const val TAG = "LaoshiRemote"

        fun encodePcm16(samples: FloatArray): String {
            val buf = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            samples.forEach { buf.putShort((it.coerceIn(-1f, 1f) * 32767).toInt().toShort()) }
            return Base64.encodeToString(buf.array(), Base64.NO_WRAP)
        }

        fun decodePcm16(b64: String): FloatArray {
            val buf = ByteBuffer.wrap(Base64.decode(b64, Base64.DEFAULT)).order(ByteOrder.LITTLE_ENDIAN)
            return FloatArray(buf.remaining() / 2) { buf.short / 32768f }
        }
    }
}
