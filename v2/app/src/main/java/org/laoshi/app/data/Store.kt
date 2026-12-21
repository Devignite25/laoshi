package org.laoshi.app.data

import android.content.Context
import android.util.Log
import java.io.File
import org.json.JSONArray
import org.json.JSONObject

/** One chat bubble. */
data class ChatMsg(val id: Long, val fromUser: Boolean, val text: String)

/** A saved phrase in My Deck. */
data class Card(val zh: String, val pinyin: String, val en: String, val added: Long)

/**
 * The chat and the deck, kept as small JSON files in the app's private storage. Never leaves the phone.
 * Safety: every save goes to a temp file first and keeps the previous version as ".bak"; a file that can't be read
 * is set aside (".bad-<time>") and the backup is used, so a damaged file never silently becomes an empty deck.
 */
class Store(ctx: Context) {
  private val chatFile = File(ctx.filesDir, "chat.json")
  private val deckFile = File(ctx.filesDir, "deck.json")

  /** The chat keeps its newest messages only; the deck is never trimmed. */
  private val maxChat = 400

  fun loadChat(): List<ChatMsg> = read(chatFile) { o -> ChatMsg(o.getLong("id"), o.getBoolean("me"), o.getString("t")) }

  fun saveChat(msgs: List<ChatMsg>) = write(chatFile, msgs.filter { it.text.isNotBlank() }.takeLast(maxChat).map {
    JSONObject().put("id", it.id).put("me", it.fromUser).put("t", it.text)
  })

  fun loadDeck(): List<Card> = read(deckFile) { o ->
    Card(o.getString("zh"), o.optString("py"), o.optString("en"), o.optLong("added"))
  }

  fun saveDeck(cards: List<Card>) = write(deckFile, cards.map {
    JSONObject().put("zh", it.zh).put("py", it.pinyin).put("en", it.en).put("added", it.added)
  })

  private fun <T> parse(f: File, parse: (JSONObject) -> T): List<T> =
    JSONArray(f.readText()).let { a -> (0 until a.length()).map { parse(a.getJSONObject(it)) } }

  @Synchronized
  private fun <T> read(f: File, parse: (JSONObject) -> T): List<T> {
    if (!f.exists()) return emptyList()
    return try {
      parse(f, parse)
    } catch (e: Exception) {
      Log.e("Store", "${f.name} unreadable, setting it aside", e)
      f.renameTo(File(f.path + ".bad-" + System.currentTimeMillis()))
      val bak = File(f.path + ".bak")
      try {
        parse(bak, parse).also { bak.copyTo(f, overwrite = true) }
      } catch (e2: Exception) {
        emptyList()
      }
    }
  }

  @Synchronized
  private fun write(f: File, items: List<JSONObject>) {
    try {
      val tmp = File(f.path + ".tmp")
      tmp.writeText(JSONArray(items).toString())
      if (f.exists()) f.copyTo(File(f.path + ".bak"), overwrite = true)
      if (!tmp.renameTo(f)) {
        tmp.copyTo(f, overwrite = true)
        tmp.delete()
      }
    } catch (e: Exception) {
      Log.e("Store", "couldn't save ${f.name}", e)
    }
  }
}
