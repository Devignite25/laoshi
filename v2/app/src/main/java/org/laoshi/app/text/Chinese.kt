package org.laoshi.app.text

import android.icu.text.BreakIterator
import android.icu.util.ULocale
import com.github.houbb.pinyin.util.PinyinHelper

/** A Chinese word and its pinyin. */
data class Word(val zh: String, val pinyin: String)

/** A phrase the tutor is teaching, tagged in her reply as «characters|pinyin|English». */
data class Phrase(val zh: String, val pinyin: String, val en: String)

object Chinese {
  private val HAN_RUN = Regex("[\\u4e00-\\u9fff]+")
  private val HAN = Regex("[\\u4e00-\\u9fff]")

  fun hasChinese(text: String) = HAN.containsMatchIn(text)

  /** Hanzi → pinyin with tone marks, word-aware (银行 → yín háng). Same library as v1 (houbb/pinyin, Apache-2.0). */
  fun pinyin(text: String): String = try {
    PinyinHelper.toPinyin(text).replace(Regex("\\s+([，。！？、,.!?])"), "$1").trim()
  } catch (e: Throwable) {
    ""
  }

  /** The distinct Chinese words in [text], split by the phone's own dictionary (ICU), each with pinyin. */
  fun words(text: String): List<Word> {
    val out = LinkedHashMap<String, Word>()
    for (run in HAN_RUN.findAll(text)) {
      val s = run.value
      val it = BreakIterator.getWordInstance(ULocale.SIMPLIFIED_CHINESE)
      it.setText(s)
      var start = it.first()
      var end = it.next()
      while (end != BreakIterator.DONE) {
        val w = s.substring(start, end)
        if (HAN.containsMatchIn(w) && w !in out) out[w] = Word(w, pinyin(w))
        start = end
        end = it.next()
      }
    }
    return out.values.toList()
  }

  private val TAG = Regex("«([^|«»]+)\\|([^|«»]*)\\|([^«»]*)»")
  private val PINYIN_IN_BRACKETS = Regex("[(（][^)）]*[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ][^)）]*[)）]")

  /** The phrases she tagged, in order, without repeats. Pinyin is ours if hers is missing. */
  fun phrases(text: String): List<Phrase> =
    TAG.findAll(text).map { m ->
      val zh = m.groupValues[1].trim()
      Phrase(zh, m.groupValues[2].trim().ifEmpty { pinyin(zh) }, m.groupValues[3].trim())
    }.filter { hasChinese(it.zh) }.distinctBy { it.zh }.toList()

  /**
   * The reply as the learner reads it: each tag becomes just its characters (the card shows the rest). While she
   * is still typing, a half-written tag at the end is hidden.
   */
  fun display(text: String): String {
    var t = TAG.replace(text) { it.groupValues[1].trim() }
    val open = t.lastIndexOf('«')
    if (open >= 0 && t.indexOf('»', open) < 0) t = t.substring(0, open)
    return t.replace("«", "").replace("»", "").trim()
  }

  /** What the voice should read: tags as their characters only, and no pinyin (the English voice mangles it). */
  fun speakable(text: String): String =
    PINYIN_IN_BRACKETS.replace(display(text), " ").replace(Regex("\\s+"), " ").trim()

  /** One pinyin syllable per character of [zh] when that lines up, else per-character readings. */
  fun syllables(zh: String, py: String): List<Pair<String, String>> {
    val chars = zh.filter { HAN.matches(it.toString()) }.map { it.toString() }
    val sylls = py.split(Regex("[\\s,，.。!！?？'’-]+")).filter { it.isNotBlank() }
    return if (sylls.size == chars.size) chars.zip(sylls) else chars.map { it to pinyin(it) }
  }

  /** The longest Chinese sentence in [text] (punctuation inside kept), e.g. the phrase she is teaching. */
  fun mainPhrase(text: String): String? =
    Regex("[\\u4e00-\\u9fff][\\u4e00-\\u9fff，、！？。,]*").findAll(text)
      .map { it.value.trimEnd('，', '、', '！', '？', '。', ',') }.maxByOrNull { it.length }
}
