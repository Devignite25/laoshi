package org.laoshi.app.judge

import android.icu.text.BreakIterator
import android.icu.util.ULocale
import com.github.houbb.pinyin.constant.enums.PinyinStyleEnum
import com.github.houbb.pinyin.util.PinyinHelper

/** One character to say, and the syllable expected for it, e.g. 你 → "ni2" (before 好). */
data class Target(val zh: String, val sound: String, val tone: Int) {
  val numbered get() = "$sound$tone"
}

/** What learners are expected to say: dictionary tones, then connected-speech tone changes (sandhi). */
object Tones {
  private val HAN = Regex("[\\u4e00-\\u9fff]")
  private val HAN_RUN = Regex("[\\u4e00-\\u9fff]+")

  /**
   * The syllables to say for the Chinese in [text]. The pinyin library already applies the 一 and 不 changes
   * (一个 yí gè, 不是 bú shì); here 3+3 → 2+3 is added word by word, as in the training labels (server/sandhi.py):
   * first inside each word, right to left, then between neighbouring words. Punctuation is a pause, so nothing
   * changes across it.
   */
  fun targets(text: String): List<Target> {
    val out = ArrayList<Target>()
    for (run in HAN_RUN.findAll(text)) {
      val clause = run.value
      val sylls = numbered(clause)
      val tones = sylls.map { it.second }.toMutableList()
      val words = words(clause)
      for ((s, e) in words) for (i in e - 2 downTo s) if (tones[i] == 3 && tones[i + 1] == 3) tones[i] = 2
      for ((a, b) in words.zipWithNext()) if (tones[a.second - 1] == 3 && tones[b.first] == 3) tones[a.second - 1] = 2
      clause.forEachIndexed { i, c -> out.add(Target(c.toString(), sylls[i].first, tones[i])) }
    }
    return out
  }

  /** (sound, tone) per character; neutral tone is 5. */
  private fun numbered(clause: String): List<Pair<String, Int>> {
    val whole = runCatching { PinyinHelper.toPinyin(clause, PinyinStyleEnum.NUM_LAST).trim().split(Regex("\\s+")) }.getOrNull()
    val parts = if (whole != null && whole.size == clause.length) whole
    else clause.map { c -> runCatching { PinyinHelper.toPinyin(c.toString(), PinyinStyleEnum.NUM_LAST).trim() }.getOrDefault("") }
    return parts.map { p ->
      val m = Regex("([a-zü:v]+)([1-5])?").find(p.lowercase())
      Pair(spell(m?.groupValues?.get(1) ?: ""), m?.groupValues?.get(2)?.toIntOrNull() ?: 5)
    }
  }

  /** Word boundaries inside a clause, as (start, end) character ranges, from the phone's own dictionary (ICU). */
  private fun words(clause: String): List<Pair<Int, Int>> {
    val it = BreakIterator.getWordInstance(ULocale.SIMPLIFIED_CHINESE)
    it.setText(clause)
    val out = ArrayList<Pair<Int, Int>>()
    var s = it.first()
    var e = it.next()
    while (e != BreakIterator.DONE) {
      out.add(Pair(s, e))
      s = e
      e = it.next()
    }
    return out
  }

  /** One spelling for both sides: ü as v, and ju/qu/xu/yu written with u (as pinyin does). */
  fun spell(s: String): String = s.lowercase().replace("ü", "v").replace("u:", "v").replace(Regex("^([jqxy])v"), "$1u")

  private val MARKS = mapOf(
    'a' to "āáǎà", 'e' to "ēéěè", 'i' to "īíǐì", 'o' to "ōóǒò", 'u' to "ūúǔù", 'v' to "ǖǘǚǜ",
  )

  /** "hao3" style → "hǎo"; neutral tone has no mark. */
  fun marked(sound: String, tone: Int): String {
    val s = sound.replace("u:", "v")
    val at = when {
      'a' in s -> s.indexOf('a')
      'e' in s -> s.indexOf('e')
      "ou" in s -> s.indexOf('o')
      else -> s.indexOfLast { it in "iouv" }
    }
    val out = if (at < 0 || tone !in 1..4) s else s.substring(0, at) + MARKS.getValue(s[at])[tone - 1] + s.substring(at + 1)
    return out.replace('v', 'ü')
  }

  fun toneName(t: Int) = when (t) {
    1 -> "1st tone (high, flat)"
    2 -> "2nd tone (rising)"
    3 -> "3rd tone (low, dipping)"
    4 -> "4th tone (falling)"
    else -> "neutral tone (light, short)"
  }

  fun isHan(c: String) = HAN.containsMatchIn(c)
}
