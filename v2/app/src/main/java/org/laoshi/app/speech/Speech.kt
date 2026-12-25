package org.laoshi.app.speech

import android.content.Context
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import java.util.Locale

private val HAN = Regex("[\\u4e00-\\u9fff]")

/**
 * The phone's own text-to-speech. Speaks Chinese runs with the Mandarin voice and everything else with
 * the English voice, so a mixed reply like "你好 means hello" sounds right.
 */
class Speaker(ctx: Context) {
  private var ready = false
  private val tts = TextToSpeech(ctx.applicationContext) { ready = it == TextToSpeech.SUCCESS }
  var rate = 0.9f

  /** Told true when speech starts and false when the last piece ends (drives the avatar's mouth). */
  var onTalking: (Boolean) -> Unit = {}
  @Volatile private var lastId = ""

  init {
    // Only the current speech's last piece ends the talking: a stopped *earlier* speech (cut off by a new one)
    // must not, or hands-free would start listening over her new sentence.
    tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
      override fun onStart(id: String) {
        if (id.startsWith(gen)) {
          VoiceLog.add("voice: started $id")
          onTalking(true)
        }
      }

      override fun onDone(id: String) {
        if (id == lastId) {
          VoiceLog.add("voice: finished $id")
          onTalking(false)
        }
      }

      @Deprecated("Deprecated in Java")
      override fun onError(id: String) {
        VoiceLog.add("voice: error on $id (last=$lastId)")
        if (id == lastId) onTalking(false) // a middle piece failing must not end the talking (hands-free would cut in)
      }

      override fun onStop(id: String, interrupted: Boolean) {}
    })
  }

  /** Prefix of the current speech's utterance ids. */
  @Volatile private var gen = "g0-"

  fun hasChinese(): Boolean = ready && tts.isLanguageAvailable(Locale.SIMPLIFIED_CHINESE) >= TextToSpeech.LANG_AVAILABLE

  fun speak(text: String, speed: Float = rate) {
    if (!ready) {
      VoiceLog.add("voice: not ready, can't speak")
      return
    }
    val parts = splitByScript(org.laoshi.app.text.Chinese.speakable(text))
    if (parts.isEmpty()) return
    gen = "g${System.nanoTime()}-" // set before stopping, so the old speech's callbacks are ignored
    lastId = gen + parts.lastIndex
    VoiceLog.add("voice: speak ${parts.size} piece(s), ${text.length} chars")
    tts.stop()
    tts.setSpeechRate(speed)
    parts.forEachIndexed { i, (chunk, chinese) ->
      tts.language = if (chinese) Locale.SIMPLIFIED_CHINESE else Locale.US
      tts.speak(chunk, if (i == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD, null, gen + i)
    }
  }

  fun stop() {
    val wasTalking = lastId.isNotEmpty() && tts.isSpeaking
    gen = "g${System.nanoTime()}-"
    lastId = ""
    tts.stop()
    VoiceLog.add("voice: stop (was talking: $wasTalking)")
    if (wasTalking) onTalking(false)
  }

  fun shutdown() = tts.shutdown()

  companion object {
    /** Splits text into runs of Chinese and non-Chinese (markdown marks dropped). */
    fun splitByScript(text: String): List<Pair<String, Boolean>> {
      val clean = text.replace(Regex("[*_#`]"), "")
      val out = mutableListOf<Pair<String, Boolean>>()
      val sb = StringBuilder()
      var cur: Boolean? = null
      for (ch in clean) {
        val isHan = HAN.matches(ch.toString()) || (cur == true && ch in "，。？！、：；“”")
        // Digits and punctuation join whichever run they're in: "3块钱" is read in Chinese (sān kuài qián).
        if (ch.isWhitespace() || ch.isDigit() || ch in ",.!?;:()[]\"'-%") {
          sb.append(ch)
          continue
        }
        if (cur != null && isHan != cur) {
          // Trailing digits right before a Chinese character belong to the Chinese ("only 3块").
          val tail = if (isHan) sb.takeLastWhile { it.isDigit() || it == '.' } else ""
          sb.setLength(sb.length - tail.length)
          sb.toString().trim().takeIf { it.isNotEmpty() }?.let { out.add(it to cur!!) }
          sb.clear()
          sb.append(tail)
        }
        cur = isHan
        sb.append(ch)
      }
      sb.toString().trim().takeIf { it.isNotEmpty() && cur != null }?.let { out.add(it to cur!!) }
      return out
    }
  }
}
