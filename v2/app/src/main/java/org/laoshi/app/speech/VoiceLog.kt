package org.laoshi.app.speech

import android.util.Log
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * The last few hundred mic / voice / hands-free events, kept in memory only, so a problem can be copied from
 * Settings → Voice log and sent to whoever fixes the app. Holds what was heard, so it's never saved or sent by itself.
 */
object VoiceLog {
  private val lines = ArrayDeque<String>()
  private val time = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)

  @Synchronized
  fun add(msg: String) {
    Log.i("Voice", msg)
    lines.addLast("${time.format(Date())} $msg")
    while (lines.size > 300) lines.removeFirst()
  }

  @Synchronized
  fun text(): String = lines.joinToString("\n")
}
