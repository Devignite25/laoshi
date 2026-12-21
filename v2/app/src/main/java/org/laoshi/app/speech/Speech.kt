package org.laoshi.app.speech

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.ModelDownloadListener
import android.speech.RecognitionListener
import android.speech.RecognitionSupport
import android.speech.RecognitionSupportCallback
import android.util.Log
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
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

/**
 * The phone's own speech recognizer, asked to run on the device. It understands what you meant, which is
 * right for chatting, and why pronunciation is judged by the tone model instead.
 */
class Listener(private val ctx: Context) {
  private var rec: SpeechRecognizer? = null

  /** True between startListening and its result; callbacks outside that (after we cancel) are ignored. */
  private var active = false

  /** Retries after the recognizer says "busy"/"client" right after a previous session (it needs a moment). */
  private var retries = 0
  private var starting = false
  private var startingSince = 0L
  private val main = android.os.Handler(android.os.Looper.getMainLooper())

  /** Languages already confirmed installed, so the pack check runs once, not before every tap. */
  private val installedLangs = mutableSetOf<String>()

  val onDeviceAvailable: Boolean
    get() = SpeechRecognizer.isOnDeviceRecognitionAvailable(ctx)

  private fun intentFor(chinese: Boolean) = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
    putExtra(RecognizerIntent.EXTRA_LANGUAGE, if (chinese) "cmn-Hans-CN" else "en-US")
    putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
    putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
    // Ask for a short end-of-speech pause too (engines may ignore it; watchForEnd is the real guard).
    putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 1500L)
    putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 1200L)
  }

  /**
   * Checks that the on-device pack for this language is installed; if not, asks the phone to download it
   * (Android shows its own prompt) and reports that instead of listening. Speech never goes to a server.
   */
  fun start(chinese: Boolean, onPartial: (String) -> Unit, onResult: (String) -> Unit, onError: (String) -> Unit) {
    VoiceLog.add("mic: start ${if (chinese) "Mandarin" else "English"} (starting=$starting active=$active)")
    if (starting && System.currentTimeMillis() - startingSince < 3000) return // a start is on its way (pack check): don't open a second
    starting = false
    if (active) stop() // cancelling an idle recognizer right before starting makes it answer "busy"
    retries = 0
    if (!onDeviceAvailable) {
      onError("This phone has no on-device speech recognition")
      return
    }
    val lang = if (chinese) "zh-CN" else "en-US"
    val name = if (chinese) "Mandarin" else "English"
    // One recognizer for both the check and the listening: destroying a second one drops the shared
    // connection to the speech service (error 11, "server disconnected").
    val checker = rec ?: SpeechRecognizer.createOnDeviceSpeechRecognizer(ctx).also { rec = it }
    // The pack check needs Android 13; on 12, or once a language is known to be installed, just listen.
    if (lang in installedLangs || android.os.Build.VERSION.SDK_INT < 33) {
      listen(checker, chinese, onPartial, onResult, onError)
      return
    }
    starting = true
    startingSince = System.currentTimeMillis()
    // If the phone never answers the check, listen anyway after 3 s (a stuck check used to block the mic for good).
    var answered = false
    main.postDelayed({
      if (!answered && starting) {
        VoiceLog.add("mic: language check didn't answer in 3 s, listening anyway")
        starting = false
        answered = true
        listen(checker, chinese, onPartial, onResult, onError)
      }
    }, 3000)
    checker.checkRecognitionSupport(intentFor(chinese), ctx.mainExecutor, object : RecognitionSupportCallback {
      override fun onSupportResult(support: RecognitionSupport) {
        if (answered) return
        answered = true
        starting = false
        val installed = support.installedOnDeviceLanguages.any { matches(it, lang) }
        VoiceLog.add("mic: installed=${support.installedOnDeviceLanguages} pending=${support.pendingOnDeviceLanguages}")
        Log.i("Listener", "installed=${support.installedOnDeviceLanguages} pending=${support.pendingOnDeviceLanguages} supported=${support.supportedOnDeviceLanguages}")
        when {
          installed -> {
            installedLangs.add(lang)
            listen(checker, chinese, onPartial, onResult, onError)
          }
          support.pendingOnDeviceLanguages.any { matches(it, lang) } -> {
            stop()
            onError("The $name speech pack is still downloading. Try again in a minute.")
          }
          support.supportedOnDeviceLanguages.any { matches(it, lang) } -> {
            onError("Downloading the $name speech pack to your phone…")
            checker.triggerModelDownload(intentFor(chinese), ctx.mainExecutor, object : ModelDownloadListener {
              override fun onProgress(completedPercent: Int) {
                onError("Downloading the $name speech pack… $completedPercent%")
              }

              override fun onSuccess() {
                stop()
                onError("$name speech pack installed. Tap the mic again.")
              }

              override fun onScheduled() {
                stop()
                onError("Your phone will download the $name speech pack soon (it may wait for Wi-Fi).")
              }

              override fun onError(error: Int) {
                stop()
                Log.w("Listener", "model download error $error")
                onError("Couldn't download the $name speech pack (error $error)")
              }
            })
          }
          else -> {
            stop()
            onError("Your phone can't recognise $name offline yet")
          }
        }
      }

      override fun onError(error: Int) {
        if (answered) return
        answered = true
        starting = false
        VoiceLog.add("mic: language check error $error, listening anyway")
        listen(checker, chinese, onPartial, onResult, onError) // can't check: just try
      }
    })
  }

  private fun matches(have: String, want: String): Boolean {
    val h = have.lowercase().replace('_', '-')
    val w = want.lowercase()
    return h == w || (w == "zh-cn" && (h == "cmn-hans-cn" || h == "zh" || h == "zh-hans-cn" || h == "cmn-hans")) ||
      (w == "en-us" && h == "en")
  }

  /**
   * Our own end-of-turn: the offline recognizer waits for real silence, which background noise can prevent
   * (seen: still listening 19 s after the learner stopped). Once words have come in and stop changing for
   * [quietMs], or the turn passes [maxMs], we ask it to finish, which delivers the result.
   */
  private val quietMs = 1500L
  private val maxMs = 20_000L
  private var lastText = ""
  /** Loudest mic level this turn (dB as the recognizer reports it, about -2 silent to 10 loud): tells "heard nothing" from "mic dead". */
  private var peakRms = -100f
  private var lastChange = 0L
  private var startedAt = 0L
  private var endpoint: Runnable? = null

  private fun watchForEnd(r: SpeechRecognizer) {
    endpoint?.let { main.removeCallbacks(it) }
    val check = object : Runnable {
      override fun run() {
        if (!active) return
        val now = System.currentTimeMillis()
        val quiet = lastText.isNotBlank() && now - lastChange > quietMs
        if (quiet || now - startedAt > maxMs) {
          VoiceLog.add("mic: ending the turn ourselves (${if (quiet) "quiet" else "too long"})")
          Log.i("Listener", "ending the turn ourselves (${if (quiet) "quiet" else "too long"}): \"$lastText\"")
          r.stopListening()
          return
        }
        main.postDelayed(this, 250)
      }
    }
    endpoint = check
    main.postDelayed(check, 250)
  }

  /** Ends listening now and delivers what was heard so far (a tap on the mic while listening). */
  fun finish() {
    VoiceLog.add("mic: finish tapped (active=$active, so far \"$lastText\")")
    if (active) rec?.stopListening()
  }

  private fun listen(r: SpeechRecognizer, chinese: Boolean, onPartial: (String) -> Unit, onResult: (String) -> Unit, onError: (String) -> Unit) {
    lastText = ""
    peakRms = -100f
    lastChange = System.currentTimeMillis()
    startedAt = lastChange
    r.setRecognitionListener(object : RecognitionListener {
      override fun onResults(results: Bundle) {
        if (!active) return
        active = false
        val text = results.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()
        // The offline recognizer's final answer is sometimes shorter than what it showed live (whole words
        // dropped): keep the live text then, since that's what the learner saw and checked.
        val chosen = if (words(lastText) > words(text)) lastText else text
        VoiceLog.add("mic: final \"$text\", live \"$lastText\" → using \"$chosen\" (loudest ${"%.1f".format(peakRms)} dB)")
        onResult(chosen)
      }

      override fun onPartialResults(partial: Bundle) {
        if (!active) return
        val text = partial.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull() ?: return
        if (text != lastText) {
          if (lastText.isEmpty()) VoiceLog.add("mic: first words")
          lastText = text
          lastChange = System.currentTimeMillis()
        }
        onPartial(text)
      }

      override fun onError(error: Int) {
        Log.w("Listener", "recognition error $error (chinese=$chinese, active=$active)")
        VoiceLog.add("mic: error $error (active=$active, retries=$retries, loudest ${"%.1f".format(peakRms)} dB, so far \"$lastText\")")
        if (error == SpeechRecognizer.ERROR_SERVER_DISCONNECTED) {
          // The speech service went away: make a fresh recognizer next time.
          rec?.destroy()
          rec = null
        }
        // Anything after we stopped listening (e.g. error 5 from our own cancel) is not news for the user.
        if (!active) return
        // Right after a previous session the recognizer can answer "busy" or "client": give it a moment and retry.
        if ((error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY || error == SpeechRecognizer.ERROR_CLIENT) && retries < 3) {
          retries++
          main.postDelayed({
            if (active) {
              startedAt = System.currentTimeMillis()
              r.startListening(intentFor(chinese))
            }
          }, 400L * retries)
          return
        }
        active = false
        onError(
          when (error) {
            SpeechRecognizer.ERROR_NO_MATCH, SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "Didn't catch that"
            SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, SpeechRecognizer.ERROR_LANGUAGE_NOT_SUPPORTED ->
              "This language isn't installed for on-device recognition"
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "Microphone permission needed"
            else -> "Speech recognition error ($error)"
          }
        )
      }

      override fun onReadyForSpeech(params: Bundle?) = VoiceLog.add("mic: ready")
      override fun onBeginningOfSpeech() = VoiceLog.add("mic: speech began")
      override fun onRmsChanged(rmsdB: Float) { if (rmsdB > peakRms) peakRms = rmsdB }
      override fun onBufferReceived(buffer: ByteArray?) {}
      override fun onEndOfSpeech() = VoiceLog.add("mic: speech ended")
      override fun onEvent(eventType: Int, params: Bundle?) {}
    })
    active = true
    r.startListening(intentFor(chinese))
    watchForEnd(r)
  }

  private fun words(t: String): Int =
    if (Regex("[\\u4e00-\\u9fff]").containsMatchIn(t)) t.count { it in '\u4e00'..'\u9fff' } else t.split(Regex("\\s+")).count { it.isNotBlank() }

  /** Stops listening; keeps the recognizer (and its connection) for the next turn. */
  fun stop() {
    if (active) VoiceLog.add("mic: stop")
    active = false
    rec?.cancel()
  }

  fun shutdown() {
    rec?.destroy()
    rec = null
  }
}
