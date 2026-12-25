package org.laoshi.app.speech

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import kotlin.coroutines.coroutineContext
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/**
 * The app's one microphone: every turn in the chat, hands-free and every practice try records through here,
 * 16 kHz mono, and nothing leaves the phone.
 *
 * It decides for itself when you've started and finished talking, with a small speech detector (Silero VAD,
 * MIT) rather than the phone's recognizer, so the rules suit a learner: time to think before you start,
 * pauses mid-sentence allowed, and a tap always ends the turn with what was said so far.
 */
class Mic(private val ctx: Context) {
  @Volatile private var finishNow = false
  private val busy = Mutex() // one recording at a time: a new turn waits for the last one to let go of the mic
  private var vad: Vad? = null
  private var vadFailed = false

  /** Ends the turn now and keeps what was recorded (a tap on the mic while it's listening). */
  fun finish() {
    finishNow = true
  }

  private fun vad(): Vad? {
    if (vad != null || vadFailed) return vad
    return runCatching {
      Vad(
        ctx.assets,
        VadModelConfig(
          sileroVadModelConfig = SileroVadModelConfig(
            model = "ears/silero_vad.onnx",
            threshold = 0.5f,
            minSilenceDuration = 0.25f,
            minSpeechDuration = 0.15f,
            windowSize = WINDOW,
            maxSpeechDuration = 30f,
          ),
          sampleRate = RATE,
          numThreads = 1,
          provider = "cpu",
        ),
      )
    }.onFailure {
      vadFailed = true
      VoiceLog.add("mic: speech detector didn't load (${it.message}); going by loudness instead")
    }.getOrNull().also { vad = it }
  }

  /**
   * Records one turn. Returns the speech (with a little lead-in), or null if nobody spoke.
   *
   * [waitSeconds]: how long to wait for the first word. [endSilence]: quiet after speech that ends the turn.
   * [onLevel]: 0..1 loudness for the screen. [onSoFar]: about once a second while you talk, the audio so far
   * (for live text).
   */
  @SuppressLint("MissingPermission") // every caller goes through the screen's microphone-permission check
  suspend fun record(
    maxSeconds: Float = 30f,
    waitSeconds: Float = 8f,
    endSilence: Float = 1.4f,
    onLevel: (Float) -> Unit = {},
    onSoFar: (FloatArray) -> Unit = {},
  ): FloatArray? = busy.withLock { withContext(Dispatchers.IO) {
    finishNow = false
    val minBuf = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    val rec = AudioRecord(
      MediaRecorder.AudioSource.VOICE_RECOGNITION, RATE, AudioFormat.CHANNEL_IN_MONO,
      AudioFormat.ENCODING_PCM_16BIT, max(minBuf, RATE * 2), // a 1 s buffer: a slow moment never drops audio
    )
    if (rec.state != AudioRecord.STATE_INITIALIZED) {
      rec.release()
      error("The microphone is busy or not allowed")
    }
    val detector = vad()
    detector?.reset()
    var audio = FloatArray(RATE * 10)
    var n = 0
    val buf = ShortArray(WINDOW)
    val chunk = FloatArray(WINDOW)
    var noise = 0f
    var windows = 0
    var loudRun = 0
    var start = -1 // where speech began (sample index)
    var lastSpeech = -1 // end of the last window that held speech
    var lastSoFar = 0
    var peak = 0f
    val how = if (detector != null) "speech detector" else "loudness"
    try {
      rec.startRecording()
      if (rec.recordingState != AudioRecord.RECORDSTATE_RECORDING) error("The microphone didn't start (another app may be using it)")
      VoiceLog.add("mic: listening ($how; wait ${waitSeconds}s, ends after ${endSilence}s quiet)")
      while (coroutineContext.isActive && !finishNow && n < RATE * maxSeconds) {
        var got = 0
        while (got < WINDOW) {
          val r = rec.read(buf, got, WINDOW - got)
          if (r <= 0) error("The microphone stopped (code $r)")
          got += r
        }
        if (n + WINDOW > audio.size) audio = audio.copyOf(audio.size * 2)
        var sum = 0.0
        for (k in 0 until WINDOW) {
          val f = buf[k] / 32768f
          chunk[k] = f
          audio[n + k] = f
          sum += f * f
        }
        n += WINDOW
        val rms = sqrt(sum / WINDOW).toFloat()
        if (rms > peak) peak = rms
        onLevel((rms * 12).coerceAtMost(1f))
        windows++

        val speechNow = if (detector != null) {
          detector.acceptWaveform(chunk)
          val s = detector.isSpeechDetected()
          while (!detector.empty()) detector.pop() // we keep our own copy of the audio
          s
        } else {
          // Fallback: louder than the room's own noise (measured in the first ~200 ms) for ~100 ms.
          if (windows <= 6) {
            noise = if (windows == 1) rms else noise * 0.7f + rms * 0.3f
            false
          } else {
            loudRun = if (rms > max(noise * 3f, 0.012f)) loudRun + 1 else 0
            loudRun >= 3
          }
        }
        if (speechNow) {
          if (start < 0) {
            start = max(0, n - LEAD_IN)
            VoiceLog.add("mic: you started talking at %.1fs".format(n / RATE.toFloat()))
          }
          lastSpeech = n
        }
        if (start < 0 && n > RATE * waitSeconds) break // nobody spoke
        if (start >= 0 && n - lastSpeech > RATE * endSilence) break // finished talking
        if (start >= 0 && n - lastSoFar > RATE) {
          lastSoFar = n
          onSoFar(audio.copyOfRange(start, n))
        }
      }
    } finally {
      runCatching { rec.stop() }
      rec.release()
      onLevel(0f)
    }
    val tapped = finishNow
    VoiceLog.add(
      "mic: turn over after %.1fs (%s), loudest %.3f, speech %s".format(
        n / RATE.toFloat(), if (tapped) "tapped" else if (start < 0) "nobody spoke" else "quiet",
        peak, if (start < 0) "none" else "%.1f–%.1fs".format(start / RATE.toFloat(), lastSpeech / RATE.toFloat()),
      )
    )
    when {
      // A tap with nothing detected: the speech may have been too quiet for the detector, so let the
      // transcriber decide from everything recorded.
      start < 0 && tapped && n > RATE / 2 -> audio.copyOf(n)
      start < 0 -> null
      else -> {
        val end = min(n, lastSpeech + TAIL)
        if (end - start < RATE * 3 / 10) null else audio.copyOfRange(start, end)
      }
    }
  } }

  fun close() {
    vad?.release()
    vad = null
  }

  companion object {
    const val RATE = 16000
    private const val WINDOW = 512 // 32 ms, what the speech detector works in
    private const val LEAD_IN = RATE * 4 / 10 // keep 0.4 s before the detector fired: it fires a little late
    private const val TAIL = RATE * 3 / 10

    /** Plays a recording back ("hear yourself"). */
    fun play(audio: FloatArray) {
      val pcm = ShortArray(audio.size) { (audio[it].coerceIn(-1f, 1f) * 32767).toInt().toShort() }
      val track = AudioTrack.Builder()
        .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
        .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
        .setBufferSizeInBytes(pcm.size * 2)
        .setTransferMode(AudioTrack.MODE_STATIC)
        .build()
      track.write(pcm, 0, pcm.size)
      track.setNotificationMarkerPosition(pcm.size)
      track.setPlaybackPositionUpdateListener(object : AudioTrack.OnPlaybackPositionUpdateListener {
        override fun onMarkerReached(t: AudioTrack) = t.release()
        override fun onPeriodicNotification(t: AudioTrack) {}
      })
      track.play()
    }
  }
}
