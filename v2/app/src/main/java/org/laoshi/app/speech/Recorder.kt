package org.laoshi.app.speech

import android.annotation.SuppressLint
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import kotlin.coroutines.coroutineContext
import kotlin.math.max
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.withContext

/**
 * Records one try at a phrase, 16 kHz mono, for the tone judge. Ends by itself shortly after you stop talking
 * (or on [stop]); nothing leaves the phone.
 */
class Recorder {
  @Volatile private var stopNow = false

  fun stop() {
    stopNow = true
  }

  /** The recording with silence trimmed, or null if no speech was heard. [onLevel]: 0..1 loudness, for the UI. */
  @SuppressLint("MissingPermission") // the screen asks for the microphone before any try starts
  suspend fun record(maxSeconds: Float = 8f, onLevel: (Float) -> Unit = {}): FloatArray? = withContext(Dispatchers.IO) {
    stopNow = false
    val rate = 16000
    val frame = 320 // 20 ms
    val min = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, rate, AudioFormat.CHANNEL_IN_MONO,
      AudioFormat.ENCODING_PCM_16BIT, max(min, frame * 2 * 8))
    if (rec.state != AudioRecord.STATE_INITIALIZED) {
      rec.release()
      error("The microphone is busy")
    }
    val all = ArrayList<Float>(rate * 4)
    val buf = ShortArray(frame)
    var noise = 0f
    var frames = 0
    var loudRun = 0
    var quietRun = 0
    var start = -1 // sample where speech began
    var end = -1
    try {
      rec.startRecording()
      while (coroutineContext.isActive && !stopNow && all.size < rate * maxSeconds) {
        val got = rec.read(buf, 0, frame)
        if (got <= 0) continue
        var sum = 0.0
        for (k in 0 until got) {
          val f = buf[k] / 32768f
          all.add(f)
          sum += f * f
        }
        val rms = sqrt(sum / got).toFloat()
        frames++
        onLevel((rms * 12).coerceAtMost(1f))
        if (frames <= 10) { // first 200 ms: the room's own noise
          noise = if (frames == 1) rms else noise * 0.8f + rms * 0.2f
          continue
        }
        val loud = rms > max(noise * 3f, 0.012f)
        if (start < 0) {
          loudRun = if (loud) loudRun + 1 else 0
          if (loudRun >= 3) start = max(0, all.size - frame * 3 - rate * 3 / 10)
          else if (all.size > rate * 6) break // nothing said in 6 s
        } else {
          quietRun = if (loud) 0 else quietRun + 1
          if (quietRun >= 45) { // 0.9 s of quiet: done
            end = all.size - frame * 45 + rate / 5
            break
          }
        }
      }
    } finally {
      runCatching { rec.stop() }
      rec.release()
      onLevel(0f)
    }
    if (start < 0) return@withContext null
    val stopAt = if (end > start) end.coerceAtMost(all.size) else all.size
    if (stopAt - start < rate / 4) return@withContext null
    FloatArray(stopAt - start) { all[start + it] }
  }

  companion object {
    /** Plays a recording back ("hear yourself"). */
    fun play(audio: FloatArray) {
      val pcm = ShortArray(audio.size) { (audio[it].coerceIn(-1f, 1f) * 32767).toInt().toShort() }
      val track = AudioTrack.Builder()
        .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
        .setAudioFormat(AudioFormat.Builder().setSampleRate(16000).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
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
