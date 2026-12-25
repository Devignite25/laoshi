package org.laoshi.app.speech

import android.content.Context
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import java.io.File
import org.laoshi.app.models.ModelFiles

/**
 * Laoshi's ears: SenseVoice Small (int8, FunASR) through sherpa-onnx turns a recording into text on the phone.
 * It hears Mandarin and English in the same sentence ("how do I say 你好"), so there's no language switch.
 *
 * Like any speech-to-text it writes what you most likely *meant*, which is right for chatting and why the tone
 * judge, not this, grades pronunciation.
 */
class Ears(private val ctx: Context) {
  private var rec: OfflineRecognizer? = null

  fun installed() = ModelFiles.isReady(ctx, ModelFiles.EARS)

  /** Loads the model now (about 2 s the first time) so the first turn doesn't wait for it. */
  @Synchronized
  fun warm() {
    recognizer()
  }

  @Synchronized
  private fun recognizer(): OfflineRecognizer = rec ?: run {
    val t0 = System.currentTimeMillis()
    // The word list ships in the app; the recognizer wants it as a file.
    val tokens = File(ctx.filesDir, "ears-tokens.txt")
    ctx.assets.open("ears/tokens.txt").use { input -> tokens.outputStream().use { input.copyTo(it) } }
    OfflineRecognizer(
      config = OfflineRecognizerConfig(
        featConfig = FeatureConfig(sampleRate = Mic.RATE, featureDim = 80),
        modelConfig = OfflineModelConfig(
          senseVoice = OfflineSenseVoiceModelConfig(
            model = ModelFiles.file(ctx, ModelFiles.EARS).path,
            language = "auto",
            useInverseTextNormalization = true, // numbers and punctuation written normally
          ),
          tokens = tokens.path,
          numThreads = 4,
          provider = "cpu",
        ),
      ),
    ).also {
      rec = it
      VoiceLog.add("ears: loaded in %.1fs".format((System.currentTimeMillis() - t0) / 1000.0))
    }
  }

  /** What was said in [audio] (16 kHz mono), or "" if nothing could be made out. One at a time. */
  @Synchronized
  fun transcribe(audio: FloatArray): String {
    val r = recognizer()
    val t0 = System.currentTimeMillis()
    val s = r.createStream()
    return try {
      s.acceptWaveform(audio, Mic.RATE)
      r.decode(s)
      val res = r.getResult(s)
      res.text.trim().also {
        VoiceLog.add(
          "ears: %.1fs of audio in %.2fs, %s: \"%s\"".format(
            audio.size / Mic.RATE.toFloat(), (System.currentTimeMillis() - t0) / 1000.0, res.lang, it,
          )
        )
      }
    } finally {
      s.release()
    }
  }

  /** Frees the model's memory; it reloads in a couple of seconds next time. */
  @Synchronized
  fun close() {
    rec?.release()
    rec = null
  }
}
