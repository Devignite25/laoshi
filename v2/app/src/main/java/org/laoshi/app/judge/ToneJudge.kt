package org.laoshi.app.judge

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import kotlin.math.sqrt
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import org.laoshi.app.models.ModelFiles

enum class Verdict { RIGHT, TONE, MISSED }

/** How one character went: what was wanted, and what the judge heard there (null if nothing lined up). */
data class Mark(val target: Target, val heardSound: String?, val heardTone: Int?, val verdict: Verdict)

data class Judgement(val marks: List<Mark>, val heard: List<Pair<String, Int>>) {
  val right get() = marks.count { it.verdict == Verdict.RIGHT }
}

/**
 * Our own tone model (trained on native Mandarin + Common Voice speech, int8 ONNX, ~320 MB) as the pronunciation
 * judge. It writes down the syllables and tones it hears, with no idea what you meant to say, so it can't be
 * talked into hearing the right answer. Then each target character is lined up with what was heard.
 */
class ToneJudge(private val ctx: Context) {
  private val vocab: Map<Int, String> by lazy {
    val j = JSONObject(ctx.assets.open("tone/vocab.json").bufferedReader().readText())
    j.keys().asSequence().associate { j.getInt(it) to it }
  }
  private val blank by lazy { vocab.entries.first { it.value == "<pad>" }.key }
  private var session: OrtSession? = null

  fun installed() = ModelFiles.isReady(ctx, ModelFiles.TONE)

  @Synchronized
  private fun session(): OrtSession = session ?: OrtEnvironment.getEnvironment().createSession(
    ModelFiles.file(ctx, ModelFiles.TONE).path,
    OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }, // 4 was fastest on a mid-range phone
  ).also { session = it }

  /** Frees the model's memory (~600 MB); it reloads in about 2 s next time. */
  @Synchronized
  fun close() {
    session?.close()
    session = null
  }

  /** [audio]: 16 kHz mono samples. [text]: what the learner was asked to say. */
  suspend fun judge(audio: FloatArray, text: String): Judgement = withContext(Dispatchers.Default) {
    val heard = listen(audio)
    Judgement(mark(Tones.targets(text), heard), heard)
  }

  /** What the model hears, as (sound, tone) syllables. */
  private fun listen(audio: FloatArray): List<Pair<String, Int>> {
    // Same normalisation as training (Wav2Vec2FeatureExtractor): zero mean, unit variance over the clip.
    val mean = audio.average().toFloat()
    var v = 0.0
    for (x in audio) v += (x - mean).toDouble() * (x - mean)
    val sd = sqrt(v / audio.size + 1e-7).toFloat()
    val x = FloatArray(audio.size) { (audio[it] - mean) / sd }
    val env = OrtEnvironment.getEnvironment()
    val s = session()
    val ids = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, x.size.toLong())).use { input ->
      s.run(mapOf("audio" to input)).use { out ->
        @Suppress("UNCHECKED_CAST")
        val logits = (out[0].value as Array<Array<FloatArray>>)[0]
        logits.map { row -> row.indices.maxBy { row[it] } }
      }
    }
    // Greedy CTC: drop repeats and blanks.
    val tokens = ids.filterIndexed { i, id -> id != blank && (i == 0 || ids[i - 1] != id) }.mapNotNull { vocab[it] }
    return syllables(tokens)
  }

  /** Model tokens (initial, then final-with-tone) → syllables; as training/score.py. */
  private fun syllables(tokens: List<String>): List<Pair<String, Int>> {
    val out = ArrayList<Pair<String, Int>>()
    var initial = ""
    for (t in tokens) {
      val m = Regex("([a-z:]+?)([1-5])").matchEntire(t)
      if (m == null) {
        if (Regex("[a-z]+").matches(t)) initial = t
        continue
      }
      out.add(Pair(Tones.spell(initial + m.groupValues[1]), m.groupValues[2].toInt()))
      initial = ""
    }
    return out
  }

  /** Lines targets up with what was heard (edit distance on the sounds), then checks each tone. */
  private fun mark(want: List<Target>, heard: List<Pair<String, Int>>): List<Mark> {
    val n = heard.size
    val m = want.size
    val d = Array(n + 1) { IntArray(m + 1) }
    for (i in 0..n) d[i][0] = i
    for (j in 0..m) d[0][j] = j
    for (i in 1..n) for (j in 1..m) {
      val sub = if (heard[i - 1].first == want[j - 1].sound) 0 else 1
      d[i][j] = minOf(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + sub)
    }
    val pairOf = arrayOfNulls<Int>(m)
    var i = n
    var j = m
    while (i > 0 && j > 0) {
      val sub = if (heard[i - 1].first == want[j - 1].sound) 0 else 1
      when {
        d[i][j] == d[i - 1][j - 1] + sub -> { pairOf[j - 1] = i - 1; i--; j-- }
        d[i][j] == d[i - 1][j] + 1 -> i--
        else -> j--
      }
    }
    return want.mapIndexed { k, t ->
      val h = pairOf[k]?.let { heard[it] }
      val verdict = when {
        h == null || h.first != t.sound -> Verdict.MISSED
        h.second == t.tone -> Verdict.RIGHT
        t.tone == 5 -> Verdict.RIGHT // a neutral syllable is light; any tone said lightly is fine
        h.second == 5 && k > 0 && want[k - 1].zh == t.zh -> Verdict.RIGHT // 谢谢, 妈妈: second one often light
        else -> Verdict.TONE
      }
      Mark(t, h?.first, h?.second, verdict)
    }
  }
}
