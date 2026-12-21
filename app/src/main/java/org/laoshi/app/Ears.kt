package org.laoshi.app

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.audiofx.AcousticEchoCanceler
import android.media.AudioRecord
import android.media.MediaRecorder
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import java.io.File
import kotlin.concurrent.thread

/** Hold-to-talk microphone + SenseVoice recognition (Mandarin and English), all on the phone. */
class Ears(private val dir: File) {
    private val sampleRate = 16_000
    @Volatile private var recording = false
    private var buffer = FloatArray(0)
    private var recorder: Thread? = null

    private val recognizer: OfflineRecognizer by lazy {
        fun f(name: String) = File(dir, name).also { require(it.exists()) { "Speech model missing: $name" } }.absolutePath
        OfflineRecognizer(
            null,
            OfflineRecognizerConfig(
                featConfig = FeatureConfig(sampleRate = sampleRate, featureDim = 80, dither = 0f),
                modelConfig = OfflineModelConfig(
                    senseVoice = OfflineSenseVoiceModelConfig(
                        model = f("model.int8.onnx"),
                        language = "auto",
                        useInverseTextNormalization = true,
                    ),
                    tokens = f("tokens.txt"),
                    numThreads = 4,
                ),
            ),
        )
    }

    /** Loads the model ahead of time so the first answer isn't slow. */
    fun warmUp() { recognizer }

    @SuppressLint("MissingPermission")
    fun start() {
        if (recording) return
        recording = true
        recorder = thread(name = "laoshi-mic") {
            val minBuf = AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            val rec = AudioRecord(
                MediaRecorder.AudioSource.VOICE_COMMUNICATION, sampleRate,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, sampleRate),
            )
            val chunk = ShortArray(sampleRate / 10)
            val out = ArrayList<Float>(sampleRate * 10)
            // Echo cancellation so the mic doesn't pick up the tutor's own voice.
            val aec = if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(rec.audioSessionId)?.apply { enabled = true } else null
            try {
                rec.startRecording()
                while (recording && out.size < sampleRate * 30) {
                    val n = rec.read(chunk, 0, chunk.size)
                    for (i in 0 until maxOf(0, n)) out.add(chunk[i] / 32768f)
                }
            } finally {
                rec.stop()
                aec?.release()
                rec.release()
            }
            buffer = out.toFloatArray()
        }
    }

    @Volatile private var cancelled = false

    /** Stops a hands-free [listen] early; it then returns null. */
    fun cancelListen() { cancelled = true }

    /**
     * Hands-free: waits for the learner to speak and returns what they said once they pause (~0.9 s of quiet).
     * Loudness-based: it learns the room's noise level first and keeps adapting to it. Returns null if cancelled.
     */
    @SuppressLint("MissingPermission")
    fun listen(): FloatArray? {
        cancelled = false
        val minBuf = AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_COMMUNICATION, sampleRate,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, sampleRate),
        )
        val aec = if (AcousticEchoCanceler.isAvailable()) AcousticEchoCanceler.create(rec.audioSessionId)?.apply { enabled = true } else null
        val chunk = ShortArray(480)  // 30 ms
        val preRoll = ArrayDeque<FloatArray>()
        val out = ArrayList<Float>(sampleRate * 10)
        var floor = -1f
        var loud = 0
        var quiet = 0
        var speaking = false
        try {
            rec.startRecording()
            while (!cancelled) {
                val n = rec.read(chunk, 0, chunk.size)
                if (n <= 0) continue
                val f = FloatArray(n) { chunk[it] / 32768f }
                val rms = kotlin.math.sqrt(f.fold(0f) { acc, v -> acc + v * v } / n)
                if (floor < 0) floor = rms
                val threshold = maxOf(floor * 3.5f, 0.012f)
                if (!speaking) {
                    preRoll.addLast(f)
                    if (preRoll.size > 10) preRoll.removeFirst()  // keep 0.3 s before the voice starts
                    if (rms > threshold) loud++ else { loud = 0; floor = floor * 0.95f + rms * 0.05f }
                    if (loud >= 3) {
                        speaking = true
                        preRoll.forEach { c -> c.forEach { out.add(it) } }
                    }
                } else {
                    f.forEach { out.add(it) }
                    quiet = if (rms < threshold * 0.6f) quiet + 1 else 0
                    if (quiet >= 30 || out.size > sampleRate * 20) break
                }
            }
        } finally {
            rec.stop()
            aec?.release()
            rec.release()
        }
        if (cancelled || !speaking) return null
        return out.toFloatArray().let { it.copyOf(maxOf(0, it.size - 480 * 20)) }  // drop most of the trailing quiet
    }

    /** Stops recording and returns the 16 kHz audio. */
    fun stop(): FloatArray {
        recording = false
        recorder?.join()
        recorder = null
        return buffer
    }

    /** Recognizes speech on the phone ("" if nothing was said). */
    fun recognize(audio: FloatArray): String {
        if (audio.size < sampleRate / 3) return ""
        val stream = recognizer.createStream()
        try {
            stream.acceptWaveform(audio, sampleRate)
            recognizer.decode(stream)
            return recognizer.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }
}
