package org.laoshi.app

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import com.k2fsa.sherpa.onnx.GeneratedAudio
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import java.io.File

/** Kokoro v1.1-zh through sherpa-onnx. Speaker 3 is the voice the user picked. */
class Voice(private val dir: File, private val speaker: Int = 3) {
    private val tts: OfflineTts by lazy {
        fun f(name: String) = File(dir, name).also { require(it.exists()) { "Voice file missing: $name" } }.absolutePath
        val kokoro = OfflineTtsKokoroModelConfig(
            model = f("model.int8.onnx"),
            voices = f("voices.bin"),
            tokens = f("tokens.txt"),
            dataDir = f("espeak-ng-data"),
            lexicon = f("lexicon-us-en.txt") + "," + f("lexicon-zh.txt"),
            dictDir = f("dict"),
        )
        OfflineTts(
            null,
            OfflineTtsConfig(
                model = OfflineTtsModelConfig(kokoro = kokoro, numThreads = 4),
                ruleFsts = listOf("date-zh.fst", "phone-zh.fst", "number-zh.fst").joinToString(",") { f(it) },
            ),
        )
    }

    fun synthesize(text: String, speed: Float = 1.0f): GeneratedAudio = tts.generate(text, speaker, speed)

    /** Plays as 16-bit PCM on the media stream (the most widely supported path). */
    fun play(audio: GeneratedAudio) = play(audio.samples, audio.sampleRate)

    fun play(samples: FloatArray, sampleRate: Int) {
        val pcm = ShortArray(samples.size) { i ->
            (samples[i].coerceIn(-1f, 1f) * Short.MAX_VALUE).toInt().toShort()
        }
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT,
        )
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .build(),
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(maxOf(minBuf, sampleRate))
            .build()
        try {
            track.play()
            var off = 0
            while (off < pcm.size) {
                val n = track.write(pcm, off, pcm.size - off)
                check(n > 0) { "Audio write failed: $n" }
                off += n
            }
            // Wait for the clip to finish, but never longer than its length + 1 s.
            val deadline = System.nanoTime() + (pcm.size * 1_000_000_000L / sampleRate) + 1_000_000_000L
            while (track.playbackHeadPosition < pcm.size && System.nanoTime() < deadline) Thread.sleep(20)
        } finally {
            track.stop()
            track.release()
        }
    }
}
