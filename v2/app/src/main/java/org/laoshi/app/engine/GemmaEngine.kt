/*
 * Gemma 4 on the phone, through Google's LiteRT-LM runtime.
 *
 * Adapted from Google AI Edge Gallery's LlmChatModelHelper
 * (https://github.com/google-ai-edge/gallery, Copyright 2025 Google LLC, Apache License 2.0):
 * the engine/conversation setup and streaming callback follow that file; trimmed to what Laoshi needs
 * (no tools, images, metrics or speculative decoding), and thinking is always off.
 */
package org.laoshi.app.engine

import android.util.Log
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import java.util.concurrent.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext

private const val TAG = "GemmaEngine"

enum class Accel { GPU, CPU }

class GemmaEngine(private val modelPath: String, private val cacheDir: String) {
  private var engine: Engine? = null
  private var conversation: Conversation? = null
  var accel: Accel? = null
    private set

  /** Loads the model (slow: seconds). Tries the GPU first and falls back to the CPU. */
  suspend fun load(prefer: Accel = Accel.GPU) = withContext(Dispatchers.IO) {
    close()
    val order = if (prefer == Accel.GPU) listOf(Accel.GPU, Accel.CPU) else listOf(Accel.CPU)
    var last: Exception? = null
    for (a in order) {
      try {
        val backend = if (a == Accel.GPU) Backend.GPU() else Backend.CPU()
        val e = Engine(
          EngineConfig(
            modelPath = modelPath,
            backend = backend,
            audioBackend = Backend.CPU(), // Gallery: audio must run on the CPU for Gemma
            maxNumTokens = 4096,
            cacheDir = cacheDir,
          )
        )
        e.initialize()
        engine = e
        accel = a
        Log.i(TAG, "Gemma loaded on $a")
        return@withContext
      } catch (e: Exception) {
        Log.w(TAG, "Loading on $a failed: ${e.message}")
        last = e
      }
    }
    throw last ?: IllegalStateException("Gemma failed to load")
  }

  /** What a tutor conversation is built from: system prompt, example turns, greeting. */
  private var system = ""
  private var examples: List<Pair<String, String>> = emptyList()
  private var greeting: String? = null

  /** The real chat so far, (learner, tutor) turns; rebuilt into the conversation when needed. */
  private val turns = mutableListOf<Pair<String, String>>()

  /**
   * The context window is 4096 tokens. History is trimmed by an estimate of its tokens (no tokenizer is exposed):
   * about one token per Chinese character and one per four other characters. [replyRoom] stays free for the next
   * question and answer.
   */
  private val window = 4096
  private val replyRoom = 1100
  private var liveTokens = 0

  private fun est(s: String): Int {
    var han = 0
    for (c in s) if (c.code in 0x3400..0x9fff) han++
    return han + (s.length - han) / 4 + 4
  }

  /** Whether the runtime lets a second, temporary conversation exist beside the tutor's (learned on first try). */
  private var sideBySide: Boolean? = null

  /**
   * Sets up the tutor: system prompt, example (user, model) turns that show the style, the greeting the user
   * sees, and any earlier chat to continue.
   */
  suspend fun setTutor(systemPrompt: String, examples: List<Pair<String, String>>, greeting: String?, earlier: List<Pair<String, String>>) =
    withContext(Dispatchers.IO) {
      system = systemPrompt
      this@GemmaEngine.examples = examples
      this@GemmaEngine.greeting = greeting
      turns.clear()
      turns.addAll(earlier)
      rebuild()
    }

  private fun rebuild() {
    val e = engine ?: error("Gemma not loaded")
    closeConversation()
    val base = est(system) + examples.sumOf { est(it.first) + est(it.second) } + (greeting?.let(::est) ?: 0)
    // Newest turns first, as many as fit, leaving room for the next exchange (and half again, so it lasts a while).
    var budget = (window - replyRoom - base) * 2 / 3
    val recent = ArrayDeque<Pair<String, String>>()
    for (t in turns.asReversed()) {
      val cost = est(t.first) + est(t.second)
      if (cost > budget) break
      budget -= cost
      recent.addFirst(t)
    }
    val history = examples.flatMap { (u, m) -> listOf(Message.user(u), Message.model(m)) } +
      listOfNotNull(greeting?.let { Message.model(it) }) +
      recent.flatMap { (u, m) -> listOf(Message.user(u), Message.model(m)) }
    conversation = e.createConversation(
      ConversationConfig(
        systemInstruction = Contents.of(system),
        initialMessages = history,
        samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 0.6),
      )
    )
    liveTokens = base + recent.sumOf { est(it.first) + est(it.second) }
  }

  private fun closeConversation() {
    try {
      conversation?.close()
    } catch (_: Exception) {
    }
    conversation = null
  }

  /** Streams the tutor's reply to one learner turn, chunk by chunk, and remembers the turn. */
  fun reply(text: String, audioWav: ByteArray? = null): Flow<String> = callbackFlow {
    if (conversation == null || liveTokens + est(text) > window - replyRoom) rebuild()
    val conv = conversation!!
    val parts = mutableListOf<Content>()
    if (audioWav != null) parts.add(Content.AudioBytes(audioWav))
    if (text.isNotBlank()) parts.add(Content.Text(text)) // text after audio, as Gallery does
    val full = StringBuilder()
    var finished = false
    conv.sendMessageAsync(
      Contents.of(parts),
      object : MessageCallback {
        override fun onMessage(message: Message) {
          val piece = message.toString()
          full.append(piece)
          trySend(piece)
        }

        override fun onDone() {
          finished = true
          remember(text, full.toString())
          close()
        }

        override fun onError(throwable: Throwable) {
          finished = true
          remember(text, full.toString())
          if (throwable is CancellationException) close() else close(throwable)
        }
      },
      mapOf("enable_thinking" to false),
    )
    // If the collector goes away (stop button, screen closed), stop Gemma too, not just the stream.
    awaitClose { if (!finished) conv.cancelProcess() }
  }.flowOn(Dispatchers.IO) // building a conversation reads the whole history: keep it off the UI thread

  private fun remember(user: String, model: String) {
    if (model.isBlank()) return
    turns.add(user to model)
    liveTokens += est(user) + est(model)
  }

  /**
   * A side question outside the chat (translate, meaning, ideas): runs in a temporary conversation so it
   * never shows up in the tutor's memory. If the runtime allows only one conversation at a time, the tutor's is
   * closed for it and rebuilt on the next reply (slower), so it tries side by side first.
   */
  suspend fun ask(prompt: String, systemPrompt: String = "You are a precise Chinese-English dictionary and translator."): String =
    withContext(Dispatchers.IO) {
      val e = engine ?: error("Gemma not loaded")
      val config = ConversationConfig(
        systemInstruction = Contents.of(systemPrompt),
        samplerConfig = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0),
      )
      val temp = if (sideBySide != false && conversation != null) {
        try {
          e.createConversation(config).also { sideBySide = true }
        } catch (ex: Exception) {
          Log.i(TAG, "Only one conversation at a time: ${ex.message}")
          sideBySide = false
          closeConversation()
          e.createConversation(config)
        }
      } else {
        closeConversation()
        e.createConversation(config)
      }
      try {
        temp.sendMessage(Contents.of(prompt), mapOf("enable_thinking" to false)).toString().trim()
      } finally {
        temp.close()
      }
    }

  fun stop() {
    try {
      conversation?.cancelProcess()
    } catch (_: Exception) {
    }
  }

  fun close() {
    closeConversation()
    try {
      engine?.close()
    } catch (_: Exception) {
    }
    conversation = null
    engine = null
    accel = null
  }
}
