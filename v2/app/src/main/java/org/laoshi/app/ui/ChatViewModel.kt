package org.laoshi.app.ui

import org.laoshi.app.judge.Judgement
import org.laoshi.app.judge.Target
import org.laoshi.app.judge.ToneJudge
import org.laoshi.app.judge.Tones
import org.laoshi.app.speech.Recorder
import org.laoshi.app.speech.VoiceLog
import kotlinx.coroutines.Dispatchers
import android.util.Log
import android.app.Application
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.compose.runtime.mutableStateMapOf
import kotlinx.coroutines.Job
import org.laoshi.app.models.ModelFile
import org.laoshi.app.data.Card
import org.laoshi.app.data.ChatMsg
import org.laoshi.app.data.Store
import org.laoshi.app.text.Chinese
import org.laoshi.app.text.Word
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.launch
import org.laoshi.app.engine.Accel
import org.laoshi.app.engine.GemmaEngine
import org.laoshi.app.models.ModelFiles
import org.laoshi.app.speech.Listener
import org.laoshi.app.speech.Speaker

const val TUTOR_PROMPT = """You are Laoshi, a friendly Mandarin Chinese tutor. Your student speaks English and is a beginner.
Answer exactly what the student asks. Keep it short, like a text message.
Write each Chinese word or phrase you teach in this exact format: «characters|pinyin with tone marks|English meaning», for example «谢谢|xièxie|thank you». At most two per reply.
When asked how to say something, give the phrase people really use, including compliments, slang and casual speech.
If the student writes Chinese, reply to what they said, and gently fix any mistake in their words or grammar.
You cannot hear the student. Spoken words reach you as speech-to-text, which corrects mistakes automatically, so never say their pronunciation or tones were right or wrong. For pronunciation, explain the tones and tell them to tap the card to listen and repeat."""

const val GREETING = "«你好！|nǐ hǎo!|hello!» I'm Laoshi. What would you like to learn to say today?"

/** Example turns shown to Gemma before the real chat: small models follow examples better than rules. */
val EXAMPLES = listOf(
  "How do I say thank you?" to
    "Say «谢谢|xièxie|thank you». For extra warmth: «非常感谢|fēicháng gǎnxiè|thank you very much». Tap the card to hear it, then say it out loud!",
  "我叫乔治" to
    "Nice to meet you, George! That's exactly right for \"My name is George.\" Now try asking my name: «你叫什么名字？|nǐ jiào shénme míngzi?|What's your name?»",
  "how do I say hello handsome" to
    "Say «你好，帅哥！|nǐ hǎo, shuàigē!|hello, handsome!» People really say 帅哥, even to waiters. For a woman: «你好，美女！|nǐ hǎo, měinǚ!|hello, beautiful!»",
  "Help me practise saying 「谢谢」" to
    "«谢谢|xièxie|thank you» is xiè, 4th tone, falling sharply like a firm \"No!\", then a short, light xie with no tone. Tap the card to hear it and copy the fall a few times.",
  "what does 便宜 mean" to
    "«便宜|piányi|cheap». At a market you can ask: «能便宜一点吗？|néng piányi yìdiǎn ma?|Can you make it a bit cheaper?»",
)

/** Start of the text shown when a reply fails; such replies are never fed back to Gemma. */
const val FAILED = "(something went wrong:"

/** One try at saying a phrase, judged by the tone model. */
data class Trial(
  val zh: String,
  val en: String,
  val targets: List<Target>,
  val stage: TrialStage,
  val result: Judgement? = null,
  val note: String = "",
  val audio: FloatArray? = null,
)

enum class TrialStage { LISTENING, JUDGING, DONE, FAILED }

enum class Phase { NEED_MODEL, LOADING, READY, ERROR }

class ChatViewModel(app: Application) : AndroidViewModel(app) {
  private val ctx = app.applicationContext
  private val prefs = ctx.getSharedPreferences("laoshi", 0)
  private val store = Store(ctx)
  val speaker = Speaker(ctx)
  val listener = Listener(ctx)
  val judge = ToneJudge(ctx)
  private val recorder = Recorder()
  private var engine: GemmaEngine? = null
  private val engineLock = Mutex() // one Gemma job at a time: a reply or a side question
  private var job: Job? = null

  val messages = mutableStateListOf<ChatMsg>().apply { addAll(store.loadChat()) }
  private var nextId = (messages.maxOfOrNull { it.id } ?: 0L) + 1

  /** Translations shown under bubbles (by message id) and word meanings (by word). */
  val translations = mutableStateMapOf<Long, String>()
  val meanings = mutableStateMapOf<String, String>()

  val deck = mutableStateListOf<Card>().apply { addAll(store.loadDeck()) }
  var showDeck by mutableStateOf(false)

  val ideas = mutableStateListOf<String>()
  var ideasLoading by mutableStateOf(false)

  var toast by mutableStateOf<String?>(null)

  /** The brain in use (or about to be, on first run). Remembered between launches. */
  var brain by mutableStateOf(ModelFiles.BRAINS.firstOrNull { it.name == prefs.getString("brain", null) } ?: ModelFiles.GEMMA)
    private set

  /** Download progress 0..1 per model file name, for downloads running now. */
  val downloads = mutableStateMapOf<String, Float>()
  var downloadNote by mutableStateOf("")
  val phoneGb = ModelFiles.phoneMemoryGb(ctx)

  var phase by mutableStateOf(if (ModelFiles.isReady(ctx, brain)) Phase.LOADING else Phase.NEED_MODEL)
  var status by mutableStateOf("")
  var busy by mutableStateOf(false)
  var autoSpeak by mutableStateOf(true)
  var listening by mutableStateOf(false)
  var heard by mutableStateOf("")
  var speakChinese by mutableStateOf(false)
  var showBrains by mutableStateOf(false)
  var handsFree by mutableStateOf(false)
    private set

  var tutor by mutableStateOf(Tutor.entries.firstOrNull { it.id == prefs.getString("tutor", null) } ?: Tutor.Vulpek)
    private set
  var talking by mutableStateOf(false)

  val accel: Accel? get() = engine?.accel

  fun pickTutor(t: Tutor) {
    tutor = t
    prefs.edit().putString("tutor", t.id).apply()
  }

  // ---------- brains ----------

  fun isReady(m: ModelFile) = ModelFiles.isReady(ctx, m)

  fun onWifi() = ModelFiles.onWifi(ctx)


  /** Starts downloading [m] with Android's download service (Wi-Fi only unless [mobileData]). */
  fun download(m: ModelFile, mobileData: Boolean = false) {
    ModelFiles.startDownload(ctx, m, mobileData)
    downloadNote = ""
    watchDownloads()
  }

  fun cancelDownload(m: ModelFile) {
    ModelFiles.cancelDownload(ctx, m)
    downloads.remove(m.name)
    waiting.remove(m.name)
  }

  /** Model names whose download is waiting (for Wi-Fi or a connection). */
  val waiting = mutableStateMapOf<String, String>()
  private var watcher: Job? = null

  /** Follows running downloads (they continue even when the app is closed) and checks each file when done. */
  private fun watchDownloads() {
    if (watcher?.isActive == true) return
    watcher = viewModelScope.launch {
      while (true) {
        var any = false
        for (m in ModelFiles.ALL) {
          val st = ModelFiles.state(ctx, m) ?: continue
          any = true
          when (st.status) {
            android.app.DownloadManager.STATUS_SUCCESSFUL -> {
              downloads[m.name] = 1f
              waiting[m.name] = "Checking the download…"
              val ok = ModelFiles.verify(ctx, m) { f -> waiting[m.name] = "Checking the download… ${(f * 100).toInt()}%" }
              downloads.remove(m.name)
              waiting.remove(m.name)
              if (!ok) downloadNote = "${m.label} didn't download correctly and was deleted. Please try again."
              else if (m == ModelFiles.TONE) {
                downloadNote = "The tone judge is ready: tap 🎤 Say it on any phrase."
                if (trial?.stage == TrialStage.FAILED) trial = trial?.copy(note = "The tone judge is ready. Tap Try again.")
              }
              else if (phase == Phase.NEED_MODEL) use(m) // first brain: start it; otherwise the user picks
              else downloadNote = "${m.label} is ready. Tap Use to switch."
            }
            android.app.DownloadManager.STATUS_FAILED -> {
              ModelFiles.cancelDownload(ctx, m)
              downloads.remove(m.name)
              waiting.remove(m.name)
              downloadNote = "${m.label} download failed (code ${st.reason}). Tap Download to try again."
            }
            else -> {
              downloads[m.name] = st.done.toFloat() / st.total
              // Newer Android often reports a Wi-Fi-only download on mobile data as plain "pending", not "queued
              // for Wi-Fi": treat it as waiting for Wi-Fi so the user sees why, and the mobile-data button.
              val parked = st.status == android.app.DownloadManager.STATUS_PENDING || st.status == android.app.DownloadManager.STATUS_PAUSED
              when {
                st.waitingForWifi || (parked && !ModelFiles.mobileDataAllowed(ctx, m) && !ModelFiles.onWifi(ctx)) ->
                  waiting[m.name] = "Waiting for Wi-Fi"
                st.waitingForNetwork -> waiting[m.name] = "Waiting for a connection"
                else -> waiting.remove(m.name)
              }
            }
          }
        }
        if (!any) break
        kotlinx.coroutines.delay(1000)
      }
    }
  }

  fun deleteModel(m: ModelFile) {
    if (m == brain && phase == Phase.READY) return
    cancelDownload(m)
    ModelFiles.delete(ctx, m)
    downloadNote = "${m.label} deleted."
  }

  /** Switches the tutor to [m] (must be downloaded). The chat carries on. */
  fun use(m: ModelFile, prefer: Accel = Accel.GPU) {
    if (!isReady(m) || busy || phase == Phase.LOADING) return
    brain = m
    prefs.edit().putString("brain", m.name).apply()
    phase = Phase.LOADING
    viewModelScope.launch {
      // Wait for any side question (translate, meaning, ideas) still running on the engine: closing it under
      // them is a native crash.
      engineLock.withLock {
        engine?.close()
        engine = null
      }
      loadGemma(prefer)
    }
  }

  private fun loadGemma(prefer: Accel = Accel.GPU) {
    phase = Phase.LOADING
    status = "Waking up ${brain.label}…"
    viewModelScope.launch {
      try {
        val t0 = System.currentTimeMillis()
        val e = engine ?: GemmaEngine(ModelFiles.file(ctx, brain).path, ctx.cacheDir.path).also { engine = it }
        e.load(prefer)
        if (messages.isEmpty()) add(false, GREETING)
        engineLock.withLock { e.setTutor(TUTOR_PROMPT, EXAMPLES, GREETING, chatTurns()) }
        status = "${brain.label} on ${e.accel} · loaded in ${(System.currentTimeMillis() - t0) / 1000.0}s"
        phase = Phase.READY
      } catch (e: Exception) {
        engine?.close()
        engine = null
        phase = Phase.ERROR
        status = "Couldn't start ${brain.label}: ${e.message}"
      }
    }
  }

  /** The saved chat as (learner, tutor) pairs, so Gemma remembers it after a restart. */
  private fun chatTurns(): List<Pair<String, String>> {
    val out = mutableListOf<Pair<String, String>>()
    for (i in 0 until messages.size - 1) {
      val a = messages[i]
      val b = messages[i + 1]
      if (a.fromUser && !b.fromUser && b.text.isNotBlank() && !b.text.startsWith(FAILED)) out.add(a.text to b.text)
    }
    return out
  }

  /** After a failed start: go back to a brain that works. */
  fun recover() {
    val fallback = ModelFiles.BRAINS.firstOrNull { it != brain && isReady(it) }
    if (fallback != null) use(fallback) else {
      phase = if (isReady(brain)) Phase.LOADING else Phase.NEED_MODEL
      if (phase == Phase.LOADING) loadGemma(Accel.CPU)
    }
  }

  fun switchAccel() {
    val next = if (engine?.accel == Accel.GPU) Accel.CPU else Accel.GPU
    use(brain, next)
  }

  /** Clears the chat and starts over with the greeting (the deck stays). */
  fun newChat() {
    if (busy) return
    messages.clear()
    translations.clear()
    add(false, GREETING)
    saveChat()
    val e = engine ?: return
    viewModelScope.launch { engineLock.withLock { e.setTutor(TUTOR_PROMPT, EXAMPLES, GREETING, emptyList()) } }
  }

  // ---------- chat ----------

  private fun saveChat() {
    val snapshot = messages.toList()
    viewModelScope.launch(kotlinx.coroutines.Dispatchers.IO) { store.saveChat(snapshot) }
  }

  private fun saveDeck() {
    val snapshot = deck.toList()
    viewModelScope.launch(kotlinx.coroutines.Dispatchers.IO) { store.saveDeck(snapshot) }
  }

  private fun add(fromUser: Boolean, text: String): Int {
    messages.add(ChatMsg(nextId++, fromUser, text))
    return messages.lastIndex
  }

  /** Sends [text] to the tutor; [shown] is what the learner's bubble says, if different (e.g. a review request). */
  fun send(text: String, shown: String = text) {
    val e = engine ?: return
    if (text.isBlank()) return
    if (busy) {
      toast = "Wait for her to finish (or tap ■ to stop her)"
      return
    }
    ideas.clear()
    add(true, shown.trim())
    val idx = add(false, "")
    busy = true
    job = viewModelScope.launch {
      val t0 = System.currentTimeMillis()
      var first = 0L
      var chunks = 0
      val sb = StringBuilder()
      try {
        engineLock.withLock {
          e.reply(text.trim()).collect { piece ->
            if (first == 0L) first = System.currentTimeMillis()
            chunks++
            sb.append(piece)
            messages[idx] = messages[idx].copy(text = sb.toString())
          }
        }
        val secs = (System.currentTimeMillis() - first) / 1000.0
        status = "${brain.label} on ${e.accel} · first word ${(first - t0) / 1000.0}s · " +
          "%.1f chunks/s".format(if (secs > 0) chunks / secs else 0.0)
        if (autoSpeak) {
          speaker.speak(sb.toString())
          // Backup: if her voice never starts (e.g. no voice installed), hands-free must not wait forever.
          if (handsFree) launch {
            kotlinx.coroutines.delay(3000)
            if (handsFree && !talking && !listening && !busy) {
              VoiceLog.add("hands-free: her voice never started, listening anyway")
              listenHandsFree()
            }
          }
        } else if (handsFree) listenHandsFree()
      } catch (ex: Exception) {
        messages[idx] = messages[idx].copy(text = sb.toString().ifEmpty { "$FAILED ${ex.message})" })
      } finally {
        busy = false
        saveChat()
      }
    }
  }

  fun stopReply() = engine?.stop()

  /** A side question to Gemma that stays out of the chat (waits for any reply in progress). */
  private suspend fun ask(prompt: String): String? {
    val e = engine ?: return null
    return try {
      engineLock.withLock { e.ask(prompt) }
    } catch (ex: Exception) {
      null
    }
  }

  fun translate(m: ChatMsg) {
    if (m.id in translations) {
      translations.remove(m.id) // second tap hides it
      return
    }
    translations[m.id] = "…"
    viewModelScope.launch {
      val prompt = if (Chinese.hasChinese(m.text) && !m.fromUser)
        "Translate everything in this message into natural English. Reply with only the translation.\n\n${Chinese.display(m.text)}"
      else if (Chinese.hasChinese(m.text))
        "Translate this Chinese into natural English. Reply with only the translation.\n\n${m.text}"
      else
        "Translate this into natural, simple Mandarin Chinese. Reply with the characters, then the pinyin in brackets, nothing else.\n\n${m.text}"
      translations[m.id] = ask(prompt) ?: "Couldn't translate right now."
    }
  }

  fun meaning(w: Word, then: (String) -> Unit = {}) {
    meanings[w.zh]?.let { if (it != "…") return then(it) }
    meanings[w.zh] = "…"
    viewModelScope.launch {
      val en = ask("What does the Chinese word 「${w.zh}」 (${w.pinyin}) mean in English? Reply with only the meaning, at most six words.")
        ?.lines()?.firstOrNull()?.trim()?.trimEnd('.') ?: ""
      if (en.isEmpty()) meanings.remove(w.zh) else meanings[w.zh] = en
      then(en)
    }
  }

  fun saveCard(zh: String, pinyin: String = "", en: String = "") {
    if (deck.any { it.zh == zh }) {
      toast = "「$zh」 is already in My Deck"
      return
    }
    val card = Card(
      zh, pinyin.ifEmpty { Chinese.pinyin(zh) }, en.ifEmpty { meanings[zh]?.takeIf { it != "…" } ?: "" },
      System.currentTimeMillis(),
    )
    deck.add(0, card)
    saveDeck()
    toast = "Saved 「$zh」 to My Deck"
    if (card.en.isEmpty()) {
      meaning(Word(zh, card.pinyin)) { en ->
        val i = deck.indexOfFirst { it.zh == zh }
        if (i >= 0 && en.isNotEmpty()) {
          deck[i] = deck[i].copy(en = en)
          saveDeck()
        }
      }
    }
  }

  fun deleteCard(c: Card) {
    deck.remove(c)
    saveDeck()
  }

  fun review() {
    if (deck.isEmpty()) return
    showDeck = false
    val list = deck.shuffled().take(6).joinToString(", ") { if (it.en.isNotEmpty()) "${it.zh} (${it.en})" else it.zh }
    send(
      "Quiz me on some of my saved phrases, one at a time: give me the English, and I'll answer in Chinese. " +
        "Check that I used the right words (you can't hear my tones, so don't judge those). My phrases: $list",
      shown = "📒 Quiz me on My Deck",
    )
  }

  fun loadIdeas() {
    if (ideasLoading) return
    if (ideas.isNotEmpty()) {
      ideas.clear()
      return
    }
    ideasLoading = true
    viewModelScope.launch {
      val known = deck.take(10).joinToString(", ") { it.zh }
      val recent = messages.filter { it.fromUser }.takeLast(5).joinToString(" | ") { it.text }
      val r = ask(
        "Suggest 4 short, useful everyday things a beginner learning Mandarin might want to say next, as English phrases " +
          "of at most six words. One per line, no numbering, nothing else." +
          (if (known.isNotEmpty()) " They already saved: $known." else "") +
          (if (recent.isNotEmpty()) " Recently they asked: $recent." else "")
      )
      ideas.clear()
      ideas.addAll(
        r.orEmpty().lines().map { it.trim().trimStart('-', '*', '•', ' ').trim('"').trim() }
          .filter { it.isNotEmpty() && it.length < 60 }.take(4)
      )
      ideasLoading = false
      if (ideas.isEmpty()) toast = "Couldn't think of ideas right now"
    }
  }

  // ---------- practice: say it, the tone judge checks each syllable ----------

  var trial by mutableStateOf<Trial?>(null)
    private set
  var micLevel by mutableStateOf(0f)
    private set
  private var trialJob: Job? = null
  private var freeJudge: Job? = null

  /** Starts a try at saying [zh] (the mic must already be allowed). */
  fun tryPhrase(zh: String, en: String = "") {
    val targets = Tones.targets(zh)
    if (targets.isEmpty()) {
      toast = "Nothing in Chinese to practise"
      return
    }
    trialJob?.cancel()
    recorder.stop()
    if (!judge.installed()) {
      trial = Trial(zh, en, targets, TrialStage.FAILED, note = "The tone judge isn't installed on this phone yet.")
      return
    }
    // One thing at a time on the mic and speaker.
    if (handsFree) switchHandsFree(false)
    if (listening) {
      listener.stop()
      listening = false
    }
    speaker.stop()
    freeJudge?.cancel()
    trial = Trial(zh, en, targets, TrialStage.LISTENING)
    trialJob = viewModelScope.launch {
      try {
        kotlinx.coroutines.delay(150) // let the speaker go quiet so it isn't recorded
        val audio = recorder.record(onLevel = { micLevel = it })
        if (audio == null) {
          trial = trial?.copy(stage = TrialStage.FAILED, note = "I didn't hear anything. Tap Try again, then say it.")
          return@launch
        }
        trial = trial?.copy(stage = TrialStage.JUDGING, audio = audio)
        val r = judge.judge(audio, zh)
        trial = trial?.copy(stage = TrialStage.DONE, result = r)
      } catch (e: kotlinx.coroutines.CancellationException) {
        throw e
      } catch (e: Throwable) {
        Log.e("Laoshi", "practice failed", e)
        trial = trial?.copy(stage = TrialStage.FAILED, note = "Couldn't check that: ${e.message ?: e.javaClass.simpleName}")
      } finally {
        micLevel = 0f
        // The judge holds ~600 MB: let it go after two quiet minutes (it reloads in ~2 s).
        freeJudge?.cancel()
        freeJudge = viewModelScope.launch(Dispatchers.Default) {
          kotlinx.coroutines.delay(120_000)
          judge.close()
        }
      }
    }
  }

  /** Done talking: judge what was recorded so far. */
  fun finishTry() = recorder.stop()

  fun closeTrial() {
    trialJob?.cancel()
    recorder.stop()
    trial = null
  }

  fun playMine() = trial?.audio?.let { Recorder.play(it) }

  // ---------- voice ----------

  fun switchHandsFree(on: Boolean) {
    VoiceLog.add("hands-free ${if (on) "ON" else "off"} (busy=$busy talking=$talking listening=$listening)")
    handsFree = on
    if (on && !busy && !talking && !listening) listenHandsFree()
    if (!on && listening) {
      listener.stop()
      listening = false
    }
  }

  private fun listenHandsFree() {
    if (!handsFree || phase != Phase.READY) {
      VoiceLog.add("hands-free: not listening (on=$handsFree, phase=$phase)")
      return
    }
    startListening(onText = { send(it) }, retryOnSilence = true)
  }

  /** Mic tap: start listening, or, while listening, finish now and send what was heard. */
  fun toggleListening(onText: (String) -> Unit) {
    if (listening) {
      listener.finish()
      return
    }
    startListening(onText, retryOnSilence = false)
  }

  private fun startListening(onText: (String) -> Unit, retryOnSilence: Boolean) {
    if (listening) {
      VoiceLog.add("listen: already listening")
      return
    }
    // Mark listening *before* silencing her: stopping the voice reports "stopped talking" right away, and
    // hands-free would otherwise start a second mic at the same moment (two sessions collide: error 5).
    listening = true
    heard = ""
    speaker.stop()
    listener.start(
      chinese = speakChinese,
      onPartial = { heard = it },
      onResult = {
        VoiceLog.add("listen: got \"$it\"")
        listening = false
        heard = ""
        if (it.isNotBlank()) onText(it) else if (retryOnSilence) listenHandsFree()
      },
      onError = {
        VoiceLog.add("listen: error \"$it\" (hands-free=$retryOnSilence)")
        listening = false
        heard = it
        if (retryOnSilence && it == "Didn't catch that") {
          heard = ""
          viewModelScope.launch {
            kotlinx.coroutines.delay(300)
            if (!listening && !busy && !talking) listenHandsFree()
          }
        } else if (retryOnSilence) {
          handsFree = false // a real problem: stop the loop and show it, rather than "starting the mic…" forever
          heard = "Hands-free stopped: $it"
        }
      },
    )
  }

  // Runs last, after every property above exists: startup work touches many of them (a field declared below an
  // init block is still null while it runs, which crashed the app at launch).
  init {
    speaker.onTalking = { on ->
      viewModelScope.launch {
        talking = on
        if (!on) VoiceLog.add("she stopped talking (hands-free=$handsFree busy=$busy listening=$listening)")
        if (!on && handsFree && !busy && !listening) listenHandsFree()
      }
    }
    if (phase == Phase.LOADING) loadGemma()
    watchDownloads()
    // Files downloaded before checks existed: verify them once in the background.
    for (m in ModelFiles.ALL) if (ModelFiles.needsCheck(ctx, m)) viewModelScope.launch {
      waiting[m.name] = "Checking the file…"
      val ok = ModelFiles.verify(ctx, m) { f -> waiting[m.name] = "Checking the file… ${(f * 100).toInt()}%" }
      waiting.remove(m.name)
      if (!ok) downloadNote = "${m.label} was damaged and has been deleted."
      else if (phase == Phase.NEED_MODEL && m == brain) loadGemma()
    }
    viewModelScope.launch(kotlinx.coroutines.Dispatchers.Default) { Chinese.words("你好银行") } // load the pinyin dictionary early
  }

  override fun onCleared() {
    recorder.stop()
    judge.close()
    listener.shutdown()
    speaker.shutdown()
    engine?.close()
  }
}
