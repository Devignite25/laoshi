package org.laoshi.app

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.waitForUpOrCancellation
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

private const val TAG = "Laoshi"

private enum class Phase { Idle, Listening, Thinking, Speaking }

/** What a long-press opened a menu for: a whole message, or one Chinese word inside it. */
private data class MenuTarget(val msgId: String, val word: ChineseBit? = null)

private fun isHan(c: Char) = Character.UnicodeScript.of(c.code) == Character.UnicodeScript.HAN

@OptIn(ExperimentalLayoutApi::class, ExperimentalFoundationApi::class)
class MainActivity : ComponentActivity() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val turnLock = Mutex()

    // ---- conversation ----
    // One immutable list, swapped whole: safe to update from any thread, and the chat always redraws consistently.
    private var messages by mutableStateOf<List<ChatMsg>>(emptyList())
    private val translations = mutableStateMapOf<String, String>()   // message id or "w:<word>" -> English
    private val revealedIds = mutableStateMapOf<String, Boolean>()    // review cards opened with "Show me"
    private val herAudio = HashMap<String, Pair<FloatArray, Int>>()   // her voice per message (this session)
    private val myAudio = HashMap<String, FloatArray>()               // my recording per message (this session)
    private var menu by mutableStateOf<MenuTarget?>(null)
    private var revealed = false                                      // tapped "Show me" since the last turn

    // ---- state ----
    private var phase by mutableStateOf(Phase.Idle)
    private var error by mutableStateOf("")
    private var onPc by mutableStateOf<Boolean?>(null)
    private var showDeck by mutableStateOf(false)
    private var deck by mutableStateOf<List<Card>>(emptyList())
    private var handsFree by mutableStateOf(false)
    private var handsFreeJob: Job? = null
    @Volatile private var clipPending = false
    private var typing by mutableStateOf(false)
    private var typed by mutableStateOf("")
    private var ideas by mutableStateOf<List<String>>(emptyList())
    private var ideasLoading by mutableStateOf(false)
    private var tutorNow = Tutor.Vulpek
    private val clipCache = HashMap<String, Pair<FloatArray, Int>>()

    private lateinit var avatar: AvatarView
    private val voice get() = Engines.voice
    private val ears get() = Engines.ears
    private val brain get() = Engines.brain
    private val history get() = Engines.history

    /** Her latest message, which decides what the mic label says and whether a review card is open. */
    private val latestTutor get() = messages.lastOrNull { it.who == "tutor" }
    private val currentPhrase get() = messages.lastOrNull { it.who == "tutor" && it.phrase != null }?.phrase
    private val reviewOpen get() = latestTutor?.let { it.hidden && revealedIds[it.id] != true } == true

    private val micPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) {}

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = getSharedPreferences("laoshi", MODE_PRIVATE)
        var tutor by mutableStateOf(Tutor.entries.firstOrNull { it.id == prefs.getString("tutor", null) } ?: Tutor.Vulpek)
        Engines.init(this)
        tutorNow = tutor

        var greeted = false
        avatar = AvatarView(this) { msg ->
            if (msg.startsWith("ready:") && !greeted) {
                greeted = true
                scope.launch { hello(tutor, loadChat = true) }
            }
        }
        avatar.show(tutor)
        intent.getStringExtra("ask")?.let { asked ->
            greeted = true
            scope.launch { phase = Phase.Thinking; learnerTurn(tutor, asked) }
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            micPermission.launch(Manifest.permission.RECORD_AUDIO)
        }
        scope.launch {
            if (!usePc()) {
                runCatching { ears.warmUp() }.onFailure { Log.w(TAG, "ears warm-up", it) }
                runCatching { brain.warmUp() }.onFailure { Log.w(TAG, "brain warm-up", it) }
            }
        }

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Box(Modifier.fillMaxSize().background(Color(0xFF2B2440))) {
                    // She is the backdrop; the chat scrolls over her.
                    AndroidView(factory = { avatar }, modifier = Modifier.fillMaxSize())
                    Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().imePadding()) {
                        Row(
                            Modifier.padding(horizontal = 12.dp, vertical = 8.dp).fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
                        ) {
                            Tutor.entries.forEach { t ->
                                FilterChip(
                                    selected = t == tutor,
                                    onClick = {
                                        if (t != tutor) {
                                            tutor = t; tutorNow = t
                                            prefs.edit().putString("tutor", t.id).apply()
                                            avatar.show(t)
                                            scope.launch { hello(t, switch = true) }
                                        }
                                    },
                                    label = { Text(t.displayName) },
                                    colors = FilterChipDefaults.filterChipColors(
                                        containerColor = Color(0xB3000000), labelColor = Color.White,
                                        selectedContainerColor = Color(0xFF7C5CFF), selectedLabelColor = Color.White,
                                    ),
                                )
                            }
                            AssistChip(
                                onClick = { openDeck() }, label = { Text("📒 My Deck") },
                                colors = AssistChipDefaults.assistChipColors(containerColor = Color(0xB3000000), labelColor = Color.White),
                            )
                        }
                        ChatList(Modifier.weight(1f))
                        Column(
                            Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp),
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            if (error.isNotEmpty()) Text(error, color = Color(0xFFFFB4AB), fontSize = 13.sp,
                                modifier = Modifier.background(Color(0xCC000000), RoundedCornerShape(10.dp)).padding(horizontal = 10.dp, vertical = 3.dp))
                            IdeasRow()
                            if (typing) TypeBox()
                            Controls(tutor)
                        }
                    }
                    if (showDeck) DeckScreen()
                }
            }
        }
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        // Debug hooks: --es ask "<text>" types a message; --es tryaudio <file> sends raw 16 kHz PCM16 as if spoken.
        intent.getStringExtra("tryaudio")?.let { name ->
            val bytes = File(getExternalFilesDir(null), name).readBytes()
            val buf = java.nio.ByteBuffer.wrap(bytes).order(java.nio.ByteOrder.LITTLE_ENDIAN)
            val audio = FloatArray(bytes.size / 2) { buf.short / 32768f }
            scope.launch { phase = Phase.Thinking; learnerTurn(tutorNow, injected = audio) }
            return
        }
        val asked = intent.getStringExtra("ask") ?: return
        scope.launch { phase = Phase.Thinking; learnerTurn(tutorNow, asked) }
    }

    // ---------- chat ----------

    @Composable
    private fun ChatList(modifier: Modifier) {
        val listState = rememberLazyListState()
        // Newest at the bottom, and the list stays pinned there (like a messenger).
        LaunchedEffect(messages.size) { if (messages.isNotEmpty()) listState.animateScrollToItem(0) }
        LazyColumn(
            modifier.fillMaxWidth(), state = listState, reverseLayout = true,
            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            items(messages.reversed(), key = { it.id }) { m -> if (m.who == "me") MyBubble(m) else TutorBubble(m) }
        }
    }

    @Composable
    private fun MyBubble(m: ChatMsg) {
        Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.CenterEnd) {
            Column(
                Modifier.widthIn(max = 320.dp).background(Color(0xE62F6BFF), RoundedCornerShape(18.dp, 18.dp, 4.dp, 18.dp))
                    .combinedClickable(onClick = {}, onLongClick = { menu = MenuTarget(m.id) })
                    .padding(horizontal = 14.dp, vertical = 9.dp),
            ) {
                if (m.attempt && m.check.isNotEmpty()) TryResult(m.check) else Text(m.text, color = Color.White, fontSize = 16.sp)
                translations[m.id]?.let { Text(it, color = Color(0xFFDCE6FF), fontSize = 14.sp, fontStyle = FontStyle.Italic) }
                MessageMenu(m)
            }
        }
    }

    /** My try at the phrase: each character coloured by whether its sound came through, with its tone picture. */
    @Composable
    private fun TryResult(check: List<SyllableCheck>) {
        val anyTone = check.any { it.shape.isNotEmpty() }
        Column {
            Text("Your try", color = Color(0xFFDCE6FF), fontSize = 11.sp)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                check.forEach { c ->
                    val col = when (c.level) { "ok" -> Color(0xFF9EE6B0); "near" -> Color(0xFFFFD27A); else -> Color(0xFFFF9A9A) }
                    Column(
                        Modifier.background(Color(0x33000000), RoundedCornerShape(8.dp)).padding(horizontal = 4.dp, vertical = 2.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        Text(c.pinyin, color = col, fontSize = 12.sp)
                        Text(c.zh, color = col, fontSize = 24.sp)
                        if (anyTone) ToneSketch(c, light = true)
                    }
                }
            }
        }
    }

    @Composable
    private fun TutorBubble(m: ChatMsg) {
        Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.CenterStart) {
            Column(
                Modifier.widthIn(max = 340.dp).background(Color(0xE6141022), RoundedCornerShape(18.dp, 18.dp, 18.dp, 4.dp))
                    .combinedClickable(onClick = {}, onLongClick = { menu = MenuTarget(m.id) })
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                when (m.verdict) {
                    "correct" -> Verdict("✓ Correct", Color(0xFF2E7D4F))
                    "close" -> Verdict("≈ Close", Color(0xFF9A6B00))
                    "wrong" -> Verdict("✗ Not quite", Color(0xFFA33A3A))
                }
                val hide = m.hidden && revealedIds[m.id] != true
                Text(m.text, color = Color.White, fontSize = 16.sp, lineHeight = 22.sp)
                translations[m.id]?.let { Text(it, color = Color(0xFFBDB6D6), fontSize = 14.sp, fontStyle = FontStyle.Italic) }
                // Every Chinese word she used: tap to hear it, hold for more.
                val words = m.words.filter { w -> m.phrase?.zh?.contains(w.zh) != true }
                if (words.isNotEmpty() && !hide) {
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        words.forEach { w -> WordChip(m.id, w) }
                    }
                }
                m.phrase?.let { p -> if (hide) RecallCard(m, p) else PhraseCard(m, p) }
                if (m.newCard) Text("✓ Saved to My Deck", color = Color(0xFF9EE6B0), fontSize = 12.sp)
                MessageMenu(m)
            }
        }
    }

    @Composable
    private fun WordChip(msgId: String, w: ChineseBit) {
        Column(
            Modifier.background(Color(0x337C5CFF), RoundedCornerShape(10.dp))
                .combinedClickable(onClick = { playClip(w.zh, 0.85f) }, onLongClick = { menu = MenuTarget(msgId, w) })
                .padding(horizontal = 8.dp, vertical = 3.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Text(w.pinyin, color = Color(0xFFFFD27A), fontSize = 12.sp)
            Text(w.zh, color = Color.White, fontSize = 18.sp)
        }
    }

    @Composable
    private fun Verdict(text: String, color: Color) {
        Text(text, color = Color.White, fontWeight = FontWeight.Bold, fontSize = 13.sp,
            modifier = Modifier.background(color, RoundedCornerShape(10.dp)).padding(horizontal = 10.dp, vertical = 2.dp))
    }

    /** The phrase she taught: tap a character or chunk to hear it, hold a character for more. */
    @Composable
    private fun PhraseCard(m: ChatMsg, p: Phrase) {
        val han = p.chars.joinToString("") { it.zh }
        val focusHan = m.focus.filter(::isHan)
        val focusAt = if (focusHan.isNotEmpty()) han.indexOf(focusHan) else -1
        Column(
            Modifier.fillMaxWidth().background(Color(0xF2FFF6E5), RoundedCornerShape(16.dp)).padding(12.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally)) {
                p.chars.forEachIndexed { i, c ->
                    val inFocus = focusAt >= 0 && i in focusAt until focusAt + focusHan.length
                    Column(
                        Modifier.background(if (inFocus) Color(0x337C5CFF) else Color.Transparent, RoundedCornerShape(8.dp))
                            .combinedClickable(onClick = { playClip(c.zh, 0.8f) }, onLongClick = { menu = MenuTarget(m.id, ChineseBit(c.zh, c.pinyin)) })
                            .padding(horizontal = 3.dp, vertical = 2.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        Text(c.pinyin, color = Color(0xFFB4560B), fontSize = 14.sp, fontWeight = FontWeight.Medium)
                        Text(c.zh, color = Color(0xFF1E1A2E), fontSize = 30.sp)
                    }
                }
            }
            if (p.en.isNotEmpty()) Text(p.en, color = Color(0xFF4A4560), fontSize = 14.sp)
            if (p.parts.isNotEmpty()) {
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    p.parts.forEach { part ->
                        Text("${part.zh}  ${part.en}", color = Color(0xFF3B2F6B), fontSize = 13.sp,
                            modifier = Modifier.background(Color(0x1F7C5CFF), RoundedCornerShape(10.dp))
                                .combinedClickable(onClick = { playClip(part.zh, 0.8f) }, onLongClick = { menu = MenuTarget(m.id, ChineseBit(part.zh, "")) })
                                .padding(horizontal = 8.dp, vertical = 3.dp))
                    }
                }
            }
            Row {
                TextButton(onClick = { playClip(p.zh) }) { Text("🔊 Play", color = Color(0xFF5B3FD9)) }
                TextButton(onClick = { playClip(p.zh, 0.6f) }) { Text("🐢 Slow", color = Color(0xFF5B3FD9)) }
            }
        }
    }

    /** Review: only the English shows; say the Chinese from memory, or tap "Show me". */
    @Composable
    private fun RecallCard(m: ChatMsg, p: Phrase) {
        Column(
            Modifier.fillMaxWidth().background(Color(0xF2FFF6E5), RoundedCornerShape(16.dp)).padding(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text("SAY IT IN CHINESE", color = Color(0xFF7C5CFF), fontSize = 12.sp, fontWeight = FontWeight.Bold)
            Text(p.en, color = Color(0xFF1E1A2E), fontSize = 24.sp, fontWeight = FontWeight.Medium, textAlign = TextAlign.Center)
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = { revealedIds[m.id] = true; revealed = true; playClip(p.zh) }) { Text("🙈 Show me", color = Color(0xFF5B3FD9)) }
                if (m.reviewLeft > 0) Text("· ${m.reviewLeft} more after this", color = Color(0xFF6E6787), fontSize = 13.sp)
            }
        }
    }

    /** The long-press menu for a message, or for one word in it. */
    @Composable
    private fun MessageMenu(m: ChatMsg) {
        val target = menu
        val open = target != null && target.msgId == m.id
        DropdownMenu(expanded = open, onDismissRequest = { menu = null }) {
            if (!open) return@DropdownMenu
            fun item(label: String, action: () -> Unit) =
                @Composable { DropdownMenuItem(text = { Text(label) }, onClick = { menu = null; action() }) }
            val w = target!!.word
            if (w != null) {
                Text("${w.zh}  ${w.pinyin}", fontSize = 18.sp, modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp))
                translations["w:${w.zh}"]?.let { Text(it, color = Color(0xFFBDB6D6), fontSize = 14.sp, modifier = Modifier.padding(horizontal = 16.dp)) }
                item("🔊 Play") { playClip(w.zh) }()
                item("🐢 Slow") { playClip(w.zh, 0.6f) }()
                item("🌐 Meaning") { translateWord(m.id, w) }()
                item("➕ Save to My Deck") { saveCard(w.zh) }()
                item("🎤 Practise this") { sendText("I want to practise saying 「${w.zh}」") }()
                item("❓ Explain") { sendText("What does 「${w.zh}」 mean, and how do I use it?") }()
                item("📋 Copy") { copy(w.zh) }()
            } else if (m.who == "tutor") {
                // The phrase card if there is one, else her longest Chinese sentence (punctuation inside kept).
                val chinese = m.phrase?.zh ?: Regex("[\\u4e00-\\u9fff][\\u4e00-\\u9fff，、！？。,]*").findAll(m.text)
                    .map { it.value.trimEnd('，', '、', '！', '？', '。', ',') }.maxByOrNull { it.length }
                item("🔊 Play") { playMessage(m) }()
                item("🌐 Translate") { translateMsg(m) }()
                if (chinese != null) item("➕ Save 「$chinese」 to My Deck") { saveCard(chinese) }()
                if (chinese != null) item("🎤 Practise 「$chinese」") { sendText("I want to practise saying 「$chinese」") }()
                item("❓ Explain this") { sendText("Can you explain what you just said word by word: \"${m.text}\"") }()
                item("📋 Copy") { copy(m.text) }()
            } else {
                myAudio[m.id]?.let { rec -> item("🎧 Replay my recording") { playMine(rec) }() }
                if (!m.attempt) item("✏️ How would a native say this?") { sendText("How would a native speaker say this: \"${m.text}\"") }()
                if (!m.attempt) item("🌐 Translate") { translateMsg(m) }()
                item("📋 Copy") { copy(if (m.attempt && m.check.isNotEmpty()) m.check.joinToString("") { it.zh } else m.text) }()
            }
        }
    }

    /** Small picture of one syllable's tone: the target shape (dashed) and the learner's pitch on top. */
    @Composable
    private fun ToneSketch(s: SyllableCheck, light: Boolean = false) {
        val col = when (s.toneOk) { true -> Color(0xFF9EE6B0); false -> Color(0xFFFF8A80); null -> Color(0xFFBDB6D6) }
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Canvas(Modifier.size(34.dp, 22.dp).padding(top = 2.dp)) {
                val w = size.width; val h = size.height
                if (s.shape.size >= 2) {
                    val path = Path()
                    s.shape.forEachIndexed { k, v ->
                        val x = w * k / (s.shape.size - 1); val y = h - (v - 1) / 4f * h
                        if (k == 0) path.moveTo(x, y) else path.lineTo(x, y)
                    }
                    drawPath(path, Color(0xCCFFFFFF), style = Stroke(width = 3f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 6f))))
                }
                if (s.curve.size >= 2) {
                    val path = Path()
                    s.curve.forEachIndexed { k, v ->
                        val x = w * k / (s.curve.size - 1); val y = (h / 2 - v / 12f * h).coerceIn(0f, h)
                        if (k == 0) path.moveTo(x, y) else path.lineTo(x, y)
                    }
                    drawPath(path, col, style = Stroke(width = 5f))
                } else if (s.shape.isEmpty()) {
                    drawCircle(Color(0xCCFFFFFF), radius = 3f, center = Offset(w / 2, h / 2))
                }
            }
            if (s.toneOk == false) {
                val hint = when (s.tone) { 1 -> "keep high"; 2 -> "rise"; 3 -> "go low"; 4 -> "drop"; else -> "" }
                Text(hint, color = col, fontSize = 10.sp, fontWeight = FontWeight.Bold)
            } else if (s.toneChanged) {
                Text("changes", color = Color(0xFFD9CCFF), fontSize = 10.sp)
            }
        }
    }

    // ---------- bottom controls ----------

    @Composable
    private fun RoundButton(label: String, on: Boolean = false, onClick: () -> Unit) {
        Box(
            Modifier.size(52.dp).background(if (on) Color(0xFF7C5CFF) else Color(0xB3000000), CircleShape).clickable(onClick = onClick),
            contentAlignment = Alignment.Center,
        ) { Text(label, fontSize = 22.sp) }
    }

    @Composable
    private fun Controls(tutor: Tutor) {
        val label = when (phase) {
            Phase.Listening -> if (handsFree) "Listening… just talk" else "Listening… let go when done"
            Phase.Thinking -> "${tutor.displayName} is thinking…"
            Phase.Speaking -> "${tutor.displayName} is talking"
            Phase.Idle -> when {
                handsFree -> "Hands-free is on"
                reviewOpen -> "Hold and say it in Chinese"
                currentPhrase != null -> "Hold to say it, or ask for something new"
                else -> "Hold and ask: how do I say…?"
            }
        }
        val color = if (phase == Phase.Listening) Color(0xFFE5484D) else Color(0xFF7C5CFF)
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(22.dp)) {
                RoundButton("⌨", on = typing) { typing = !typing }
                Box(
                    Modifier.size(76.dp).background(color, CircleShape).pointerInput(Unit) {
                        awaitEachGesture {
                            awaitFirstDown()
                            if (handsFree) { switchHandsFree(false); return@awaitEachGesture }
                            if (phase != Phase.Idle) return@awaitEachGesture
                            if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                                micPermission.launch(Manifest.permission.RECORD_AUDIO)
                                return@awaitEachGesture
                            }
                            phase = Phase.Listening
                            ears.start()
                            waitForUpOrCancellation()
                            phase = Phase.Thinking
                            scope.launch { learnerTurn(tutorNow) }
                        }
                    },
                    contentAlignment = Alignment.Center,
                ) { Text(if (handsFree) "👂" else "🎤", fontSize = 32.sp) }
                RoundButton("💡", on = ideas.isNotEmpty() || ideasLoading) { loadIdeas() }
            }
            Column(Modifier.padding(top = 6.dp), verticalArrangement = Arrangement.spacedBy(5.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Text(label, color = Color.White, fontWeight = FontWeight.Medium, fontSize = 14.sp,
                    modifier = Modifier.background(Color(0x99000000), RoundedCornerShape(10.dp)).padding(horizontal = 10.dp, vertical = 3.dp))
                Text(
                    if (handsFree) "● Hands-free" else "○ Hands-free",
                    color = if (handsFree) Color(0xFF9EE6B0) else Color(0xFFD9D3EE), fontSize = 13.sp,
                    modifier = Modifier.background(Color(0x99000000), RoundedCornerShape(10.dp))
                        .clickable { switchHandsFree(!handsFree) }.padding(horizontal = 10.dp, vertical = 3.dp),
                )
            }
            onPc?.let { pc ->
                if (!pc) Text("● Running on this phone (PC not reachable)", color = Color(0xFFFFD27A), fontSize = 11.sp)
            }
        }
    }

    @Composable
    private fun IdeasRow() {
        if (ideasLoading) {
            Text("💡 Thinking of ideas…", color = Color.White, fontSize = 14.sp,
                modifier = Modifier.background(Color(0xB3000000), RoundedCornerShape(10.dp)).padding(horizontal = 10.dp, vertical = 4.dp))
        }
        if (ideas.isNotEmpty()) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                ideas.forEach { idea ->
                    Text(idea, color = Color.White, fontSize = 15.sp,
                        modifier = Modifier.background(Color(0xE65B3FD9), RoundedCornerShape(14.dp)).clickable {
                            ideas = emptyList(); sendText("How do I say \"$idea\"?")
                        }.padding(horizontal = 12.dp, vertical = 6.dp))
                }
            }
        }
    }

    @Composable
    private fun TypeBox() {
        fun send() {
            val text = typed.trim()
            if (text.isEmpty() || phase != Phase.Idle) return
            typed = ""
            sendText(text)
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedTextField(
                value = typed, onValueChange = { typed = it }, singleLine = true,
                placeholder = { Text("How do I say… / type Chinese") },
                modifier = Modifier.weight(1f).background(Color(0xE6000000), RoundedCornerShape(12.dp)),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Send),
                keyboardActions = KeyboardActions(onSend = { send() }),
                colors = OutlinedTextFieldDefaults.colors(focusedTextColor = Color.White, unfocusedTextColor = Color.White),
            )
            RoundButton("➤") { send() }
        }
    }

    @Composable
    private fun DeckScreen() {
        BackHandler { showDeck = false }
        Column(Modifier.fillMaxSize().background(Color(0xFF1E1A2E)).pointerInput(Unit) {}.statusBarsPadding().navigationBarsPadding().padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("My Deck", color = Color.White, fontSize = 24.sp, fontWeight = FontWeight.Bold)
                Spacer(Modifier.weight(1f))
                TextButton(onClick = { showDeck = false }) { Text("Close", color = Color(0xFFBFAEFF)) }
            }
            Text(
                if (onPc == false) "Your deck lives on your PC; it isn't reachable right now."
                else if (deck.isEmpty()) "No phrases yet. Ask her how to say something and it lands here."
                else "${deck.size} phrase${if (deck.size == 1) "" else "s"}. Tap one to practise it, 🔊 to hear it.",
                color = Color(0xFFBDB6D6), fontSize = 13.sp, modifier = Modifier.padding(bottom = 8.dp),
            )
            if (deck.isNotEmpty()) TextButton(onClick = { startReview() }) { Text("▶ Review my phrases", color = Color(0xFFBFAEFF), fontSize = 16.sp) }
            LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(deck, key = { it.id }) { card ->
                    Row(
                        Modifier.fillMaxWidth().background(Color(0xFF2E2846), RoundedCornerShape(14.dp)).clickable { practise(card) }.padding(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(Modifier.weight(1f)) {
                            Text(card.phrase.zh, color = Color.White, fontSize = 24.sp)
                            Text(card.phrase.pinyin, color = Color(0xFFFFD27A), fontSize = 14.sp)
                            Text(card.phrase.en, color = Color(0xFFD9D3EE), fontSize = 14.sp)
                            Text(if (card.tries == 0) "Not tried yet" else "Best ${(card.best * 100).toInt()}% · ${card.tries} tries",
                                color = Color(0xFF9E96BD), fontSize = 12.sp)
                        }
                        TextButton(onClick = { playClip(card.phrase.zh) }) { Text("🔊", fontSize = 20.sp) }
                        TextButton(onClick = { deleteCard(card) }) { Text("✕", color = Color(0xFFFF8A80), fontSize = 18.sp) }
                    }
                }
            }
        }
    }

    // ---------- actions ----------

    /** Her opening line: from the PC (it remembers your deck and the chat), or a plain one on the phone. */
    private suspend fun hello(t: Tutor, loadChat: Boolean = false, switch: Boolean = false) = turnLock.withLock {
        error = ""
        try {
            if (usePc()) {
                phase = Phase.Thinking
                if (loadChat) messages = Engines.remote.chat()
                val r = Engines.remote.hello(t.displayName, switch)
                if (r.replaced.isNotEmpty()) messages = messages.filter { it.id != r.replaced }
                addMessages(r.messages, r.samples, r.sampleRate)
                play(r.line, r.samples, r.sampleRate)
            } else {
                val line = TutorLine("Hi, I'm ${t.displayName}! What words or sentences would you like to learn today? Just ask me in English.")
                history += Turn(false, asJson(line))
                messages += ChatMsg("local-" + System.nanoTime(), "tutor", line.say)
                speakLocally(line)
            }
        } catch (e: Throwable) {
            Log.e(TAG, "greeting failed", e)
            error = e.message ?: "Couldn't reach your PC."
            phase = Phase.Idle
        }
    }

    private fun sendText(text: String) {
        if (phase != Phase.Idle && phase != Phase.Listening) return
        if (handsFree && phase == Phase.Listening) ears.cancelListen()
        phase = Phase.Thinking
        scope.launch { learnerTurn(tutorNow, text) }
    }

    private suspend fun learnerTurn(tutor: Tutor, typedText: String? = null, injected: FloatArray? = null) = turnLock.withLock {
        try {
            error = ""
            val audio = injected ?: if (typedText == null) ears.stop() else null
            if (usePc()) {
                val r = Engines.remote.turn(tutor.displayName, audio, typedText, revealed)
                revealed = false
                if (r.heard.isEmpty()) return notHeard()
                r.messages.firstOrNull { it.who == "me" }?.let { me -> if (audio != null) myAudio[me.id] = audio }
                addMessages(r.messages, r.samples, r.sampleRate)
                play(r.line, r.samples, r.sampleRate)
            } else {
                val heard = typedText ?: ears.recognize(audio!!)
                if (heard.isEmpty()) return notHeard()
                messages += ChatMsg("local-" + System.nanoTime(), "me", heard)
                val reply = brain.reply(tutor.displayName, history, heard)
                history += Turn(true, heard)
                history += Turn(false, reply.raw.ifEmpty { asJson(reply) })
                messages += ChatMsg("local-" + System.nanoTime(), "tutor", reply.say, reply.verdict, reply.phrase, reply.focus,
                    words = chineseBits(reply.say))
                speakLocally(reply)
            }
        } catch (e: Throwable) {
            Log.e(TAG, "turn failed", e)
            error = e.message ?: "Something went wrong."
            phase = Phase.Idle
        }
    }

    private fun addMessages(new: List<ChatMsg>, samples: FloatArray, rate: Int) {
        new.lastOrNull { it.who == "tutor" }?.let { herAudio[it.id] = samples to rate }
        messages = messages + new.filter { n -> messages.none { it.id == n.id } }
    }

    private fun notHeard() {
        error = "I didn't catch that — hold the button while you speak."
        phase = Phase.Idle
    }

    private fun usePc(): Boolean = Engines.remote.reachable().also { onPc = it }

    private fun playMessage(m: ChatMsg) {
        val cached = herAudio[m.id]
        if (cached != null) {
            if (phase != Phase.Idle) return
            phase = Phase.Speaking
            scope.launch {
                try { avatar.speak(AvatarView.envelope(cached.first, cached.second), AvatarView.ENVELOPE_FPS); voice.play(cached.first, cached.second) }
                finally { phase = Phase.Idle }
            }
        } else playClip(m.text)
    }

    private fun translateMsg(m: ChatMsg) {
        if (onPc != true) { error = "Translating needs your PC."; return }
        translations[m.id] = "…"
        scope.launch {
            translations[m.id] = runCatching { Engines.remote.translate(m.text) }.getOrElse { "Couldn't translate right now." }
        }
    }

    private fun translateWord(msgId: String, w: ChineseBit) {
        if (onPc != true) { error = "Translating needs your PC."; return }
        scope.launch {
            val en = runCatching { Engines.remote.translate(w.zh) }.getOrElse { "Couldn't translate right now." }
            translations["w:${w.zh}"] = en
            toast("${w.zh} = $en")
        }
    }

    private fun saveCard(zh: String) {
        if (onPc != true) { error = "Your deck lives on your PC; it isn't reachable."; return }
        toast("Saving 「$zh」…")
        scope.launch {
            runCatching { Engines.remote.addCard(zh) }
                .onSuccess { toast(if (it) "Saved 「$zh」 to My Deck" else "「$zh」 is already in your deck") }
                .onFailure { error = it.message ?: "Couldn't save it." }
        }
    }

    private fun copy(text: String) {
        (getSystemService(CLIPBOARD_SERVICE) as ClipboardManager).setPrimaryClip(ClipData.newPlainText("Laoshi", text))
        toast("Copied")
    }

    private fun toast(text: String) = runOnUiThread { Toast.makeText(this, text, Toast.LENGTH_SHORT).show() }

    private fun startReview() {
        showDeck = false
        scope.launch {
            turnLock.withLock {
                try {
                    error = ""; phase = Phase.Thinking
                    val r = Engines.remote.review()
                    addMessages(r.messages, r.samples, r.sampleRate)
                    play(r.line, r.samples, r.sampleRate)
                } catch (e: Throwable) {
                    error = e.message ?: "Couldn't start the review."; phase = Phase.Idle
                }
            }
        }
    }

    private fun practise(card: Card) {
        showDeck = false
        scope.launch {
            turnLock.withLock {
                try {
                    error = ""; phase = Phase.Thinking
                    val r = Engines.remote.practise(card.id)
                    addMessages(r.messages, r.samples, r.sampleRate)
                    play(r.line, r.samples, r.sampleRate)
                } catch (e: Throwable) {
                    error = e.message ?: "Couldn't open that card."; phase = Phase.Idle
                }
            }
        }
    }

    private fun loadIdeas() {
        if (ideasLoading) return
        if (ideas.isNotEmpty()) { ideas = emptyList(); return }
        if (onPc != true) { error = "Ideas need your PC."; return }
        ideasLoading = true
        scope.launch {
            try { ideas = Engines.remote.ideas() } catch (e: Throwable) { error = e.message ?: "No ideas right now." }
            finally { ideasLoading = false }
        }
    }

    /** Hands-free: listen whenever she is quiet, send what was said after a pause, repeat. */
    private fun switchHandsFree(on: Boolean) {
        if (on && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            micPermission.launch(Manifest.permission.RECORD_AUDIO); return
        }
        handsFree = on
        if (!on) {
            ears.cancelListen(); handsFreeJob?.cancel(); handsFreeJob = null
            if (phase == Phase.Listening) phase = Phase.Idle
            return
        }
        handsFreeJob = scope.launch {
            var wasBusy = true
            while (handsFree) {
                if (phase != Phase.Idle || showDeck || typing || clipPending || menu != null) { wasBusy = true; delay(120); continue }
                if (wasBusy) { wasBusy = false; delay(350); continue }  // let her voice die away before listening
                phase = Phase.Listening
                val audio = ears.listen()
                if (audio == null || !handsFree) { if (phase == Phase.Listening) phase = Phase.Idle; continue }
                phase = Phase.Thinking
                learnerTurn(tutorNow, injected = audio)
            }
        }
    }

    private fun openDeck() {
        showDeck = true
        scope.launch { runCatching { if (usePc()) deck = Engines.remote.deck() }.onFailure { Log.w(TAG, "deck", it) } }
    }

    private fun deleteCard(card: Card) {
        scope.launch { runCatching { deck = Engines.remote.deleteCard(card.id) }.onFailure { error = it.message ?: "" } }
    }

    /** Plays one bit of Mandarin (a word, chunk or the phrase), at normal or slow speed. Cached, so repeats are instant. */
    private fun playClip(text: String, speed: Float = 1f) {
        if (handsFree && phase == Phase.Listening) {
            clipPending = true
            ears.cancelListen()
            scope.launch {
                repeat(40) { if (phase == Phase.Idle) return@repeat; delay(25) }
                if (phase == Phase.Idle) playClipNow(text, speed) else clipPending = false
            }
            return
        }
        if (phase != Phase.Idle) return
        clipPending = true
        playClipNow(text, speed)
    }

    private fun playClipNow(text: String, speed: Float) {
        phase = Phase.Speaking
        scope.launch {
            try {
                val key = "$text|$speed"
                val (samples, rate) = clipCache[key] ?: run {
                    if (onPc == true) Engines.remote.speak(text, speed).let { it.second to it.third }
                    else voice.synthesize(text, speed).let { it.samples to it.sampleRate }
                }.also { clipCache[key] = it }
                avatar.speak(AvatarView.envelope(samples, rate), AvatarView.ENVELOPE_FPS)
                voice.play(samples, rate)
            } catch (e: Throwable) {
                Log.w(TAG, "clip failed", e)
            } finally {
                phase = Phase.Idle
                clipPending = false
            }
        }
    }

    private fun playMine(rec: FloatArray) {
        if (phase != Phase.Idle) return
        phase = Phase.Speaking
        scope.launch { try { voice.play(rec, 16_000) } finally { phase = Phase.Idle } }
    }

    private fun asJson(line: TutorLine): String {
        val o = org.json.JSONObject().put("say", line.say)
        o.put("phrase", line.phrase?.let { org.json.JSONObject().put("zh", it.zh).put("en", it.en).put("pinyin", it.pinyin) } ?: org.json.JSONObject.NULL)
        return o.put("focus", line.focus).put("verdict", line.verdict).toString()
    }

    private fun speakLocally(line: TutorLine) {
        try {
            phase = Phase.Thinking
            val audio = voice.synthesize(line.say)
            play(line, audio.samples, audio.sampleRate)
        } catch (e: Throwable) {
            Log.e(TAG, "speak failed", e)
            error = e.message ?: "Voice failed."
            phase = Phase.Idle
        }
    }

    private fun play(line: TutorLine, samples: FloatArray, sampleRate: Int) {
        try {
            avatar.setMood(if (line.verdict == "correct") "happy" else "neutral")
            phase = Phase.Speaking
            avatar.speak(AvatarView.envelope(samples, sampleRate), AvatarView.ENVELOPE_FPS)
            voice.play(samples, sampleRate)
            avatar.setMood("happy")
        } finally {
            phase = Phase.Idle
        }
    }
}

/** One copy of each model for the whole app process (they are large). */
object Engines {
    lateinit var voice: Voice; private set
    lateinit var ears: Ears; private set
    lateinit var brain: Brain; private set
    lateinit var remote: Remote; private set
    val history = mutableListOf<Turn>()
    private var ready = false

    @Synchronized
    fun init(context: android.content.Context) {
        if (ready) return
        // Models live in the app's external files dir (adb push target until the in-app download exists).
        val models = context.getExternalFilesDir(null)!!
        voice = Voice(File(models, "kokoro"))
        ears = Ears(File(models, "sensevoice"))
        val prompt = context.assets.open("tutor_prompt.txt").bufferedReader().use { it.readText() }
        brain = Brain(File(models, "qwen.gguf"), prompt)
        remote = Remote(File(models, "server.json"))
        ready = true
    }
}
