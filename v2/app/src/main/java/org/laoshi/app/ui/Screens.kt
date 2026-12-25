package org.laoshi.app.ui

import androidx.compose.foundation.background
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.widget.Toast
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.filled.Bookmarks
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Lightbulb
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.font.FontWeight
import org.laoshi.app.data.ChatMsg
import org.laoshi.app.text.Chinese
import org.laoshi.app.text.Word
import org.laoshi.app.text.Phrase
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.material3.OutlinedButton
import org.laoshi.app.judge.Verdict
import org.laoshi.app.judge.Tones
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.filled.Settings
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.key
import androidx.compose.runtime.produceState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.ui.draw.clip
import org.laoshi.app.R
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import org.laoshi.app.models.ModelFiles

// Brand colours, sampled from the app icon (art/icon-source.png).
val Purple = Color(0xFF943FFB)
val DeepPurple = Color(0xFF230B43)
val Orange = Color(0xFFFE8703)
private val Bg = Brush.verticalGradient(listOf(Color(0xFF2A0F55), DeepPurple))
// See-through bubbles so the tutor shows behind the chat.
private val Mine = Color(0xE06A2FD6)
private val Hers = Color(0xD0341A63)

@Composable
fun LaoshiApp(vm: ChatViewModel, withMic: (() -> Unit) -> Unit) {
  val ctx = LocalContext.current
  var avatarLife by remember { mutableStateOf(0) } // bumped when the avatar's renderer dies, to make a new one
  val avatar = remember(avatarLife) { AvatarView(ctx) { avatarLife++ } }
  LaunchedEffect(avatar, vm.tutor) { avatar.show(vm.tutor) }
  LaunchedEffect(avatar, vm.talking) { avatar.talk(vm.talking) }
  LaunchedEffect(avatar, vm.busy) { avatar.setBusy(vm.busy) }
  val lifecycle = androidx.lifecycle.compose.LocalLifecycleOwner.current.lifecycle
  DisposableEffect(avatar, lifecycle) {
    val obs = androidx.lifecycle.LifecycleEventObserver { _, ev ->
      when (ev) {
        androidx.lifecycle.Lifecycle.Event.ON_PAUSE -> avatar.onPause()
        androidx.lifecycle.Lifecycle.Event.ON_RESUME -> avatar.onResume()
        else -> {}
      }
    }
    lifecycle.addObserver(obs)
    onDispose {
      lifecycle.removeObserver(obs)
      avatar.release() // a WebView left alive leaks its memory and its renderer
    }
  }
  Box(Modifier.fillMaxSize().background(Bg)) {
    if (vm.phase == Phase.READY) {
      // She stands full-screen behind the conversation, just for show.
      key(avatar) { AndroidView(factory = { avatar }, modifier = Modifier.fillMaxSize()) }
    }
    Box(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding()) {
      when (vm.phase) {
        Phase.READY -> ChatScreen(vm, withMic)
        else -> SetupScreen(vm)
      }
    }
  }
}

@Composable
private fun SetupScreen(vm: ChatViewModel) {
  Column(
    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(24.dp),
    verticalArrangement = Arrangement.Center,
    horizontalAlignment = Alignment.CenterHorizontally,
  ) {
    Image(painterResource(R.drawable.logo), contentDescription = "Laoshi", modifier = Modifier.size(140.dp))
    Spacer(Modifier.height(12.dp))
    Text("Laoshi", fontSize = 28.sp, color = Color.White)
    Text("老师 · your Mandarin tutor", fontSize = 16.sp, color = Color(0xFFD1C4E9))
    Spacer(Modifier.height(32.dp))
    when (vm.phase) {
      Phase.NEED_MODEL -> {
        Text(
          "Laoshi runs entirely on your phone, so nothing you say or type ever leaves it. " +
            "First, pick a brain for your tutor and download it (once). The download carries on if you leave the app.",
          color = Color.White, textAlign = TextAlign.Center,
        )
        Spacer(Modifier.height(16.dp))
        BrainList(vm)
      }
      Phase.LOADING -> {
        CircularProgressIndicator()
        Spacer(Modifier.height(16.dp))
        Text(vm.status, color = Color(0xFFD1C4E9))
      }
      Phase.ERROR -> {
        Text(vm.status, color = Color(0xFFEF9A9A), textAlign = TextAlign.Center)
        Spacer(Modifier.height(16.dp))
        Button(onClick = { vm.recover() }) { Text("Go back to a brain that works") }
      }
      Phase.READY -> {}
    }
  }
}

/** The tutor brains: download, pause, use, delete. */
@Composable
fun BrainList(vm: ChatViewModel) {
  Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
    for (m in ModelFiles.BRAINS) {
      val inUse = m == vm.brain && vm.phase == Phase.READY
      val ready = vm.isReady(m)
      val dl = vm.downloads[m.name]
      Column(
        Modifier.fillMaxWidth()
          .background(if (inUse) Color(0xFF4A2590) else Color(0xFF341A63), RoundedCornerShape(12.dp))
          .padding(12.dp)
      ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
          Text(m.label, color = Color.White, fontSize = 18.sp, modifier = Modifier.weight(1f))
          Text("%.1f GB".format(m.sizeBytes / 1e9), color = Color(0xFFD1C4E9), fontSize = 14.sp)
        }
        Text(m.note, color = Color(0xFFD1C4E9), fontSize = 13.sp)
        if (m == ModelFiles.GEMMA_E4B && vm.phoneGb < 11) {
          Text(
            "Your phone has %.0f GB of memory: E4B may be slow or fail to start. Try it; you can switch back.".format(vm.phoneGb + 0.5),
            color = Orange, fontSize = 13.sp,
          )
        }
        Spacer(Modifier.height(6.dp))
        val wait = vm.waiting[m.name]
        when {
          inUse -> Text("✓ In use", color = Orange)
          dl != null || wait != null -> {
            LinearProgressIndicator(progress = { dl ?: 0f }, modifier = Modifier.fillMaxWidth())
            Row(verticalAlignment = Alignment.CenterVertically) {
              Text(
                wait ?: "%.2f of %.2f GB".format((dl ?: 0f) * m.sizeBytes / 1e9, m.sizeBytes / 1e9),
                color = Color(0xFFD1C4E9), fontSize = 13.sp, modifier = Modifier.weight(1f),
              )
              if (wait?.startsWith("Checking") != true) TextButton(onClick = { vm.cancelDownload(m) }) { Text("Cancel") }
            }
            if (wait == "Waiting for Wi-Fi") {
              TextButton(onClick = { vm.download(m, mobileData = true) }) { Text("Use mobile data instead") }
            }
          }
          ready -> Row {
            Button(onClick = { vm.use(m); vm.showBrains = false }, enabled = !vm.busy) { Text("Use") }
            Spacer(Modifier.size(8.dp))
            TextButton(onClick = { vm.deleteModel(m) }) { Text("Delete") }
          }
          else -> {
            val short = vm.spaceShort(m)
            Text(
            if (short > 0) "Needs ${ModelFiles.size(m.sizeBytes)}, your phone has ${ModelFiles.size(vm.freeSpace())} free: free up ${ModelFiles.size(short)} more first (Android Settings → Storage)."
            else "Needs ${ModelFiles.size(m.sizeBytes)} · ${ModelFiles.size(vm.freeSpace())} free on this phone",
            color = if (short > 0) Orange else Color(0xFFD1C4E9), fontSize = 13.sp,
          )
            Button(onClick = { vm.download(m) }) { Text("Download (Wi-Fi)") }
          }
        }
      }
    }
    if (vm.downloadNote.isNotEmpty()) Text(vm.downloadNote, color = Orange, fontSize = 13.sp)
  }
}

/** What a long-press menu is open on: a whole message, or one word in it. */
private data class MenuTarget(val msgId: Long, val word: Word? = null)

@Composable
private fun ChatScreen(vm: ChatViewModel, withMic: (() -> Unit) -> Unit) {
  var input by remember { mutableStateOf("") }
  var menu by remember { mutableStateOf<MenuTarget?>(null) }
  val list = rememberLazyListState()
  val ctx = LocalContext.current
  LaunchedEffect(vm.messages.size) {
    if (vm.messages.isNotEmpty()) list.animateScrollToItem(vm.messages.lastIndex)
  }
  LaunchedEffect(vm.messages.lastOrNull()?.text?.length) {
    // While she types, keep the end in view without animating every chunk.
    if (vm.busy && vm.messages.isNotEmpty()) list.scrollToItem(vm.messages.lastIndex, Int.MAX_VALUE / 2)
  }
  LaunchedEffect(vm.toast) {
    vm.toast?.let { Toast.makeText(ctx, it, Toast.LENGTH_SHORT).show(); vm.toast = null }
  }
  if (vm.showBrains) SettingsDialog(vm)
  if (vm.showDeck) {
    DeckScreen(vm, practise = { zh, en -> withMic { vm.tryPhrase(zh, en) } })
    return
  }
  val actions = BubbleActions(
    vm = vm,
    copy = { text ->
      // Wait for the menu popup to close: it holds the focus, and Android refuses clipboard writes without it.
      android.os.Handler(android.os.Looper.getMainLooper()).postDelayed({
        (ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager).setPrimaryClip(ClipData.newPlainText("Laoshi", text))
        vm.toast = "Copied"
      }, 250)
    },
    openMenu = { menu = it },
    practise = { zh, en -> withMic { vm.tryPhrase(zh, en) } },
  )
  Column(Modifier.fillMaxSize().imePadding()) {
    Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
      Image(painterResource(R.drawable.logo), contentDescription = null, modifier = Modifier.size(34.dp).clip(CircleShape))
      Spacer(Modifier.size(8.dp))
      Text("Laoshi", color = Color.White, fontSize = 20.sp, modifier = Modifier.weight(1f))
      FilterChip(selected = vm.autoSpeak, onClick = { vm.autoSpeak = !vm.autoSpeak }, label = { Text("Voice") })
      IconButton(onClick = { vm.showDeck = true }) { Icon(Icons.Filled.Bookmarks, "My Deck", tint = Color.White) }
      IconButton(onClick = { vm.showBrains = true }) { Icon(Icons.Filled.Settings, "Settings", tint = Color.White) }
    }
    Text(vm.status, color = Color(0xFFB39DDB), fontSize = 12.sp, modifier = Modifier.padding(horizontal = 12.dp))
    LazyColumn(
      Modifier.weight(1f).fillMaxWidth().padding(horizontal = 10.dp), state = list,
      verticalArrangement = Arrangement.spacedBy(8.dp), contentPadding = PaddingValues(vertical = 8.dp),
    ) {
      items(vm.messages, key = { it.id }) { m ->
        Box {
          if (m.fromUser) MyBubble(m, vm.translations[m.id], actions) else TutorBubble(m, vm.translations[m.id], actions)
          MessageMenu(m, menu, onClose = { menu = null }, actions)
        }
      }
    }
    vm.trial?.let { TrialPanel(vm, it, again = { withMic { vm.tryPhrase(it.zh, it.en) } }) }
    IdeasRow(vm)
    if (vm.listening || vm.heard.isNotEmpty() || vm.handsFree) {
      Column(
        Modifier.padding(horizontal = 14.dp, vertical = 4.dp)
          .background(Color(0x99000000), RoundedCornerShape(8.dp)).padding(horizontal = 8.dp, vertical = 4.dp)
      ) {
        Text(
          when {
            vm.listening && vm.heard.isNotEmpty() -> vm.heard
            vm.listening -> if (vm.handsFree) "Listening… just talk (English, 中文 or both)" else "Listening… tap 🎤 when you're done"
            vm.heard.isNotEmpty() -> vm.heard
            vm.busy -> "Hands-free · she's thinking"
            vm.talking -> "Hands-free · she's talking, then it's your turn"
            else -> "Hands-free · starting the mic…"
          },
          color = Orange,
        )
        // How loud the mic hears you: if this bar doesn't move when you talk, the mic isn't getting your voice.
        if (vm.listening) {
          LinearProgressIndicator(progress = { vm.micLevel }, modifier = Modifier.fillMaxWidth().padding(top = 4.dp), color = Orange)
        }
      }
    }
    Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
      FilterChip(
        selected = vm.handsFree,
        onClick = { if (vm.handsFree) vm.switchHandsFree(false) else withMic { vm.switchHandsFree(true) } },
        label = { Text("Hands-free") },
      )
      Spacer(Modifier.weight(1f))
      IconButton(onClick = { vm.loadIdeas() }) {
        Icon(Icons.Filled.Lightbulb, "Ideas", tint = if (vm.ideas.isNotEmpty() || vm.ideasLoading) Orange else Color.White)
      }
    }
    Row(Modifier.fillMaxWidth().padding(start = 4.dp, end = 4.dp, bottom = 8.dp), verticalAlignment = Alignment.CenterVertically) {
      IconButton(onClick = { withMic { vm.toggleListening { vm.send(it) } } }) {
        Icon(Icons.Filled.Mic, "Speak", tint = if (vm.listening) Orange else Color.White)
      }
      OutlinedTextField(
        value = input,
        onValueChange = { input = it },
        modifier = Modifier.weight(1f),
        placeholder = { Text("How do I say… / type Chinese") },
        maxLines = 4,
      )
      if (vm.busy) {
        IconButton(onClick = { vm.stopReply() }) { Icon(Icons.Filled.Stop, "Stop", tint = Color.White) }
      } else {
        IconButton(onClick = {
          vm.send(input)
          input = ""
        }) { Icon(Icons.AutoMirrored.Filled.Send, "Send", tint = Color.White) }
      }
    }
  }
}

private class BubbleActions(
  val vm: ChatViewModel,
  val copy: (String) -> Unit,
  val openMenu: (MenuTarget) -> Unit,
  val practise: (zh: String, en: String) -> Unit,
)

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun MyBubble(m: ChatMsg, translation: String?, a: BubbleActions) {
  Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.CenterEnd) {
    Column(
      Modifier.widthIn(max = 310.dp)
        .background(Mine, RoundedCornerShape(18.dp, 18.dp, 4.dp, 18.dp))
        .combinedClickable(onClick = {}, onLongClick = { a.openMenu(MenuTarget(m.id)) })
        .padding(horizontal = 14.dp, vertical = 9.dp)
    ) {
      Text(m.text, color = Color.White, fontSize = 17.sp)
      translation?.let { Text(it, color = Color(0xFFDCD0FF), fontSize = 14.sp, fontStyle = FontStyle.Italic) }
    }
  }
}

@OptIn(ExperimentalFoundationApi::class, ExperimentalLayoutApi::class)
@Composable
private fun TutorBubble(m: ChatMsg, translation: String?, a: BubbleActions) {
  // Cards and word chips only once the reply is complete, worked out off the UI thread (pinyin lookup is not free).
  val streaming = a.vm.busy && m.id == a.vm.messages.lastOrNull()?.id
  val parts by produceState(Pair(emptyList<Phrase>(), emptyList<Word>()), m.text, streaming) {
    value = if (streaming || m.text.isEmpty()) Pair(emptyList(), emptyList()) else withContext(Dispatchers.Default) {
      val phrases = Chinese.phrases(m.text)
      val inCards = phrases.joinToString("") { it.zh }
      Pair(phrases, Chinese.words(Chinese.display(m.text)).filter { w -> !inCards.contains(w.zh) })
    }
  }
  val (phrases, words) = parts
  Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.CenterStart) {
    Column(
      Modifier.widthIn(max = 330.dp)
        .background(Hers, RoundedCornerShape(18.dp, 18.dp, 18.dp, 4.dp))
        .combinedClickable(onClick = {}, onLongClick = { a.openMenu(MenuTarget(m.id)) })
        .padding(horizontal = 14.dp, vertical = 10.dp),
      verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
      Text(Chinese.display(m.text).ifEmpty { "…" }, color = Color.White, fontSize = 17.sp, lineHeight = 24.sp)
      translation?.let { Text(it, color = Color(0xFFD1C4E9), fontSize = 14.sp, fontStyle = FontStyle.Italic) }
      phrases.forEach { p -> PhraseCard(m, p, a) }
      if (words.isNotEmpty()) {
        // Every other Chinese word she used: tap to hear it, hold for more.
        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
          words.forEach { w ->
            Column(
              Modifier.background(Color(0x40943FFB), RoundedCornerShape(10.dp))
                .combinedClickable(onClick = { a.vm.speaker.speak(w.zh, 0.75f) }, onLongClick = { a.openMenu(MenuTarget(m.id, w)) })
                .padding(horizontal = 8.dp, vertical = 3.dp),
              horizontalAlignment = Alignment.CenterHorizontally,
            ) {
              Text(w.pinyin, color = Orange, fontSize = 12.sp)
              Text(w.zh, color = Color.White, fontSize = 19.sp)
            }
          }
        }
      }
    }
  }
}

/** The phrase she is teaching, as in v1: pinyin over each character, the meaning, and Play / Slow / Save. */
@OptIn(ExperimentalFoundationApi::class, ExperimentalLayoutApi::class)
@Composable
private fun PhraseCard(m: ChatMsg, p: Phrase, a: BubbleActions) {
  val cells = remember(p) { Chinese.syllables(p.zh, p.pinyin) }
  Column(
    Modifier.fillMaxWidth().background(Color(0xF2FFF6E5), RoundedCornerShape(16.dp))
      .clickable { a.vm.speaker.speak(p.zh) }.padding(10.dp),
    horizontalAlignment = Alignment.CenterHorizontally,
    verticalArrangement = Arrangement.spacedBy(2.dp),
  ) {
    FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp, Alignment.CenterHorizontally)) {
      cells.forEach { (zh, py) ->
        Column(
          Modifier.combinedClickable(
            onClick = { a.vm.speaker.speak(zh, 0.7f) },
            onLongClick = { a.openMenu(MenuTarget(m.id, Word(zh, py))) },
          ).padding(horizontal = 2.dp),
          horizontalAlignment = Alignment.CenterHorizontally,
        ) {
          Text(py, color = Color(0xFFB4560B), fontSize = 14.sp, fontWeight = FontWeight.Medium)
          Text(zh, color = Color(0xFF1E1A2E), fontSize = 30.sp)
        }
      }
    }
    if (p.en.isNotEmpty()) Text(p.en, color = Color(0xFF4A4560), fontSize = 14.sp, textAlign = TextAlign.Center)
    FlowRow(horizontalArrangement = Arrangement.Center) {
      TextButton(onClick = { a.vm.speaker.speak(p.zh) }) { Text("🔊 Play", color = Color(0xFF5B3FD9)) }
      TextButton(onClick = { a.vm.speaker.speak(p.zh, 0.5f) }) { Text("🐢 Slow", color = Color(0xFF5B3FD9)) }
      TextButton(onClick = { a.practise(p.zh, p.en) }) { Text("🎤 Say it", color = Color(0xFF5B3FD9)) }
      TextButton(onClick = { a.vm.saveCard(p.zh, p.pinyin, p.en) }) { Text("➕ Save", color = Color(0xFF5B3FD9)) }
    }
  }
}

/** The long-press menu for a message, or for one word in it (the same actions as v1). */
@Composable
private fun MessageMenu(m: ChatMsg, target: MenuTarget?, onClose: () -> Unit, a: BubbleActions) {
  val vm = a.vm
  val open = target != null && target.msgId == m.id
  DropdownMenu(expanded = open, onDismissRequest = onClose, containerColor = Color(0xFF2A1450)) {
    if (!open) return@DropdownMenu
    @Composable
    fun item(label: String, action: () -> Unit) =
      DropdownMenuItem(text = { Text(label, color = Color.White) }, onClick = { onClose(); action() })
    val w = target!!.word
    when {
      w != null -> {
        Text("${w.zh}  ${w.pinyin}", fontSize = 20.sp, color = Color.White, modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp))
        vm.meanings[w.zh]?.let { Text(it, color = Color(0xFFD1C4E9), fontSize = 14.sp, modifier = Modifier.padding(horizontal = 16.dp)) }
        item("🔊 Play") { vm.speaker.speak(w.zh) }
        item("🐢 Slow") { vm.speaker.speak(w.zh, 0.5f) }
        item("🌐 Meaning") { vm.meaning(w) { en -> vm.toast = if (en.isEmpty()) "Couldn't look it up" else "${w.zh} = $en" } }
        item("➕ Save to My Deck") { vm.saveCard(w.zh) }
        item("🎤 Say it (tone check)") { a.practise(w.zh, vm.meanings[w.zh] ?: "") }
        item("❓ Explain") { vm.send("What does 「${w.zh}」 mean, and how do I use it?") }
        item("📋 Copy") { a.copy(w.zh) }
      }
      !m.fromUser -> {
        val shown = Chinese.display(m.text)
        // The phrases she tagged; if she tagged none, her longest Chinese sentence.
        val phrases = Chinese.phrases(m.text).ifEmpty {
          listOfNotNull(Chinese.mainPhrase(shown)?.let { Phrase(it, "", "") })
        }
        item("🔊 Play") { vm.speaker.speak(m.text) }
        item("🐢 Slow") { vm.speaker.speak(m.text, 0.55f) }
        item(if (m.id in vm.translations) "🌐 Hide translation" else "🌐 Translate") { vm.translate(m) }
        phrases.take(2).forEach { p -> item("➕ Save 「${p.zh}」 to My Deck") { vm.saveCard(p.zh, p.pinyin, p.en) } }
        phrases.take(2).forEach { p -> item("🎤 Say 「${p.zh}」 (tone check)") { a.practise(p.zh, p.en) } }
        item("❓ Explain this") { vm.send("Can you explain what you just said, word by word: \"$shown\"") }
        item("📋 Copy") { a.copy(shown) }
      }
      else -> {
        item("✏️ How would a native say this?") { vm.send("How would a native speaker say this: \"${m.text}\"") }
        item(if (m.id in vm.translations) "🌐 Hide translation" else "🌐 Translate") { vm.translate(m) }
        if (Chinese.hasChinese(m.text)) item("🔊 Play") { vm.speaker.speak(m.text) }
        if (Chinese.hasChinese(m.text)) item("➕ Save to My Deck") { vm.saveCard(Chinese.mainPhrase(m.text) ?: m.text) }
        item("📋 Copy") { a.copy(m.text) }
      }
    }
  }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun IdeasRow(vm: ChatViewModel) {
  if (vm.ideasLoading) {
    Text(
      "💡 Thinking of ideas…", color = Color.White, fontSize = 14.sp,
      modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp)
        .background(Color(0xB3000000), RoundedCornerShape(10.dp)).padding(horizontal = 10.dp, vertical = 4.dp),
    )
  }
  if (vm.ideas.isNotEmpty()) {
    FlowRow(
      Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 4.dp),
      horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
      verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
      vm.ideas.forEach { idea ->
        Text(
          idea, color = Color.White, fontSize = 15.sp,
          modifier = Modifier.background(Color(0xE6943FFB), RoundedCornerShape(14.dp))
            .clickable { vm.send("How do I say \"$idea\"?") }
            .padding(horizontal = 12.dp, vertical = 6.dp),
        )
      }
    }
  }
}

@Composable
private fun DeckScreen(vm: ChatViewModel, practise: (String, String) -> Unit) {
  Column(Modifier.fillMaxSize().background(Color(0xF0180A33)).padding(16.dp)) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      Text("My Deck", color = Color.White, fontSize = 24.sp, fontWeight = FontWeight.Bold, modifier = Modifier.weight(1f))
      TextButton(onClick = { vm.showDeck = false }) { Text("Close") }
    }
    if (vm.deck.isEmpty()) {
      Text(
        "Nothing saved yet. Hold any message or word in the chat and pick \"Save to My Deck\".",
        color = Color(0xFFD1C4E9), modifier = Modifier.padding(top = 24.dp),
      )
    } else {
      TextButton(onClick = { vm.review() }) { Text("▶ Review my phrases (${vm.deck.size})", fontSize = 16.sp) }
      vm.trial?.let { TrialPanel(vm, it, again = { practise(it.zh, it.en) }) }
      LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        items(vm.deck, key = { it.zh }) { c ->
          Row(
            Modifier.fillMaxWidth().background(Color(0xFF341A63), RoundedCornerShape(12.dp)).padding(12.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Column(Modifier.weight(1f)) {
              Text(c.zh, color = Color.White, fontSize = 24.sp)
              Text(c.pinyin, color = Orange, fontSize = 14.sp)
              if (c.en.isNotEmpty()) Text(c.en, color = Color(0xFFD1C4E9), fontSize = 14.sp)
            }
            IconButton(onClick = { vm.speaker.speak(c.zh) }) { Icon(Icons.AutoMirrored.Filled.VolumeUp, "Play", tint = Color.White) }
            IconButton(onClick = { practise(c.zh, c.en) }) { Icon(Icons.Filled.Mic, "Say it", tint = Orange) }
            IconButton(onClick = { vm.deleteCard(c) }) { Icon(Icons.Filled.Close, "Delete", tint = Color(0xFFFF8A80)) }
          }
        }
      }
    }
  }
}

@Composable
private fun SettingsDialog(vm: ChatViewModel) {
  AlertDialog(
    onDismissRequest = { vm.showBrains = false },
    confirmButton = { TextButton(onClick = { vm.showBrains = false }) { Text("Done") } },
    title = { Text("Settings") },
    text = {
      Column(Modifier.verticalScroll(rememberScrollState())) {
        Text("Tutor", color = Color.White, fontSize = 16.sp)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
          for (t in Tutor.entries) {
            FilterChip(selected = t == vm.tutor, onClick = { vm.pickTutor(t) }, label = { Text(t.displayName) })
          }
        }
        Spacer(Modifier.height(12.dp))
        Text("Brain", color = Color.White, fontSize = 16.sp)
        Spacer(Modifier.height(6.dp))
        BrainList(vm)
        Spacer(Modifier.height(12.dp))
        Text("Listening", color = Color.White, fontSize = 16.sp)
        Spacer(Modifier.height(6.dp))
        ModelCard(vm, ModelFiles.EARS, vm.ears.installed(), "ears")
        Spacer(Modifier.height(12.dp))
        Text("Pronunciation", color = Color.White, fontSize = 16.sp)
        Spacer(Modifier.height(6.dp))
        ModelCard(vm, ModelFiles.TONE, vm.judge.installed(), "tone judge")
        Spacer(Modifier.height(8.dp))
        Text("Downloads keep going while you chat.", fontSize = 13.sp, color = Color(0xFFD1C4E9))
        TextButton(onClick = { vm.switchAccel(); vm.showBrains = false }, enabled = !vm.busy) {
          Text(if (vm.accel == org.laoshi.app.engine.Accel.GPU) "Run on CPU instead of GPU" else "Run on GPU")
        }
        TextButton(onClick = { vm.newChat(); vm.showBrains = false }, enabled = !vm.busy) { Text("Start a new chat (deck is kept)") }
        VoiceLogButton()
      }
    },
    containerColor = DeepPurple,
  )
}

private val Good = Color(0xFF66BB6A)
private val ToneOff = Color(0xFFFFA726)
private val Missed = Color(0xFFEF5350)

/** A try at saying a phrase: listening, then each character colored by how it went, with what to fix. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun TrialPanel(vm: ChatViewModel, t: Trial, again: () -> Unit) {
  Column(
    Modifier.fillMaxWidth().padding(horizontal = 10.dp, vertical = 4.dp)
      .background(Color(0xF2241046), RoundedCornerShape(16.dp)).padding(12.dp),
    verticalArrangement = Arrangement.spacedBy(6.dp),
  ) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      Text(
        when (t.stage) {
          TrialStage.LISTENING -> "🎤 Say it now…"
          TrialStage.JUDGING -> "Checking your tones…"
          TrialStage.DONE -> t.result!!.let { r -> if (r.right == r.marks.size) "🎉 All ${r.marks.size} right!" else "${r.right} of ${r.marks.size} right" }
          TrialStage.FAILED -> "Practice"
        },
        color = Color.White, fontSize = 17.sp, fontWeight = FontWeight.Medium, modifier = Modifier.weight(1f),
      )
      IconButton(onClick = { vm.closeTrial() }) { Icon(Icons.Filled.Close, "Close", tint = Color.White) }
    }
    val marks = t.result?.marks
    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
      t.targets.forEachIndexed { i, tg ->
        val mk = marks?.getOrNull(i)
        val color = when (mk?.verdict) {
          Verdict.RIGHT -> Good
          Verdict.TONE -> ToneOff
          Verdict.MISSED -> Missed
          null -> Color.White
        }
        Column(
          Modifier.clickable { vm.speaker.speak(tg.zh, 0.7f) }.padding(horizontal = 2.dp),
          horizontalAlignment = Alignment.CenterHorizontally,
        ) {
          Text(Tones.marked(tg.sound, tg.tone), color = if (mk == null) Orange else color, fontSize = 15.sp)
          Text(tg.zh, color = color, fontSize = 32.sp)
        }
      }
    }
    if (t.en.isNotEmpty()) Text(t.en, color = Color(0xFFD1C4E9), fontSize = 14.sp)
    when (t.stage) {
      TrialStage.LISTENING -> {
        LinearProgressIndicator(progress = { vm.micLevel }, modifier = Modifier.fillMaxWidth(), color = Orange)
        Text("It stops by itself when you finish.", color = Color(0xFFB39DDB), fontSize = 13.sp)
      }
      TrialStage.JUDGING -> LinearProgressIndicator(modifier = Modifier.fillMaxWidth(), color = Orange)
      TrialStage.DONE -> {
        marks!!.filter { it.verdict != Verdict.RIGHT }.take(4).forEach { mk ->
          val want = Tones.marked(mk.target.sound, mk.target.tone)
          Text(
            if (mk.verdict == Verdict.TONE) {
              "${mk.target.zh} $want: you said ${Tones.marked(mk.heardSound!!, mk.heardTone!!)}, a ${Tones.toneName(mk.heardTone)}. It's a ${Tones.toneName(mk.target.tone)}."
            } else {
              "${mk.target.zh} $want: I didn't hear it clearly" + (mk.heardSound?.let { s -> " (sounded like ${Tones.marked(s, mk.heardTone ?: 5)})" } ?: "") + "."
            },
            color = if (mk.verdict == Verdict.TONE) ToneOff else Missed, fontSize = 14.sp,
          )
        }
        Text(
          "Heard: " + t.result!!.heard.joinToString(" ") { (s, tn) -> Tones.marked(s, tn) }.ifEmpty { "nothing clear" },
          color = Color(0xFF9E8FC0), fontSize = 12.sp,
        )
      }
      TrialStage.FAILED -> {
        Text(t.note, color = Color(0xFFFFCC80), fontSize = 14.sp)
        if (!vm.judge.installed()) ModelCard(vm, ModelFiles.TONE, false, "tone judge")
      }
    }
    FlowRow(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
      if (t.stage == TrialStage.LISTENING) {
        TextButton(onClick = { vm.finishTry() }) { Text("✓ Done") }
      } else if (t.stage != TrialStage.JUDGING && vm.judge.installed()) {
        TextButton(onClick = again) { Text("🎤 Try again") }
      }
      TextButton(onClick = { vm.speaker.speak(t.zh) }) { Text("🔊 Hear it") }
      TextButton(onClick = { vm.speaker.speak(t.zh, 0.5f) }) { Text("🐢 Slow") }
      if (t.audio != null && t.stage != TrialStage.LISTENING) TextButton(onClick = { vm.playMine() }) { Text("🔁 Hear me") }
    }
  }
}

/** A model download (the ears, the tone judge): status, progress, and the button. [noteWord] picks out its notes. */
@Composable
private fun ModelCard(vm: ChatViewModel, m: org.laoshi.app.models.ModelFile, installed: Boolean, noteWord: String) {
  val dl = vm.downloads[m.name]
  val wait = vm.waiting[m.name]
  Column(Modifier.fillMaxWidth().background(Color(0xFF341A63), RoundedCornerShape(12.dp)).padding(12.dp)) {
    Row(verticalAlignment = Alignment.CenterVertically) {
      Text(m.label, color = Color.White, fontSize = 18.sp, modifier = Modifier.weight(1f))
      Text("%.0f MB".format(m.sizeBytes / 1e6), color = Color(0xFFD1C4E9), fontSize = 14.sp)
    }
    Text(m.note, color = Color(0xFFD1C4E9), fontSize = 13.sp)
    Spacer(Modifier.height(6.dp))
    when {
      dl != null || wait != null -> {
        LinearProgressIndicator(progress = { dl ?: 0f }, modifier = Modifier.fillMaxWidth())
        Row(verticalAlignment = Alignment.CenterVertically) {
          Text(
            wait ?: "%.0f of %.0f MB".format((dl ?: 0f) * m.sizeBytes / 1e6, m.sizeBytes / 1e6),
            color = Color(0xFFD1C4E9), fontSize = 13.sp, modifier = Modifier.weight(1f),
          )
          if (wait?.startsWith("Checking") != true) TextButton(onClick = { vm.cancelDownload(m) }) { Text("Cancel") }
        }
        if (wait == "Waiting for Wi-Fi") TextButton(onClick = { vm.download(m, mobileData = true) }) { Text("Use mobile data instead") }
      }
      installed -> Text("✓ Installed", color = Orange)
      else -> {
        val short = vm.spaceShort(m)
        Text(
            if (short > 0) "Needs ${ModelFiles.size(m.sizeBytes)}, your phone has ${ModelFiles.size(vm.freeSpace())} free: free up ${ModelFiles.size(short)} more first (Android Settings → Storage)."
            else "Needs ${ModelFiles.size(m.sizeBytes)} · ${ModelFiles.size(vm.freeSpace())} free on this phone",
            color = if (short > 0) Orange else Color(0xFFD1C4E9), fontSize = 13.sp,
          )
        if (vm.onWifi()) Button(onClick = { vm.download(m) }) { Text("Download") }
        else {
          Text("You're not on Wi-Fi right now.", color = Color(0xFFD1C4E9), fontSize = 13.sp)
          Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { vm.download(m, mobileData = true) }) { Text("Use mobile data") }
            OutlinedButton(onClick = { vm.download(m) }) { Text("Wait for Wi-Fi") }
          }
        }
      }
    }
    if (vm.downloadNote.isNotEmpty() && (vm.downloadNote.contains(m.label) || vm.downloadNote.contains(noteWord))) {
      Text(vm.downloadNote, color = Orange, fontSize = 13.sp)
    }
  }
}

/** Shown on the start after a crash: what went wrong, to copy and send. Stays on the phone otherwise. */
@Composable
fun CrashScreen(report: String, onContinue: () -> Unit) {
  val ctx = LocalContext.current
  Column(Modifier.fillMaxSize().background(DeepPurple).systemBarsPadding().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
    Text("Laoshi crashed last time", color = Color.White, fontSize = 22.sp, fontWeight = FontWeight.Bold)
    Text("Sorry! Copy this and send it to whoever is fixing the app. It's only the error, none of your chats.", color = Color(0xFFD1C4E9))
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
      Button(onClick = {
        (ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager).setPrimaryClip(ClipData.newPlainText("Laoshi crash", report))
        Toast.makeText(ctx, "Copied", Toast.LENGTH_SHORT).show()
      }) { Text("Copy") }
      OutlinedButton(onClick = onContinue) { Text("Open Laoshi") }
    }
    Text(
      report, color = Color(0xFFFFCC80), fontSize = 11.sp, lineHeight = 14.sp,
      modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()),
    )
  }
}

/** Settings → Voice log: the recent mic / voice / hands-free events, to copy when something doesn't work. */
@Composable
private fun VoiceLogButton() {
  var open by remember { mutableStateOf(false) }
  val ctx = LocalContext.current
  TextButton(onClick = { open = true }) { Text("Voice log (for fixing mic problems)") }
  if (!open) return
  val text = remember { org.laoshi.app.speech.VoiceLog.text().ifEmpty { "Nothing yet: use the mic or hands-free first." } }
  AlertDialog(
    onDismissRequest = { open = false },
    confirmButton = {
      TextButton(onClick = {
        (ctx.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager)
          .setPrimaryClip(ClipData.newPlainText("Laoshi voice log", "Laoshi ${org.laoshi.app.BuildConfig.VERSION_NAME}\n$text"))
        Toast.makeText(ctx, "Copied", Toast.LENGTH_SHORT).show()
      }) { Text("Copy") }
    },
    dismissButton = { TextButton(onClick = { open = false }) { Text("Close") } },
    title = { Text("Voice log") },
    text = {
      Text(text, fontSize = 11.sp, lineHeight = 14.sp, color = Color(0xFFD1C4E9), modifier = Modifier.verticalScroll(rememberScrollState()))
    },
    containerColor = DeepPurple,
  )
}
