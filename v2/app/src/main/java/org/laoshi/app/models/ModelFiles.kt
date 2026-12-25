package org.laoshi.app.models

import android.app.DownloadManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.net.Uri
import java.io.File
import java.security.MessageDigest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.laoshi.app.BuildConfig

/**
 * A model file the app downloads once. Pinned to a commit, and checked against its SHA-256 after download,
 * so every install runs exactly the same bytes.
 */
data class ModelFile(
  val name: String,
  val url: String,
  val sizeBytes: Long,
  val sha256: String,
  val label: String,
  val note: String = "",
)

/** Where a download stands, as Android's download service reports it. */
data class DownloadState(val done: Long, val total: Long, val status: Int, val reason: Int) {
  val waitingForWifi get() = status == DownloadManager.STATUS_PAUSED && reason == DownloadManager.PAUSED_QUEUED_FOR_WIFI
  val waitingForNetwork get() = status == DownloadManager.STATUS_PAUSED && reason == DownloadManager.PAUSED_WAITING_FOR_NETWORK
}

object ModelFiles {
  val GEMMA = ModelFile(
    name = "gemma-4-E2B-it.litertlm",
    url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/" +
      "6e5c4f1e395deb959c494953478fa5cec4b8008f/gemma-4-E2B-it.litertlm",
    sizeBytes = 2_588_147_712L,
    sha256 = "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c",
    label = "Gemma 4 E2B",
    note = "Fast. Fine for most phones (6 GB+ memory).",
  )

  val GEMMA_E4B = ModelFile(
    name = "gemma-4-E4B-it.litertlm",
    url = "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/" +
      "28299f30ee4d43294517a4ac93abd6163412f07f/gemma-4-E4B-it.litertlm",
    sizeBytes = 3_659_530_240L,
    sha256 = "0b2a8980ce155fd97673d8e820b4d29d9c7d99b8fa6806f425d969b145bd52e0",
    label = "Gemma 4 E4B",
    note = "Smarter, about half as fast. Best on phones with 12 GB memory; may struggle on 8 GB.",
  )

  /** Our own tone model (run-a4, int8): the pronunciation judge. Hosted as a GitHub release of this project. */
  val TONE = ModelFile(
    name = "laoshi-tone-a4.int8.onnx",
    url = "https://github.com/Devignite25/laoshi/releases/download/tone-a4/laoshi-tone-a4.int8.onnx",
    sizeBytes = 317_589_142L,
    sha256 = "9092c21e90feb3afefc32752a294de2b6fc941be7f04b02b595bd006bf3c9751",
    label = "Tone judge",
    note = "Listens to you say a phrase and checks each tone. 318 MB.",
  )

  /**
   * Laoshi's ears: SenseVoice Small (FunASR, int8 export by sherpa-onnx) turns your voice into text, Mandarin and
   * English mixed. Its word list and the speech detector ship inside the app (assets/ears).
   */
  val EARS = ModelFile(
    name = "sensevoice-small-2024-07-17.int8.onnx",
    url = "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/" +
      "2365baeacb507f821a0c8120fcee3d484dba7a07/model.int8.onnx",
    sizeBytes = 239_233_841L,
    sha256 = "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    label = "Laoshi's ears",
    note = "Turns what you say into text, in English, Chinese or both, on the phone. 239 MB.",
  )

  /** The tutor brains the user can pick from, smallest first. */
  val BRAINS = listOf(GEMMA, GEMMA_E4B)

  /** Everything the app may download. */
  val ALL = BRAINS + TONE + EARS

  private fun prefs(ctx: Context) = ctx.getSharedPreferences("models", 0)

  fun dir(ctx: Context): File = File(ctx.getExternalFilesDir(null), "models").apply { mkdirs() }

  /** Debug builds only: a copy pushed with adb to /data/local/tmp/laoshi is used in place of a download. */
  private fun devCopy(m: ModelFile): File? =
    if (!BuildConfig.DEBUG) null
    else File("/data/local/tmp/laoshi", m.name).takeIf { it.canRead() && it.length() == m.sizeBytes }

  private fun downloaded(ctx: Context, m: ModelFile) = File(dir(ctx), m.name)

  /** A download counts only once its SHA-256 has been checked (recorded with the file's size and time). */
  private fun stamp(f: File) = "${f.length()}:${f.lastModified()}"

  private fun verifiedFile(ctx: Context, m: ModelFile): File? =
    downloaded(ctx, m).takeIf { it.exists() && it.length() == m.sizeBytes && prefs(ctx).getString("ok:${m.name}", null) == stamp(it) }

  fun file(ctx: Context, m: ModelFile): File = verifiedFile(ctx, m) ?: devCopy(m) ?: downloaded(ctx, m)

  fun isReady(ctx: Context, m: ModelFile): Boolean = verifiedFile(ctx, m) != null || devCopy(m) != null

  /** Memory the phone reports, in GB (an "8 GB" phone reports about 7.5). */
  fun phoneMemoryGb(ctx: Context): Double {
    val mi = android.app.ActivityManager.MemoryInfo()
    ctx.getSystemService(android.app.ActivityManager::class.java).getMemoryInfo(mi)
    return mi.totalMem / 1e9
  }

  fun onWifi(ctx: Context): Boolean {
    val cm = ctx.getSystemService(ConnectivityManager::class.java)
    val caps = cm.getNetworkCapabilities(cm.activeNetwork) ?: return false
    return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) || caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
  }

  // ---------- downloads, through Android's own download service ----------
  // It keeps going when the app is closed, resumes after dropped connections, shows progress in the
  // notification bar, and can wait for Wi-Fi. Part of Android itself: no Google services needed.

  private fun dm(ctx: Context) = ctx.getSystemService(DownloadManager::class.java)

  /** The running download's id for [m], if any. */
  fun downloadId(ctx: Context, m: ModelFile): Long? = prefs(ctx).getLong("dl:${m.name}", -1).takeIf { it >= 0 }

  // ---------- room on the phone ----------

  /** Space kept free on top of a download, so the phone itself doesn't run out. */
  private const val SPARE_BYTES = 300_000_000L

  /** Free space where the models are saved. */
  fun freeBytes(ctx: Context): Long = dir(ctx).usableSpace

  /**
   * How many more bytes the phone must free before [m] can be downloaded (0: there's room). Counts the room that
   * other downloads still running will take, and the old copy of [m] that a new download replaces.
   */
  fun spaceShort(ctx: Context, m: ModelFile): Long {
    val stillComing = ALL.filter { it != m }.sumOf { o ->
      val st = state(ctx, o) ?: return@sumOf 0L
      if (st.status == DownloadManager.STATUS_SUCCESSFUL || st.status == DownloadManager.STATUS_FAILED) 0L
      else (o.sizeBytes - st.done.coerceAtLeast(0)).coerceAtLeast(0)
    }
    val freedByReplacing = downloaded(ctx, m).takeIf { it.exists() }?.length() ?: 0L
    return (m.sizeBytes + SPARE_BYTES + stillComing - freeBytes(ctx) - freedByReplacing).coerceAtLeast(0)
  }

  /** "2.6 GB", "640 MB". */
  fun size(bytes: Long): String = if (bytes >= 1_000_000_000L) "%.1f GB".format(bytes / 1e9) else "%.0f MB".format(bytes / 1e6)

  /** Starts downloading [m]; Wi-Fi only unless [mobileData]. Replaces any earlier download of it. */
  fun startDownload(ctx: Context, m: ModelFile, mobileData: Boolean) {
    cancelDownload(ctx, m)
    downloaded(ctx, m).delete()
    val req = DownloadManager.Request(Uri.parse(m.url))
      .setTitle("Laoshi: ${m.label}")
      .setDescription("%s, %.1f GB, downloaded once".format(when (m) { TONE -> "The tone judge"; EARS -> "Laoshi's ears"; else -> "The tutor's brain" }, m.sizeBytes / 1e9))
      .setDestinationInExternalFilesDir(ctx, "models", m.name)
      .setAllowedOverMetered(mobileData)
      .setAllowedOverRoaming(false)
      .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE)
    val id = dm(ctx).enqueue(req)
    prefs(ctx).edit().putLong("dl:${m.name}", id).putBoolean("metered:${m.name}", mobileData).remove("ok:${m.name}").apply()
  }

  /** Whether the running download of [m] may use mobile data. */
  fun mobileDataAllowed(ctx: Context, m: ModelFile) = prefs(ctx).getBoolean("metered:${m.name}", false)

  fun cancelDownload(ctx: Context, m: ModelFile) {
    downloadId(ctx, m)?.let { dm(ctx).remove(it) }
    prefs(ctx).edit().remove("dl:${m.name}").apply()
  }

  fun state(ctx: Context, m: ModelFile): DownloadState? {
    val id = downloadId(ctx, m) ?: return null
    dm(ctx).query(DownloadManager.Query().setFilterById(id)).use { c ->
      if (!c.moveToFirst()) return null
      fun long(col: String) = c.getLong(c.getColumnIndexOrThrow(col))
      fun int(col: String) = c.getInt(c.getColumnIndexOrThrow(col))
      return DownloadState(
        done = long(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR),
        total = long(DownloadManager.COLUMN_TOTAL_SIZE_BYTES).takeIf { it > 0 } ?: m.sizeBytes,
        status = int(DownloadManager.COLUMN_STATUS),
        reason = int(DownloadManager.COLUMN_REASON),
      )
    }
  }

  /**
   * After the download service finishes: checks size and SHA-256 (about half a minute for 2.6 GB). A file that
   * doesn't match is deleted, never used.
   */
  suspend fun verify(ctx: Context, m: ModelFile, progress: (Float) -> Unit): Boolean = withContext(Dispatchers.IO) {
    val f = downloaded(ctx, m)
    prefs(ctx).edit().remove("dl:${m.name}").apply()
    if (!f.exists() || f.length() != m.sizeBytes) {
      f.delete()
      return@withContext false
    }
    val md = MessageDigest.getInstance("SHA-256")
    val buf = ByteArray(1 shl 20)
    var read = 0L
    f.inputStream().use { input ->
      while (true) {
        val n = input.read(buf)
        if (n < 0) break
        md.update(buf, 0, n)
        read += n
        if (read % (64L shl 20) < n) progress(read.toFloat() / m.sizeBytes)
      }
    }
    val hex = md.digest().joinToString("") { "%02x".format(it) }
    if (hex != m.sha256) {
      f.delete()
      return@withContext false
    }
    prefs(ctx).edit().putString("ok:${m.name}", stamp(f)).apply()
    true
  }

  /** A full-size file from before checks existed (or an interrupted check): needs verifying before use. */
  fun needsCheck(ctx: Context, m: ModelFile): Boolean =
    downloaded(ctx, m).let { it.exists() && it.length() == m.sizeBytes } && verifiedFile(ctx, m) == null && downloadId(ctx, m) == null

  fun delete(ctx: Context, m: ModelFile) {
    cancelDownload(ctx, m)
    downloaded(ctx, m).delete()
    prefs(ctx).edit().remove("ok:${m.name}").apply()
  }
}
