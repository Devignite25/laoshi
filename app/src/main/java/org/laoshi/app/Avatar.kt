package org.laoshi.app

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Color
import android.util.Log
import android.webkit.JavascriptInterface
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.webkit.WebViewAssetLoader
import kotlin.math.sqrt

enum class Tutor(val id: String, val displayName: String) {
    Vulpek("vulpek", "Vulpek"),
    Fleur("fleur", "Fleur"),
    Yueji("yueji", "Yuèji"),
}

/** WebView that renders the VRM tutor with three-vrm, entirely from app assets. */
@SuppressLint("SetJavaScriptEnabled")
class AvatarView(context: Context, private val listener: (String) -> Unit) : WebView(context) {
    private var pageReady = false
    private var pendingTutor: Tutor? = null

    init {
        setBackgroundColor(Color.TRANSPARENT)
        settings.javaScriptEnabled = true
        settings.allowFileAccess = false
        settings.allowContentAccess = false
        // Assets ship inside the APK; never serve a stale cached copy after an update.
        settings.cacheMode = android.webkit.WebSettings.LOAD_NO_CACHE
        clearCache(true)
        val assets = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(context))
            .build()
        webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? =
                assets.shouldInterceptRequest(request.url)
        }
        setWebContentsDebuggingEnabled(true)
        webChromeClient = object : android.webkit.WebChromeClient() {
            override fun onConsoleMessage(m: android.webkit.ConsoleMessage): Boolean {
                Log.i("LaoshiAvatarJS", "${m.messageLevel()} ${m.message()} @${m.sourceId()}:${m.lineNumber()}")
                return true
            }
        }
        addJavascriptInterface(Bridge(), "Laoshi")
        loadUrl("https://appassets.androidplatform.net/assets/avatar/index.html")
    }

    fun show(tutor: Tutor) {
        if (pageReady) js("setAvatar('${tutor.id}')") else pendingTutor = tutor
    }

    fun speak(envelope: FloatArray, fps: Int) =
        js("speak([${envelope.joinToString(",") { "%.3f".format(it) }}], $fps)")

    fun setMood(mood: String) = js("setMood('$mood')")

    private fun js(code: String) = post { evaluateJavascript(code, null) }

    private inner class Bridge {
        @JavascriptInterface
        fun onEvent(msg: String) {
            Log.i("LaoshiAvatar", msg)
            post {
                if (msg == "page") {
                    pageReady = true
                    pendingTutor?.let { show(it) }
                    pendingTutor = null
                }
                listener(msg)
            }
        }
    }

    companion object {
        const val ENVELOPE_FPS = 30

        /** Loudness per frame, normalised so the loudest frame is ~1. */
        fun envelope(samples: FloatArray, sampleRate: Int, fps: Int = ENVELOPE_FPS): FloatArray {
            val win = sampleRate / fps
            val frames = (samples.size + win - 1) / win
            val rms = FloatArray(frames) { f ->
                var sum = 0.0
                val start = f * win
                val end = minOf(samples.size, start + win)
                for (i in start until end) sum += samples[i] * samples[i]
                sqrt(sum / maxOf(1, end - start)).toFloat()
            }
            val peak = rms.maxOrNull()?.takeIf { it > 1e-4f } ?: return rms
            return FloatArray(frames) { i ->
                val v = rms[i] / peak
                if (v < 0.08f) 0f else v
            }
        }
    }
}
