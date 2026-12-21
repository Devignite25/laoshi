package org.laoshi.app.ui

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

/** The tutors: Karindou's 式神 Collection VRM models (CC0). */
enum class Tutor(val id: String, val displayName: String) {
  Vulpek("vulpek", "Vulpek"),
  Fleur("fleur", "Fleur"),
  Yueji("yueji", "Yuèji"),
}

/** WebView that renders the VRM tutor with three-vrm, entirely from app assets (carried over from v1). */
@SuppressLint("SetJavaScriptEnabled", "ViewConstructor")
class AvatarView(context: Context, private val onCrash: () -> Unit) : WebView(context) {
  private var pageReady = false
  private var pending: Tutor? = null

  init {
    setBackgroundColor(Color.TRANSPARENT)
    settings.javaScriptEnabled = true
    settings.allowFileAccess = false
    settings.allowContentAccess = false
    settings.cacheMode = android.webkit.WebSettings.LOAD_NO_CACHE // assets ship in the APK; never a stale copy
    clearCache(true)
    val assets = WebViewAssetLoader.Builder()
      .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(context))
      .build()
    webViewClient = object : WebViewClient() {
      override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? =
        assets.shouldInterceptRequest(request.url)

      // The 3D renderer runs in its own process and can be killed when memory runs low. Without this the
      // whole app is killed with it; with it, only the avatar goes, and a new one is made.
      override fun onRenderProcessGone(view: WebView, detail: android.webkit.RenderProcessGoneDetail): Boolean {
        Log.w("LaoshiAvatar", "renderer gone (crashed=${detail.didCrash()}); making a new avatar")
        release()
        onCrash()
        return true
      }
    }
    addJavascriptInterface(Bridge(), "Laoshi")
    loadUrl("https://appassets.androidplatform.net/assets/avatar/index.html")
  }

  private var released = false

  /** Frees the WebView (its memory and renderer process). Safe to call twice. */
  fun release() {
    if (released) return
    released = true
    (parent as? android.view.ViewGroup)?.removeView(this)
    destroy()
  }

  fun show(t: Tutor) {
    if (pageReady) js("setAvatar('${t.id}')") else pending = t
  }

  fun talk(on: Boolean) = js("talk($on)")

  /** While Gemma writes, draw fewer frames: she and the avatar share the graphics chip. */
  fun setBusy(on: Boolean) = js("setBusy($on)")

  private fun js(code: String) = post { if (!released) evaluateJavascript(code, null) }

  private inner class Bridge {
    @JavascriptInterface
    fun onEvent(msg: String) {
      Log.i("LaoshiAvatar", msg)
      post {
        if (msg == "page") {
          pageReady = true
          pending?.let { show(it) }
          pending = null
        }
      }
    }
  }
}
