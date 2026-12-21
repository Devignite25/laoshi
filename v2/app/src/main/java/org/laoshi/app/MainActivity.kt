package org.laoshi.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.core.content.ContextCompat
import org.laoshi.app.ui.ChatViewModel
import org.laoshi.app.ui.LaoshiApp
import org.laoshi.app.ui.DeepPurple
import org.laoshi.app.ui.Orange
import org.laoshi.app.ui.Purple

class MainActivity : ComponentActivity() {
  private val vm: ChatViewModel by viewModels()
  /** What to do once the microphone permission is granted (first mic tap asks, then carries on). */
  private var afterMic: (() -> Unit)? = null
  private val micPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
    val then = afterMic
    afterMic = null
    if (granted) then?.invoke()
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    setContent {
      MaterialTheme(colorScheme = darkColorScheme(primary = Orange, secondary = Purple, surface = DeepPurple, background = DeepPurple)) {
        LaoshiApp(vm, withMic = { action ->
          if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            action()
          } else {
            afterMic = action
            micPermission.launch(Manifest.permission.RECORD_AUDIO)
          }
        })
      }
    }
  }
}
