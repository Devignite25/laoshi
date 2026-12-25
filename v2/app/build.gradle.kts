plugins {
  id("com.android.application")
  id("org.jetbrains.kotlin.plugin.compose")
}

android {
  namespace = "org.laoshi.app"
  compileSdk { version = release(37) { minorApiLevel = 1 } }

  defaultConfig {
    applicationId = "org.laoshi.app"
    minSdk = 31
    targetSdk = 37
    versionCode = 9
    versionName = "2.0.0-dev9"
    // Gemma's runtime (LiteRT-LM) needs 64-bit ARM; leaving out the other CPU types saves ~170 MB.
    ndk { abiFilters += listOf("arm64-v8a") }
  }

  buildTypes {
    release {
      isMinifyEnabled = false
      signingConfig = signingConfigs.getByName("debug")
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  buildFeatures {
    compose = true
    buildConfig = true
  }
  packaging {
    jniLibs {
      pickFirsts.add("**/liblitertlm_jni.so")
      // Only arm64 ships (abiFilters); sherpa-onnx's x86 build still carries its own ONNX Runtime, which clashes in the merge.
      excludes.add("lib/x86/libonnxruntime.so")
    }
  }
}

kotlin {
  compilerOptions {
    jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    // LiteRT-LM is built with a newer Kotlin than the Compose compiler plugin here; Gallery does the same.
    freeCompilerArgs.add("-Xskip-metadata-version-check")
  }
}

dependencies {
  val composeBom = platform("androidx.compose:compose-bom:2026.12.00")
  implementation(composeBom)
  implementation("androidx.compose.ui:ui")
  implementation("androidx.compose.foundation:foundation")
  implementation("androidx.compose.material3:material3")
  implementation("androidx.compose.material:material-icons-extended")
  implementation("androidx.activity:activity-compose:1.10.1")
  implementation("androidx.webkit:webkit:1.14.0")
  implementation("com.github.houbb:pinyin:0.4.0") // Apache-2.0, word-aware pinyin (as in v1)
  implementation("androidx.core:core-ktx:1.15.0")
  implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
  implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
  implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
  // On-device Gemma runtime (Apache-2.0), the same library Google AI Edge Gallery uses.
  implementation("com.google.ai.edge.litertlm:litertlm-android:0.21.0")
  // Runs our tone model (MIT).
  implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
  // Speech-to-text (SenseVoice) and the speech detector (Silero VAD): sherpa-onnx v2.0.4, Apache-2.0, from
  // github.com/k2-fsa/sherpa-onnx/releases (sha256 0a8a733a…3975087). This build has ONNX Runtime linked inside, so it
  // can't clash with the tone judge's own ONNX Runtime above.
  implementation(files("libs/sherpa-onnx-static-link-onnxruntime-2.0.4.aar"))
}
