# Add project specific ProGuard rules here.
# You can control the set of applied configuration files using the
# proguardFiles setting in build.gradle.
#
# For more details, see
#   http://developer.android.com/guide/developing/tools/proguard.html

# If your project uses WebView with JS, uncomment the following
# and specify the fully qualified class name to the JavaScript interface
# class:
#-keepclassmembers class fqcn.of.javascript.interface.for.webview {
#   public *;
#}

# Uncomment this to preserve the line number information for
# debugging stack traces.
#-keepattributes SourceFile,LineNumberTable

# Keep Capacitor custom plugin methods, activity callbacks, and whisper.cpp JNI bridge
-keep class lk.sinhaline.app.stt.SinhalineOfflineSttPlugin { *; }
-keep class lk.sinhaline.app.translate.SinhalineOfflineTranslatePlugin { *; }
-keep class lk.sinhaline.app.translate.NativeTranslateBackend { *; }
-keep class lk.sinhaline.app.tts.SinhalineTtsPlugin { *; }
-keep class lk.sinhaline.app.live.LiveAudioDiarizerPlugin { *; }
-keep class lk.sinhaline.app.stt.WhisperNativeBridge {
    native <methods>;
    public *;
}

# Keep prebuilt ONNX Runtime, sherpa-onnx, and LiteRT-LM JNI classes/methods
-keep class ai.onnxruntime.** { *; }
-keep class com.k2fsa.sherpa.onnx.** { *; }
-keep class com.google.ai.edge.litertlm.** { *; }
-keep class lk.sinhaline.app.OfflineModelCoordinator { *; }
-keep class lk.sinhaline.app.translate.LiteRtLmTranslateBackend { *; }
-keep class lk.sinhaline.app.translate.ColomboSlangFtsStore { *; }
