package lk.sinhaline.app;

import android.content.res.Configuration;
import android.graphics.Color;
import android.os.Bundle;
import androidx.activity.EdgeToEdge;
import androidx.activity.SystemBarStyle;
import com.getcapacitor.BridgeActivity;
import com.getcapacitor.PluginHandle;
import lk.sinhaline.app.live.LiveAudioDiarizerPlugin;
import lk.sinhaline.app.stt.SinhalineOfflineSttPlugin;
import lk.sinhaline.app.translate.SinhalineOfflineTranslatePlugin;
import lk.sinhaline.app.tts.SinhalineTtsPlugin;

public class MainActivity extends BridgeActivity {

    private void syncSystemBars() {
        int nightModeFlags =
                getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;
        boolean isDark = nightModeFlags == Configuration.UI_MODE_NIGHT_YES;
        SystemBarStyle statusBarStyle =
                isDark
                        ? SystemBarStyle.dark(Color.TRANSPARENT)
                        : SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT);
        SystemBarStyle navBarStyle =
                isDark
                        ? SystemBarStyle.dark(Color.TRANSPARENT)
                        : SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT);
        EdgeToEdge.enable(this, statusBarStyle, navBarStyle);
        if (getWindow() != null) {
            getWindow()
                    .getDecorView()
                    .setBackgroundColor(isDark ? Color.BLACK : Color.parseColor("#F8F9FB"));
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        registerPlugin(SinhalineOfflineSttPlugin.class);
        registerPlugin(SinhalineOfflineTranslatePlugin.class);
        registerPlugin(SinhalineTtsPlugin.class);
        registerPlugin(LiveAudioDiarizerPlugin.class);
        super.onCreate(savedInstanceState);
        syncSystemBars();
    }

    @Override
    public void onConfigurationChanged(Configuration newConfig) {
        super.onConfigurationChanged(newConfig);
        syncSystemBars();
    }

    private void forwardTrimMemory(int level) {
        OfflineModelCoordinator.INSTANCE.onTrimMemory(level);
        if (getBridge() == null) {
            return;
        }
        PluginHandle sttHandle = getBridge().getPlugin("SinhalineOfflineStt");
        if (sttHandle != null && sttHandle.getInstance() instanceof SinhalineOfflineSttPlugin sttPlugin) {
            sttPlugin.onTrimMemory(level);
        }
        PluginHandle translateHandle = getBridge().getPlugin("SinhalineOfflineTranslate");
        if (translateHandle != null && translateHandle.getInstance() instanceof SinhalineOfflineTranslatePlugin translatePlugin) {
            translatePlugin.onTrimMemory(level);
        }
        PluginHandle liveHandle = getBridge().getPlugin("LiveAudioDiarizer");
        if (liveHandle != null && liveHandle.getInstance() instanceof LiveAudioDiarizerPlugin livePlugin) {
            livePlugin.onTrimMemory(level);
        }
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        forwardTrimMemory(level);
    }

    @Override
    public void onLowMemory() {
        super.onLowMemory();
        forwardTrimMemory(TRIM_MEMORY_BACKGROUND);
    }
}
