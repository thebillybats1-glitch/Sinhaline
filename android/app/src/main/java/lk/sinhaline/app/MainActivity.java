package lk.sinhaline.app;

import android.os.Bundle;
import androidx.activity.EdgeToEdge;
import com.getcapacitor.BridgeActivity;
import com.getcapacitor.PluginHandle;
import lk.sinhaline.app.stt.SinhalineOfflineSttPlugin;
import lk.sinhaline.app.translate.SinhalineOfflineTranslatePlugin;
import lk.sinhaline.app.tts.SinhalineTtsPlugin;

public class MainActivity extends BridgeActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        registerPlugin(SinhalineOfflineSttPlugin.class);
        registerPlugin(SinhalineOfflineTranslatePlugin.class);
        registerPlugin(SinhalineTtsPlugin.class);
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
    }

    private void forwardTrimMemory(int level) {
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
