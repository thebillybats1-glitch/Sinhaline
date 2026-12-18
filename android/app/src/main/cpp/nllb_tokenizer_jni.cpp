#include <jni.h>
#include <android/log.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#if defined(SINHALINE_HAS_SP_LITE) && SINHALINE_HAS_SP_LITE
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <memory>
#include <string_view>

#include "sentencepiece_lite.h"
#endif

#define LOG_TAG "SinhalineNllbTok"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

// Verified NLLB-200-distilled-600M special-token contract (tools/nllb/phase_c/TOKENIZER_DECISION_REPORT.md)
constexpr int32_t NLLB_BOS_ID = 0;
constexpr int32_t NLLB_PAD_ID = 1;
constexpr int32_t NLLB_EOS_ID = 2;
constexpr int32_t NLLB_UNK_ID = 3;
constexpr int32_t NLLB_FAIRSEQ_OFFSET = 1;
constexpr int32_t NLLB_ENG_LATN_ID = 256047;
constexpr int32_t NLLB_SIN_SINH_ID = 256153;
constexpr int32_t NLLB_LANG_TOKEN_START = 256001;

constexpr int32_t RAW_SP_UNK_ID = 0;
constexpr int32_t RAW_SP_BOS_ID = 1;
constexpr int32_t RAW_SP_EOS_ID = 2;
constexpr int32_t RAW_SP_MAX_ID = 255999;

int32_t resolveLangId(const std::string& lang) {
    if (lang == "sin_Sinh" || lang == "si") return NLLB_SIN_SINH_ID;
    if (lang == "eng_Latn" || lang == "en") return NLLB_ENG_LATN_ID;
    return -1;
}

std::string jstringToUtf8(JNIEnv* env, jstring value) {
    if (value == nullptr) return "";
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(value, chars);
    return out;
}

#if defined(SINHALINE_HAS_SP_LITE) && SINHALINE_HAS_SP_LITE
struct TokenizerHandle {
    void* mapAddr = MAP_FAILED;
    size_t mapLen = 0;
    std::unique_ptr<sentencepiece::lite::SentencePieceLiteProcessor> processor;
    std::mutex mutex;

    ~TokenizerHandle() {
        processor.reset();
        if (mapAddr != MAP_FAILED && mapLen > 0) {
            munmap(mapAddr, mapLen);
            mapAddr = MAP_FAILED;
            mapLen = 0;
        }
    }
};
#endif

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_lk_sinhaline_app_translate_NllbTokenizerBridge_nativeIsCompiled(
    JNIEnv* /*env*/,
    jclass /*clazz*/) {
#if defined(SINHALINE_HAS_SP_LITE) && SINHALINE_HAS_SP_LITE
    return JNI_TRUE;
#else
    return JNI_FALSE;
#endif
}

JNIEXPORT jlong JNICALL
Java_lk_sinhaline_app_translate_NllbTokenizerBridge_nativeLoad(
    JNIEnv* env,
    jclass /*clazz*/,
    jstring modelPath) {
    const std::string path = jstringToUtf8(env, modelPath);
    if (path.empty()) {
        LOGE("nativeLoad called with empty modelPath");
        return 0L;
    }

#if defined(SINHALINE_HAS_SP_LITE) && SINHALINE_HAS_SP_LITE
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        LOGE("Failed to open SentencePiece Lite model file: %s", path.c_str());
        return 0L;
    }

    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        LOGE("Failed to stat SentencePiece Lite model file: %s", path.c_str());
        close(fd);
        return 0L;
    }

    const size_t fileSize = static_cast<size_t>(st.st_size);
    void* mapped = mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) {
        LOGE("mmap failed for SentencePiece Lite model file: %s (%zu bytes)", path.c_str(), fileSize);
        return 0L;
    }

    auto* handle = new TokenizerHandle();
    handle->mapAddr = mapped;
    handle->mapLen = fileSize;
    handle->processor = std::make_unique<sentencepiece::lite::SentencePieceLiteProcessor>(
        std::string_view(static_cast<const char*>(mapped), fileSize));

    const auto status = handle->processor->status();
    if (status != sentencepiece::lite::StatusCode::kOk) {
        LOGE("SentencePiece Lite failed to init %s: status=%d", path.c_str(), static_cast<int>(status));
        delete handle;
        return 0L;
    }
    LOGI("Loaded SentencePiece Lite tokenizer (mmap) from %s (%zu bytes, vocab=%zu)",
         path.c_str(), fileSize, handle->processor->vocab_size());
    return reinterpret_cast<jlong>(handle);
#else
    LOGE("SentencePiece Lite (SINHALINE_HAS_SP_LITE) is not compiled into this APK build.");
    return 0L;
#endif
}

JNIEXPORT void JNICALL
Java_lk_sinhaline_app_translate_NllbTokenizerBridge_nativeClose(
    JNIEnv* /*env*/,
    jclass /*clazz*/,
    jlong handlePtr) {
#if defined(SINHALINE_HAS_SP_LITE) && SINHALINE_HAS_SP_LITE
    if (handlePtr != 0L) {
        auto* handle = reinterpret_cast<TokenizerHandle*>(handlePtr);
        delete handle;
    }
#else
    (void)handlePtr;
#endif
}

JNIEXPORT jintArray JNICALL
Java_lk_sinhaline_app_translate_NllbTokenizerBridge_nativeEncode(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handlePtr,
    jstring text,
    jstring srcLang,
    jint maxLength) {
    const std::string langStr = jstringToUtf8(env, srcLang);
    const int32_t srcLangId = resolveLangId(langStr);
    if (srcLangId < 0) {
        LOGE("Unsupported source language code for NLLB tokenizer: %s", langStr.c_str());
        return nullptr;
    }

#if defined(SINHALINE_HAS_SP_LITE) && SINHALINE_HAS_SP_LITE
    if (handlePtr == 0L) {
        LOGE("nativeEncode called with null tokenizer handle");
        return nullptr;
    }
    auto* handle = reinterpret_cast<TokenizerHandle*>(handlePtr);
    const std::string inputUtf8 = jstringToUtf8(env, text);

    std::vector<int> rawIds;
    {
        std::lock_guard<std::mutex> lock(handle->mutex);
        const auto status = handle->processor->Encode(inputUtf8, &rawIds);
        if (status != sentencepiece::lite::StatusCode::kOk) {
            LOGE("SentencePiece Lite Encode failed: status=%d", static_cast<int>(status));
            return nullptr;
        }
    }

    const size_t maxContentTokens = maxLength > 2 ? static_cast<size_t>(maxLength - 2) : 0;
    const size_t contentCount = rawIds.size() < maxContentTokens ? rawIds.size() : maxContentTokens;

    std::vector<jint> nllbIds;
    nllbIds.reserve(contentCount + 2);
    nllbIds.push_back(srcLangId);

    // Exact fairseq_offset = 1 remapping verified 50/50 against NllbTokenizerFast
    for (size_t i = 0; i < contentCount; ++i) {
        const int r = rawIds[i];
        if (r == RAW_SP_UNK_ID) {
            nllbIds.push_back(NLLB_UNK_ID);
        } else if (r == RAW_SP_BOS_ID) {
            nllbIds.push_back(NLLB_BOS_ID);
        } else if (r == RAW_SP_EOS_ID) {
            nllbIds.push_back(NLLB_EOS_ID);
        } else if (r >= 3 && r <= RAW_SP_MAX_ID) {
            nllbIds.push_back(r + NLLB_FAIRSEQ_OFFSET);
        } else {
            nllbIds.push_back(NLLB_UNK_ID);
        }
    }
    nllbIds.push_back(NLLB_EOS_ID);

    jintArray result = env->NewIntArray(static_cast<jsize>(nllbIds.size()));
    if (result == nullptr) {
        LOGE("Failed to allocate jintArray in nativeEncode");
        return nullptr;
    }
    env->SetIntArrayRegion(result, 0, static_cast<jsize>(nllbIds.size()), nllbIds.data());
    return result;
#else
    (void)handlePtr;
    (void)text;
    (void)maxLength;
    LOGE("nativeEncode called without SINHALINE_HAS_SP_LITE compiled.");
    return nullptr;
#endif
}

JNIEXPORT jstring JNICALL
Java_lk_sinhaline_app_translate_NllbTokenizerBridge_nativeDecode(
    JNIEnv* env,
    jclass /*clazz*/,
    jlong handlePtr,
    jintArray tokenIds,
    jboolean stripSpecial) {
#if defined(SINHALINE_HAS_SP_LITE) && SINHALINE_HAS_SP_LITE
    if (handlePtr == 0L || tokenIds == nullptr) {
        return env->NewStringUTF("");
    }
    auto* handle = reinterpret_cast<TokenizerHandle*>(handlePtr);
    const jsize len = env->GetArrayLength(tokenIds);
    std::vector<jint> ids(static_cast<size_t>(len));
    env->GetIntArrayRegion(tokenIds, 0, len, ids.data());

    std::vector<int> rawIds;
    rawIds.reserve(ids.size());
    for (jint tid : ids) {
        if (stripSpecial == JNI_TRUE) {
            // Strip <s>(0), <pad>(1), </s>(2), <unk>(3 -> avoids literal '⁇'), and lang tags (>=256001)
            if (tid == NLLB_BOS_ID || tid == NLLB_PAD_ID || tid == NLLB_EOS_ID ||
                tid == NLLB_UNK_ID || tid >= NLLB_LANG_TOKEN_START) {
                continue;
            }
        }
        if (tid == NLLB_UNK_ID) {
            rawIds.push_back(RAW_SP_UNK_ID);
        } else if (tid == NLLB_BOS_ID) {
            rawIds.push_back(RAW_SP_BOS_ID);
        } else if (tid == NLLB_EOS_ID) {
            rawIds.push_back(RAW_SP_EOS_ID);
        } else if (tid >= 4 && tid <= (RAW_SP_MAX_ID + NLLB_FAIRSEQ_OFFSET)) {
            rawIds.push_back(tid - NLLB_FAIRSEQ_OFFSET);
        }
    }

    std::string decoded;
    {
        std::lock_guard<std::mutex> lock(handle->mutex);
        const auto status = handle->processor->Decode(rawIds, &decoded);
        if (status != sentencepiece::lite::StatusCode::kOk) {
            LOGE("SentencePiece Lite Decode failed: status=%d", static_cast<int>(status));
            return nullptr;
        }
    }
    return env->NewStringUTF(decoded.c_str());
#else
    (void)handlePtr;
    (void)tokenIds;
    (void)stripSpecial;
    LOGE("nativeDecode called without SINHALINE_HAS_SP_LITE compiled.");
    return nullptr;
#endif
}

}  // extern "C"
