cmake_minimum_required(VERSION 3.22.1)
project(sinhaline_whisper LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_library(log-lib log)
find_library(android-lib android)

set(WHISPER_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/whisper.cpp")

add_library(sinhaline_whisper SHARED
    whisper_jni.cpp
)

if(EXISTS "${WHISPER_CPP_DIR}/CMakeLists.txt")
    message(STATUS "[sinhaline_whisper] Found whisper.cpp at ${WHISPER_CPP_DIR}; enabling full NDK build.")

    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

    if(ANDROID_ABI STREQUAL "arm64-v8a")
        # Enable ARMv8.2 FP16 + dotprod acceleration on modern Android phones
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -march=armv8.2-a+fp16+dotprod")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=armv8.2-a+fp16+dotprod")
    else()
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
    endif()

    add_subdirectory("${WHISPER_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/whisper_build")

    target_compile_definitions(sinhaline_whisper PRIVATE SINHALINE_HAS_WHISPER_CPP=1)
    target_include_directories(sinhaline_whisper PRIVATE
        "${WHISPER_CPP_DIR}/include"
        "${WHISPER_CPP_DIR}/ggml/include"
    )
    target_link_libraries(sinhaline_whisper
        whisper
        ${android-lib}
        ${log-lib}
    )
else()
    message(WARNING "[sinhaline_whisper] whisper.cpp not found at ${WHISPER_CPP_DIR}. Building JNI stub (clone whisper.cpp before release APK build).")
    target_compile_definitions(sinhaline_whisper PRIVATE SINHALINE_HAS_WHISPER_CPP=0)
    target_link_libraries(sinhaline_whisper
        ${android-lib}
        ${log-lib}
    )
endif()

# Optional NLLB-200 SentencePiece Lite JNI bridge (C++20, zero dependencies, 16 KB page aligned)
set(SP_LITE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/sentencepiece-lite")
add_library(sinhaline_nllb_tok SHARED
    nllb_tokenizer_jni.cpp
)
target_compile_features(sinhaline_nllb_tok PRIVATE cxx_std_20)
target_link_options(sinhaline_nllb_tok PRIVATE "-Wl,-z,max-page-size=16384")

if(EXISTS "${SP_LITE_DIR}/sentencepiece_lite.h" AND EXISTS "${SP_LITE_DIR}/sentencepiece_lite.cc")
    message(STATUS "[sinhaline_nllb_tok] Found amalgamated SentencePiece Lite at ${SP_LITE_DIR}; enabling full C++20 build.")
    target_sources(sinhaline_nllb_tok PRIVATE "${SP_LITE_DIR}/sentencepiece_lite.cc")
    target_compile_definitions(sinhaline_nllb_tok PRIVATE SINHALINE_HAS_SP_LITE=1)
    target_compile_options(sinhaline_nllb_tok PRIVATE "-O3" "-Wno-sign-compare" "-Wno-deprecated-declarations")
    target_include_directories(sinhaline_nllb_tok PRIVATE "${SP_LITE_DIR}")
    target_link_libraries(sinhaline_nllb_tok
        ${android-lib}
        ${log-lib}
    )
else()
    message(WARNING "[sinhaline_nllb_tok] SentencePiece Lite not found at ${SP_LITE_DIR}. Building JNI stub (nativeIsCompiled() returns false).")
    target_compile_definitions(sinhaline_nllb_tok PRIVATE SINHALINE_HAS_SP_LITE=0)
    target_link_libraries(sinhaline_nllb_tok
        ${android-lib}
        ${log-lib}
    )
endif()
