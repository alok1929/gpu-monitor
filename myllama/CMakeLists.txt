cmake_minimum_required(VERSION 3.18)
project(myllama CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(GGML_CUDA OFF CACHE BOOL "" FORCE)
add_subdirectory(ggml)

set(MYLLAMA_SOURCES
    main.cpp
    inspect.cpp
    tools/bench.cpp
    utils/gguf.cpp
    models/model.cpp
    models/gemma3.cpp
    tokenizer/vocab.cpp
    engine/model_runner.cpp
    engine/tensor_debug.cpp
    engine/services/kv_cache/kv_cache.cpp
    engine/services/kv_cache/paged_kv_pool.cpp
    engine/services/kv_cache/continuous_batch.cpp
    engine/services/batch_inference/batch_inference.cpp
    engine/services/prefix_cache/prefix_cache.cpp
    engine/services/log_sink/log_sink.cpp
    layers/lm_head.cpp
    layers/attention/attention.cpp
    layers/attention/attention_mask.cpp
)

add_executable(myllama ${MYLLAMA_SOURCES})
target_include_directories(myllama PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ggml/include)
target_link_libraries(myllama PRIVATE ggml ggml-base ggml-cpu)