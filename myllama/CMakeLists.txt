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
    tools/bench_fixtures.cpp
    tools/bench_matrix.cpp
    utils/gguf.cpp
    models/model.cpp
    models/gemma3.cpp
    tokenizer/vocab.cpp
    engine/model_runner.cpp
    engine/prompt_build.cpp
    engine/tensor_debug.cpp
    engine/services/kv_cache/kv_cache.cpp
    engine/services/kv_cache/paged_kv_pool.cpp
    engine/services/kv_cache/continuous_batch.cpp
    engine/services/batch_inference/batch_inference.cpp
    engine/services/batch_decode/batch_decode.cpp
    engine/services/scheduler/continuous_scheduler.cpp
    engine/services/prefix_cache/prefix_cache.cpp
    engine/services/prefix_cache/reusable_prefix_cache.cpp
    engine/services/log_sink/log_sink.cpp
    tools/dhara_bench.cpp
    tools/dhara_autofill_embed.cpp
    tools/dhara_autofill_bench.cpp
    layers/lm_head.cpp
    layers/attention/attention.cpp
    layers/attention/attention_mask.cpp
)

add_executable(myllama ${MYLLAMA_SOURCES})
target_include_directories(myllama PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ggml/include)
target_link_libraries(myllama PRIVATE ggml ggml-base ggml-cpu pthread)

add_executable(test_paged_kv_pool
    tests/test_paged_kv_pool.cpp
    engine/services/kv_cache/paged_kv_pool.cpp
)
target_include_directories(test_paged_kv_pool PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ggml/include)
target_link_libraries(test_paged_kv_pool PRIVATE ggml ggml-base ggml-cpu)

add_executable(test_prompt_integrity
    tests/test_prompt_integrity.cpp
    engine/prompt_build.cpp
    tokenizer/vocab.cpp
    utils/gguf.cpp
)
target_include_directories(test_prompt_integrity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ggml/include)
target_link_libraries(test_prompt_integrity PRIVATE ggml ggml-base ggml-cpu)

enable_testing()
add_test(NAME paged_kv_pool COMMAND test_paged_kv_pool)
set_tests_properties(paged_kv_pool PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME prompt_integrity COMMAND test_prompt_integrity)
set_tests_properties(prompt_integrity PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_continuous_scheduler
    tests/test_continuous_scheduler.cpp
    engine/model_runner.cpp
    engine/services/kv_cache/kv_cache.cpp
    engine/services/kv_cache/paged_kv_pool.cpp
    engine/services/kv_cache/continuous_batch.cpp
    engine/services/batch_decode/batch_decode.cpp
    engine/services/scheduler/continuous_scheduler.cpp
    engine/services/prefix_cache/reusable_prefix_cache.cpp
    engine/tensor_debug.cpp
    engine/services/log_sink/log_sink.cpp
    models/gemma3.cpp
    models/model.cpp
    tokenizer/vocab.cpp
    utils/gguf.cpp
    layers/lm_head.cpp
    layers/attention/attention.cpp
    layers/attention/attention_mask.cpp
)
target_include_directories(test_continuous_scheduler PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ggml/include)
target_link_libraries(test_continuous_scheduler PRIVATE ggml ggml-base ggml-cpu)
add_test(NAME continuous_scheduler COMMAND test_continuous_scheduler)
set_tests_properties(continuous_scheduler PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_reusable_prefix_cache
    tests/test_reusable_prefix_cache.cpp
    engine/model_runner.cpp
    engine/services/kv_cache/kv_cache.cpp
    engine/services/kv_cache/paged_kv_pool.cpp
    engine/services/kv_cache/continuous_batch.cpp
    engine/services/batch_decode/batch_decode.cpp
    engine/services/scheduler/continuous_scheduler.cpp
    engine/services/prefix_cache/reusable_prefix_cache.cpp
    engine/tensor_debug.cpp
    engine/services/log_sink/log_sink.cpp
    models/gemma3.cpp
    models/model.cpp
    tokenizer/vocab.cpp
    utils/gguf.cpp
    layers/lm_head.cpp
    layers/attention/attention.cpp
    layers/attention/attention_mask.cpp
)
target_include_directories(test_reusable_prefix_cache PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ggml/include)
target_link_libraries(test_reusable_prefix_cache PRIVATE ggml ggml-base ggml-cpu)
add_test(NAME reusable_prefix_cache COMMAND test_reusable_prefix_cache)
set_tests_properties(reusable_prefix_cache PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

# Optional local binary for chunked-prefill experiments (not a CTest by default).
# Build with: cmake --build build --target test_chunked_prefill  (after adding sources if needed)

# ---------------------------------------------------------------------------
# Optional pybind11 module: myllama_engine (for FastAPI myllama_server)
# ---------------------------------------------------------------------------
option(MYLLAMA_BUILD_PYTHON "Build pybind11 myllama_engine Python module" ON)
if(MYLLAMA_BUILD_PYTHON)
    set(pybind11_DIR "" CACHE PATH "pybind11Config.cmake directory")
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE _pybind11_cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _pybind11_rc
        )
        if(_pybind11_rc EQUAL 0 AND EXISTS "${_pybind11_cmake_dir}/pybind11Config.cmake")
            set(pybind11_DIR "${_pybind11_cmake_dir}")
            find_package(pybind11 CONFIG REQUIRED)
        endif()
    endif()
    if(pybind11_FOUND)
        set(MYLLAMA_ENGINE_LIB_SOURCES
            utils/gguf.cpp
            models/model.cpp
            models/gemma3.cpp
            tokenizer/vocab.cpp
            engine/model_runner.cpp
            engine/prompt_build.cpp
            engine/tensor_debug.cpp
            engine/services/kv_cache/kv_cache.cpp
            engine/services/kv_cache/paged_kv_pool.cpp
            engine/services/kv_cache/continuous_batch.cpp
            engine/services/batch_inference/batch_inference.cpp
            engine/services/batch_decode/batch_decode.cpp
            engine/services/scheduler/continuous_scheduler.cpp
            engine/services/prefix_cache/prefix_cache.cpp
            engine/services/prefix_cache/reusable_prefix_cache.cpp
            engine/services/log_sink/log_sink.cpp
            engine/runtime/myllama_engine.cpp
            layers/lm_head.cpp
            layers/attention/attention.cpp
            layers/attention/attention_mask.cpp
        )
        pybind11_add_module(myllama_engine
            python/bindings/myllama_engine_module.cpp
            ${MYLLAMA_ENGINE_LIB_SOURCES}
        )
        target_include_directories(myllama_engine PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ggml/include
        )
        target_link_libraries(myllama_engine PRIVATE ggml ggml-base ggml-cpu)
        # Drop the module next to the Python package for easy PYTHONPATH use.
        set_target_properties(myllama_engine PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python"
        )
        message(STATUS "myllama: building Python module myllama_engine")
    else()
        message(WARNING "myllama: pybind11 not found; skip MYLLAMA_BUILD_PYTHON")
    endif()
endif()

# OpenAI HTTP API is FastAPI + pybind myllama_engine (python/myllama_server).
add_executable(tokenize_cli
    tools/tokenize_cli.cpp
    tokenizer/vocab.cpp
    utils/gguf.cpp
)
target_include_directories(tokenize_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ggml/include)
target_link_libraries(tokenize_cli PRIVATE ggml ggml-base ggml-cpu)
