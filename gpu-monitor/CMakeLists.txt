cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_COMPILER AND EXISTS "/usr/local/cuda/bin/nvcc")
  set(CMAKE_CUDA_COMPILER "/usr/local/cuda/bin/nvcc" CACHE FILEPATH "NVIDIA CUDA compiler")
endif()

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(gpu_monitor LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

add_executable(gpu_monitor
  src/main.cpp
  src/cuda_monitor.cpp
  src/nvml_monitor.cpp
  cuda/gpu_kernels.cu
)

target_include_directories(gpu_monitor PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gpu_monitor PRIVATE CUDA::cudart CUDA::nvml)
target_compile_options(gpu_monitor PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
)

add_library(gpuobs_inject SHARED
  src/inject.cpp
)
target_include_directories(gpuobs_inject PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
# Prefer static CUPTI so a container that only has the NVIDIA driver can
# still load the probe. Fall back to the shared library when the static
# archive is missing.
if(TARGET CUDA::cupti_static)
  target_link_libraries(gpuobs_inject PRIVATE CUDA::cupti_static CUDA::cudart dl pthread)
else()
  target_link_libraries(gpuobs_inject PRIVATE CUDA::cupti CUDA::cudart)
endif()
target_compile_options(gpuobs_inject PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(gpuobs_inject PROPERTIES OUTPUT_NAME gpuobs_inject)
# Keep InitializeInjection and gpuobs_name_region visible to the CUDA driver.
target_link_options(gpuobs_inject PRIVATE -Wl,--export-dynamic)

add_executable(gpuobs_collect
  src/collect.cpp
  src/nvml_inventory.cpp
)
target_include_directories(gpuobs_collect PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(gpuobs_collect PRIVATE CUDA::cudart CUDA::nvml pthread)
target_compile_options(gpuobs_collect PRIVATE -Wall -Wextra -Wpedantic)
