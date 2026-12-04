#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

// CUDA Runtime view of one device.
//
// This module reports hardware limits, context memory, and the launch
// configuration of kernels this process starts. It does not report how many
// CUDA cores, warps, or SMs are executing at an instant. That activity is a
// profiling question (CUPTI or Nsight) and is intentionally not invented here.
//
// Extension points for a later observability lab, not implemented in this
// milestone:
//   - a launch record (name, grid, block, stream, start/stop) for CUPTI
//   - an allocation log around cudaMalloc / cudaFree
//   - a separate profiler module that consumes those records

namespace gpuobs {

class GpuApiError : public std::runtime_error {
 public:
  GpuApiError(std::string api, std::string description);

  std::string api;
  std::string description;
};

inline void checkCuda(cudaError_t result, const char* api) {
  if (result != cudaSuccess) {
    throw GpuApiError(api, cudaGetErrorString(result));
  }
}

// Static properties from cudaGetDeviceProperties. Clock fields are zero when
// the runtime does not report them (they are deprecated in recent toolkits).
struct CudaDeviceInfo {
  int deviceId = -1;
  std::string name;
  std::string pciBusId;
  int computeMajor = 0;
  int computeMinor = 0;
  int smCount = 0;
  int warpSize = 0;
  int maxThreadsPerSm = 0;
  int maxThreadsPerBlock = 0;
  int maxGridDimX = 0;
  std::uint64_t totalGlobalMemoryBytes = 0;
  int memoryClockKHz = 0;
  int coreClockKHz = 0;
  bool memoryClockReported = false;
  bool coreClockReported = false;
};

// cudaMemGetInfo does not return a used-byte counter. usedBytes is
// totalBytes - freeBytes, calculated in this process.
struct CudaMemorySample {
  std::uint64_t totalBytes = 0;
  std::uint64_t freeBytes = 0;
  std::uint64_t usedBytes = 0;
};

// Software description of one launch. logicalThreads is the grid size
// (blocks * threadsPerBlock). It is the number of threads the launch
// describes, not the number resident on the SMs at one time.
struct KernelLaunchConfig {
  std::size_t elementCount = 0;
  int threadsPerBlock = 0;
  int blocksLaunched = 0;
  unsigned long long logicalThreads = 0;
  float fillValue = 0.0f;
  float readbackFirst = 0.0f;
  float readbackLast = 0.0f;
};

class CudaMonitor {
 public:
  explicit CudaMonitor(int deviceId);

  const CudaDeviceInfo& info() const;
  CudaMemorySample memory() const;

  // Launch fillFloatKernel on the default stream, synchronize the device,
  // and read back the first and last elements.
  KernelLaunchConfig fillAllocation(float* devicePtr, std::size_t bytes, float value);

 private:
  int deviceId_;
  CudaDeviceInfo info_;
};

// Owns one cudaMalloc allocation. The destructor calls cudaFree.
class CudaBuffer {
 public:
  explicit CudaBuffer(std::size_t bytes);
  ~CudaBuffer();

  CudaBuffer(const CudaBuffer&) = delete;
  CudaBuffer& operator=(const CudaBuffer&) = delete;
  CudaBuffer(CudaBuffer&&) = delete;
  CudaBuffer& operator=(CudaBuffer&&) = delete;

  float* data() const;
  std::size_t bytes() const;

 private:
  float* ptr_;
  std::size_t bytes_;
};

// Implemented in cuda/gpu_kernels.cu.
cudaError_t launchFillFloatKernel(float* data, std::size_t elementCount, float value,
                                  int threadsPerBlock, int blocks);

}  // namespace gpuobs
