#include "cuda_monitor.hpp"

#include <iostream>
#include <limits>
#include <utility>

namespace gpuobs {
namespace {

constexpr int kThreadsPerBlock = 256;

CudaDeviceInfo queryDevice(int deviceId) {
  cudaDeviceProp prop{};
  checkCuda(cudaGetDeviceProperties(&prop, deviceId), "cudaGetDeviceProperties");

  char pci[64] = {};
  checkCuda(cudaDeviceGetPCIBusId(pci, sizeof(pci), deviceId), "cudaDeviceGetPCIBusId");

  CudaDeviceInfo info;
  info.deviceId = deviceId;
  info.name = prop.name;
  info.pciBusId = pci;
  info.computeMajor = prop.major;
  info.computeMinor = prop.minor;
  info.smCount = prop.multiProcessorCount;
  info.warpSize = prop.warpSize;
  info.maxThreadsPerSm = prop.maxThreadsPerMultiProcessor;
  info.maxThreadsPerBlock = prop.maxThreadsPerBlock;
  info.maxGridDimX = prop.maxGridSize[0];
  info.totalGlobalMemoryBytes = static_cast<std::uint64_t>(prop.totalGlobalMem);

  // clockRate and memoryClockRate are deprecated. Recent drivers often
  // return 0. Read them anyway so a toolkit that still fills them in is
  // shown as a CUDA measurement, and treat 0 as "not reported".
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
  info.coreClockKHz = prop.clockRate;
  info.memoryClockKHz = prop.memoryClockRate;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
  info.coreClockReported = info.coreClockKHz > 0;
  info.memoryClockReported = info.memoryClockKHz > 0;
  return info;
}

}  // namespace

GpuApiError::GpuApiError(std::string apiIn, std::string descriptionIn)
    : std::runtime_error(apiIn + ": " + descriptionIn),
      api(std::move(apiIn)),
      description(std::move(descriptionIn)) {}

CudaMonitor::CudaMonitor(int deviceId) : deviceId_(deviceId) {
  int deviceCount = 0;
  checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount");
  if (deviceCount < 1) {
    throw GpuApiError("cudaGetDeviceCount", "no CUDA devices were found");
  }
  if (deviceId < 0 || deviceId >= deviceCount) {
    throw GpuApiError("cudaSetDevice", "CUDA device id is outside the visible device range");
  }
  checkCuda(cudaSetDevice(deviceId_), "cudaSetDevice");
  info_ = queryDevice(deviceId_);
}

const CudaDeviceInfo& CudaMonitor::info() const { return info_; }

CudaMemorySample CudaMonitor::memory() const {
  checkCuda(cudaSetDevice(deviceId_), "cudaSetDevice");

  std::size_t freeBytes = 0;
  std::size_t totalBytes = 0;
  checkCuda(cudaMemGetInfo(&freeBytes, &totalBytes), "cudaMemGetInfo");

  CudaMemorySample sample;
  sample.freeBytes = static_cast<std::uint64_t>(freeBytes);
  sample.totalBytes = static_cast<std::uint64_t>(totalBytes);
  if (sample.totalBytes >= sample.freeBytes) {
    sample.usedBytes = sample.totalBytes - sample.freeBytes;
  }
  return sample;
}

KernelLaunchConfig CudaMonitor::fillAllocation(float* devicePtr, std::size_t bytes, float value) {
  checkCuda(cudaSetDevice(deviceId_), "cudaSetDevice");

  if (devicePtr == nullptr) {
    throw GpuApiError("fillFloatKernel<<<>>>", "device pointer is null");
  }
  if (bytes < sizeof(float)) {
    throw GpuApiError("fillFloatKernel<<<>>>", "allocation is smaller than one float");
  }
  if (kThreadsPerBlock <= 0 || kThreadsPerBlock > info_.maxThreadsPerBlock) {
    throw GpuApiError("fillFloatKernel<<<>>>",
                      "256 threads per block exceeds the device maximum");
  }

  const std::size_t elementCount = bytes / sizeof(float);
  const unsigned long long threadsPerBlock = static_cast<unsigned long long>(kThreadsPerBlock);
  const unsigned long long blocksNeeded =
      (static_cast<unsigned long long>(elementCount) + threadsPerBlock - 1ULL) / threadsPerBlock;

  if (info_.maxGridDimX <= 0 ||
      blocksNeeded > static_cast<unsigned long long>(info_.maxGridDimX)) {
    throw GpuApiError("fillFloatKernel<<<>>>",
                      "the fill needs more thread blocks than maxGridSize[0]");
  }
  if (blocksNeeded > static_cast<unsigned long long>(std::numeric_limits<int>::max())) {
    throw GpuApiError("fillFloatKernel<<<>>>", "block count does not fit in a signed grid dimension");
  }

  const int blocks = static_cast<int>(blocksNeeded);
  checkCuda(launchFillFloatKernel(devicePtr, elementCount, value, kThreadsPerBlock, blocks),
            "fillFloatKernel<<<>>>");
  checkCuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

  KernelLaunchConfig config;
  config.elementCount = elementCount;
  config.threadsPerBlock = kThreadsPerBlock;
  config.blocksLaunched = blocks;
  config.logicalThreads = static_cast<unsigned long long>(blocks) * threadsPerBlock;
  config.fillValue = value;

  checkCuda(cudaMemcpy(&config.readbackFirst, devicePtr, sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy");
  const float* last = devicePtr + (elementCount - 1);
  checkCuda(cudaMemcpy(&config.readbackLast, last, sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy");
  return config;
}

CudaBuffer::CudaBuffer(std::size_t bytes) : ptr_(nullptr), bytes_(bytes) {
  if (bytes == 0) {
    throw GpuApiError("cudaMalloc", "refusing to allocate 0 bytes");
  }
  checkCuda(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes), "cudaMalloc");
}

CudaBuffer::~CudaBuffer() {
  if (ptr_ == nullptr) {
    return;
  }
  const cudaError_t result = cudaFree(ptr_);
  ptr_ = nullptr;
  if (result != cudaSuccess) {
    std::cerr << "GPU API failure during cleanup\n"
              << "  API: cudaFree\n"
              << "  Error: " << cudaGetErrorString(result) << "\n";
  }
}

float* CudaBuffer::data() const { return ptr_; }

std::size_t CudaBuffer::bytes() const { return bytes_; }

}  // namespace gpuobs
