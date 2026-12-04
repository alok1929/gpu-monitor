#include "cuda_monitor.hpp"

// Fills a device float buffer with a constant.
//
// One logical CUDA thread is created per element, rounded up to a whole
// block. The grid-stride loop still covers the buffer if a future caller
// launches fewer blocks than elements. Threads in the tail of the last
// block have no element to write and return immediately.
//
// How many of these threads are resident on an SM at once is decided by the
// warp schedulers. This kernel does not observe that.

namespace gpuobs {

__global__ void fillFloatKernel(float* data, std::size_t count, float value) {
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
  std::size_t index = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
                      static_cast<std::size_t>(threadIdx.x);

  for (; index < count; index += stride) {
    data[index] = value;
  }
}

cudaError_t launchFillFloatKernel(float* data, std::size_t elementCount, float value,
                                  int threadsPerBlock, int blocks) {
  if (data == nullptr || elementCount == 0 || threadsPerBlock <= 0 || blocks <= 0) {
    return cudaErrorInvalidValue;
  }

  fillFloatKernel<<<blocks, threadsPerBlock>>>(data, elementCount, value);
  return cudaGetLastError();
}

}  // namespace gpuobs
