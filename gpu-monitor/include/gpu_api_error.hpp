#pragma once

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace gpuobs {

class GpuApiError : public std::runtime_error {
 public:
  GpuApiError(std::string api, std::string description)
      : std::runtime_error(api + ": " + description),
        api(std::move(api)),
        description(std::move(description)) {}

  std::string api;
  std::string description;
};

inline void checkCuda(cudaError_t result, const char* api) {
  if (result != cudaSuccess) {
    throw GpuApiError(api, cudaGetErrorString(result));
  }
}

}  // namespace gpuobs
