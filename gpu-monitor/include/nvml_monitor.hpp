#pragma once

#include "cuda_monitor.hpp"

#include <cstdint>
#include <string>

// NVML view of the same GPU the CUDA device ordinal refers to.
// The device handle is resolved from the CUDA PCI bus id so
// CUDA_VISIBLE_DEVICES cannot silently pair CUDA device 0 with a
// different NVML index.
//
// Utilization here is a device-level driver sample. It is not an SM-level
// or warp-scheduler counter. Per-kernel grids, logical thread counts, and
// live allocations come from libgpuobs_inject.so via CUPTI activity records
// and are joined by pid in gpuobs_collect. Resident warps and busy CUDA
// cores are still not reported.

namespace gpuobs {

struct NvmlMemorySample {
  std::uint64_t totalBytes = 0;
  std::uint64_t usedBytes = 0;
  std::uint64_t freeBytes = 0;
};

struct NvmlUtilizationSample {
  unsigned int gpuPercent = 0;
  unsigned int memoryPercent = 0;
};

// Clocks are megahertz. Max clocks are hardware limits reported by NVML.
// Current clocks are a one-shot sample and are only used when a max clock
// query is unavailable; the monitor prints the source either way.
struct NvmlClockInfo {
  unsigned int maxSmMHz = 0;
  unsigned int maxMemoryMHz = 0;
  bool maxSmReported = false;
  bool maxMemoryReported = false;
};

class NvmlMonitor {
 public:
  // cudaDeviceId is a CUDA ordinal. The matching NVML device is selected
  // by PCI bus id.
  explicit NvmlMonitor(int cudaDeviceId);
  ~NvmlMonitor();

  NvmlMonitor(const NvmlMonitor&) = delete;
  NvmlMonitor& operator=(const NvmlMonitor&) = delete;
  NvmlMonitor(NvmlMonitor&&) = delete;
  NvmlMonitor& operator=(NvmlMonitor&&) = delete;

  const std::string& name() const;
  unsigned int index() const;
  const std::string& pciBusId() const;

  NvmlMemorySample memory() const;
  NvmlUtilizationSample utilization() const;
  NvmlClockInfo clocks() const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace gpuobs
