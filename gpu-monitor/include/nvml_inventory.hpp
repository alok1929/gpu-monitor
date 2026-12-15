#pragma once

#include "gpu_api_error.hpp"

#include <cstdint>
#include <string>
#include <vector>

// NVML inventory of every GPU the driver exposes, plus the compute
// processes on each. Device count comes from nvmlDeviceGetCount, so a
// card hidden from this process by CUDA_VISIBLE_DEVICES still appears.
//
// Per-process usedGpuMemory is what NVML attributes to that pid. Under
// MPS the bytes may sit on the daemon; this module reports the rows
// NVML returns and does not reassign them.
//
// Kernel launches and per-allocation detail are not here. Those arrive
// from the CUPTI injection library and are joined by pid in the collector.

namespace gpuobs {

struct NvmlProcessRow {
  unsigned int pid = 0;
  std::uint64_t usedBytes = 0;
  bool usedBytesKnown = false;
  std::string command;  // /proc/<pid>/cmdline when readable; else empty
};

struct NvmlDeviceSnapshot {
  unsigned int index = 0;
  std::string name;
  std::string pciBusId;
  std::uint64_t totalBytes = 0;
  std::uint64_t usedBytes = 0;
  std::uint64_t freeBytes = 0;
  unsigned int gpuPercent = 0;
  unsigned int memoryPercent = 0;
  unsigned int maxSmMHz = 0;
  unsigned int maxMemoryMHz = 0;
  bool maxSmReported = false;
  bool maxMemoryReported = false;
  // Filled only when a visible CUDA ordinal matches this card by PCI bus id.
  bool smCountReported = false;
  int smCount = 0;
  int warpSize = 0;
  int maxThreadsPerSm = 0;
  int maxThreadsPerBlock = 0;
  int computeMajor = 0;
  int computeMinor = 0;
  int cudaOrdinal = -1;
  std::vector<NvmlProcessRow> processes;
};

class NvmlInventory {
 public:
  NvmlInventory();
  ~NvmlInventory();

  NvmlInventory(const NvmlInventory&) = delete;
  NvmlInventory& operator=(const NvmlInventory&) = delete;

  std::vector<NvmlDeviceSnapshot> sample() const;

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace gpuobs
