#include "nvml_monitor.hpp"

#include <nvml.h>

#include <iostream>

namespace gpuobs {
namespace {

void checkNvml(nvmlReturn_t result, const char* api) {
  if (result != NVML_SUCCESS) {
    const char* text = nvmlErrorString(result);
    throw GpuApiError(api, text != nullptr ? text : "unknown NVML error");
  }
}

}  // namespace

struct NvmlMonitor::Impl {
  bool initialized = false;
  nvmlDevice_t device = nullptr;
  std::string name;
  std::string pciBusId;
  unsigned int index = 0;
};

NvmlMonitor::NvmlMonitor(int cudaDeviceId) : impl_(new Impl) {
  checkNvml(nvmlInit_v2(), "nvmlInit_v2");
  impl_->initialized = true;

  char pci[64] = {};
  checkCuda(cudaDeviceGetPCIBusId(pci, sizeof(pci), cudaDeviceId), "cudaDeviceGetPCIBusId");
  impl_->pciBusId = pci;

  checkNvml(nvmlDeviceGetHandleByPciBusId_v2(impl_->pciBusId.c_str(), &impl_->device),
            "nvmlDeviceGetHandleByPciBusId_v2");
  checkNvml(nvmlDeviceGetIndex(impl_->device, &impl_->index), "nvmlDeviceGetIndex");

  char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE] = {};
  checkNvml(nvmlDeviceGetName(impl_->device, name, NVML_DEVICE_NAME_V2_BUFFER_SIZE),
            "nvmlDeviceGetName");
  impl_->name = name;
}

NvmlMonitor::~NvmlMonitor() {
  if (impl_ == nullptr) {
    return;
  }
  if (impl_->initialized) {
    const nvmlReturn_t result = nvmlShutdown();
    if (result != NVML_SUCCESS) {
      const char* text = nvmlErrorString(result);
      // Destructors stay non-throwing. Surface the cleanup failure directly.
      std::cerr << "GPU API failure during cleanup\n"
                << "  API: nvmlShutdown\n"
                << "  Error: " << (text != nullptr ? text : "unknown NVML error") << "\n";
    }
  }
  delete impl_;
  impl_ = nullptr;
}

const std::string& NvmlMonitor::name() const { return impl_->name; }

unsigned int NvmlMonitor::index() const { return impl_->index; }

const std::string& NvmlMonitor::pciBusId() const { return impl_->pciBusId; }

NvmlMemorySample NvmlMonitor::memory() const {
  nvmlMemory_t memory{};
  checkNvml(nvmlDeviceGetMemoryInfo(impl_->device, &memory), "nvmlDeviceGetMemoryInfo");

  NvmlMemorySample sample;
  sample.totalBytes = memory.total;
  sample.usedBytes = memory.used;
  sample.freeBytes = memory.free;
  return sample;
}

NvmlUtilizationSample NvmlMonitor::utilization() const {
  nvmlUtilization_t utilization{};
  checkNvml(nvmlDeviceGetUtilizationRates(impl_->device, &utilization),
            "nvmlDeviceGetUtilizationRates");

  NvmlUtilizationSample sample;
  sample.gpuPercent = utilization.gpu;
  sample.memoryPercent = utilization.memory;
  return sample;
}

NvmlClockInfo NvmlMonitor::clocks() const {
  NvmlClockInfo info;
  unsigned int sm = 0;
  unsigned int mem = 0;

  const nvmlReturn_t smResult = nvmlDeviceGetMaxClockInfo(impl_->device, NVML_CLOCK_SM, &sm);
  if (smResult == NVML_SUCCESS) {
    info.maxSmMHz = sm;
    info.maxSmReported = true;
  } else if (smResult != NVML_ERROR_NOT_SUPPORTED) {
    checkNvml(smResult, "nvmlDeviceGetMaxClockInfo");
  }

  const nvmlReturn_t memResult = nvmlDeviceGetMaxClockInfo(impl_->device, NVML_CLOCK_MEM, &mem);
  if (memResult == NVML_SUCCESS) {
    info.maxMemoryMHz = mem;
    info.maxMemoryReported = true;
  } else if (memResult != NVML_ERROR_NOT_SUPPORTED) {
    checkNvml(memResult, "nvmlDeviceGetMaxClockInfo");
  }

  return info;
}

}  // namespace gpuobs
