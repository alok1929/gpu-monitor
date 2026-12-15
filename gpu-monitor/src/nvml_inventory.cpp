#include "nvml_inventory.hpp"

#include <nvml.h>

#include <cuda_runtime.h>

#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace gpuobs {
namespace {

void checkNvml(nvmlReturn_t result, const char* api) {
  if (result != NVML_SUCCESS) {
    const char* text = nvmlErrorString(result);
    throw GpuApiError(api, text != nullptr ? text : "unknown NVML error");
  }
}

std::string readCmdline(unsigned int pid) {
  std::ostringstream path;
  path << "/proc/" << pid << "/cmdline";
  std::ifstream in(path.str(), std::ios::binary);
  if (!in) {
    return {};
  }
  std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  for (char& c : raw) {
    if (c == '\0') {
      c = ' ';
    }
  }
  while (!raw.empty() && raw.back() == ' ') {
    raw.pop_back();
  }
  return raw;
}

struct CudaMatch {
  int ordinal = -1;
  int smCount = 0;
  int warpSize = 0;
  int maxThreadsPerSm = 0;
  int maxThreadsPerBlock = 0;
  int computeMajor = 0;
  int computeMinor = 0;
};

std::unordered_map<std::string, CudaMatch> cudaByPci() {
  std::unordered_map<std::string, CudaMatch> out;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
    return out;
  }
  for (int i = 0; i < count; ++i) {
    char pci[64] = {};
    if (cudaDeviceGetPCIBusId(pci, sizeof(pci), i) != cudaSuccess) {
      continue;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) {
      continue;
    }
    CudaMatch match;
    match.ordinal = i;
    match.smCount = prop.multiProcessorCount;
    match.warpSize = prop.warpSize;
    match.maxThreadsPerSm = prop.maxThreadsPerMultiProcessor;
    match.maxThreadsPerBlock = prop.maxThreadsPerBlock;
    match.computeMajor = prop.major;
    match.computeMinor = prop.minor;
    out[pci] = match;
  }
  return out;
}

}  // namespace

struct NvmlInventory::Impl {
  bool initialized = false;
};

NvmlInventory::NvmlInventory() : impl_(new Impl) {
  checkNvml(nvmlInit_v2(), "nvmlInit_v2");
  impl_->initialized = true;
}

NvmlInventory::~NvmlInventory() {
  if (impl_ == nullptr) {
    return;
  }
  if (impl_->initialized) {
    const nvmlReturn_t result = nvmlShutdown();
    if (result != NVML_SUCCESS) {
      const char* text = nvmlErrorString(result);
      std::cerr << "GPU API failure during cleanup\n"
                << "  API: nvmlShutdown\n"
                << "  Error: " << (text != nullptr ? text : "unknown NVML error") << "\n";
    }
  }
  delete impl_;
  impl_ = nullptr;
}

std::vector<NvmlDeviceSnapshot> NvmlInventory::sample() const {
  unsigned int count = 0;
  checkNvml(nvmlDeviceGetCount_v2(&count), "nvmlDeviceGetCount_v2");

  const auto cudaMap = cudaByPci();
  std::vector<NvmlDeviceSnapshot> devices;
  devices.reserve(count);

  for (unsigned int index = 0; index < count; ++index) {
    nvmlDevice_t device = nullptr;
    checkNvml(nvmlDeviceGetHandleByIndex_v2(index, &device), "nvmlDeviceGetHandleByIndex_v2");

    NvmlDeviceSnapshot snap;
    snap.index = index;

    char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE] = {};
    checkNvml(nvmlDeviceGetName(device, name, NVML_DEVICE_NAME_V2_BUFFER_SIZE),
              "nvmlDeviceGetName");
    snap.name = name;

    nvmlPciInfo_t pci{};
    checkNvml(nvmlDeviceGetPciInfo_v3(device, &pci), "nvmlDeviceGetPciInfo_v3");
    snap.pciBusId = pci.busId;

    nvmlMemory_t memory{};
    checkNvml(nvmlDeviceGetMemoryInfo(device, &memory), "nvmlDeviceGetMemoryInfo");
    snap.totalBytes = memory.total;
    snap.usedBytes = memory.used;
    snap.freeBytes = memory.free;

    nvmlUtilization_t util{};
    checkNvml(nvmlDeviceGetUtilizationRates(device, &util), "nvmlDeviceGetUtilizationRates");
    snap.gpuPercent = util.gpu;
    snap.memoryPercent = util.memory;

    unsigned int sm = 0;
    unsigned int mem = 0;
    const nvmlReturn_t smResult = nvmlDeviceGetMaxClockInfo(device, NVML_CLOCK_SM, &sm);
    if (smResult == NVML_SUCCESS) {
      snap.maxSmMHz = sm;
      snap.maxSmReported = true;
    } else if (smResult != NVML_ERROR_NOT_SUPPORTED) {
      checkNvml(smResult, "nvmlDeviceGetMaxClockInfo");
    }
    const nvmlReturn_t memResult = nvmlDeviceGetMaxClockInfo(device, NVML_CLOCK_MEM, &mem);
    if (memResult == NVML_SUCCESS) {
      snap.maxMemoryMHz = mem;
      snap.maxMemoryReported = true;
    } else if (memResult != NVML_ERROR_NOT_SUPPORTED) {
      checkNvml(memResult, "nvmlDeviceGetMaxClockInfo");
    }

    auto cudaIt = cudaMap.find(snap.pciBusId);
    if (cudaIt == cudaMap.end()) {
      // Try a shorter bus id form if domain width differs.
      for (const auto& entry : cudaMap) {
        if (entry.first.size() >= 12 && snap.pciBusId.size() >= 12 &&
            entry.first.substr(entry.first.size() - 12) ==
                snap.pciBusId.substr(snap.pciBusId.size() - 12)) {
          cudaIt = cudaMap.find(entry.first);
          break;
        }
      }
    }
    if (cudaIt != cudaMap.end()) {
      snap.smCountReported = true;
      snap.smCount = cudaIt->second.smCount;
      snap.warpSize = cudaIt->second.warpSize;
      snap.maxThreadsPerSm = cudaIt->second.maxThreadsPerSm;
      snap.maxThreadsPerBlock = cudaIt->second.maxThreadsPerBlock;
      snap.computeMajor = cudaIt->second.computeMajor;
      snap.computeMinor = cudaIt->second.computeMinor;
      snap.cudaOrdinal = cudaIt->second.ordinal;
    }

    unsigned int infoCount = 0;
    nvmlReturn_t procResult =
        nvmlDeviceGetComputeRunningProcesses_v3(device, &infoCount, nullptr);
    if (procResult == NVML_ERROR_INSUFFICIENT_SIZE || procResult == NVML_SUCCESS) {
      std::vector<nvmlProcessInfo_t> infos(infoCount);
      if (infoCount > 0) {
        procResult =
            nvmlDeviceGetComputeRunningProcesses_v3(device, &infoCount, infos.data());
        checkNvml(procResult, "nvmlDeviceGetComputeRunningProcesses_v3");
        infos.resize(infoCount);
        for (const nvmlProcessInfo_t& info : infos) {
          NvmlProcessRow row;
          row.pid = info.pid;
          if (info.usedGpuMemory != static_cast<unsigned long long>(NVML_VALUE_NOT_AVAILABLE)) {
            row.usedBytes = info.usedGpuMemory;
            row.usedBytesKnown = true;
          }
          row.command = readCmdline(info.pid);
          snap.processes.push_back(std::move(row));
        }
      }
    } else if (procResult != NVML_ERROR_NOT_SUPPORTED) {
      checkNvml(procResult, "nvmlDeviceGetComputeRunningProcesses_v3");
    }

    devices.push_back(std::move(snap));
  }

  return devices;
}

}  // namespace gpuobs
