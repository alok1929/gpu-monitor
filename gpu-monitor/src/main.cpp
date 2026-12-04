#include "cuda_monitor.hpp"
#include "nvml_monitor.hpp"

#include <csignal>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <errno.h>
#include <poll.h>
#include <unistd.h>

namespace {
volatile std::sig_atomic_t g_stop = 0;

void onSignal(int) { g_stop = 1; }

void installSignalHandlers() {
  struct sigaction action{};
  action.sa_handler = onSignal;
  sigemptyset(&action.sa_mask);
  action.sa_flags = 0;
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
}

constexpr double kBytesPerGib = 1024.0 * 1024.0 * 1024.0;
constexpr double kAllocateGib = 2.0;
constexpr float kFillValue = 1.0f;

std::string formatGib(std::uint64_t bytes) {
  std::ostringstream out;
  const double gib = static_cast<double>(bytes) / kBytesPerGib;
  out << std::fixed << std::setprecision(2) << gib;
  return out.str();
}

std::string formatFloat(float value) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(1) << value;
  return out.str();
}

std::string formatKHzAsMHz(int kilohertz) {
  std::ostringstream out;
  if (kilohertz % 1000 == 0) {
    out << (kilohertz / 1000) << " MHz";
  } else {
    out << std::fixed << std::setprecision(3) << (static_cast<double>(kilohertz) / 1000.0) << " MHz";
  }
  return out.str();
}

std::string timestampLocal() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
  std::tm local{};
  localtime_r(&seconds, &local);
  char buffer[64] = {};
  if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &local) == 0) {
    return "unavailable";
  }
  return buffer;
}



void printClocks(const gpuobs::CudaDeviceInfo& cudaInfo, const gpuobs::NvmlClockInfo& clocks) {
  if (clocks.maxSmReported || clocks.maxMemoryReported) {
    std::cout << "Clocks";
    if (clocks.maxSmReported) {
      std::cout << "  " << clocks.maxSmMHz << " MHz SM";
    }
    if (clocks.maxMemoryReported) {
      std::cout << "  " << clocks.maxMemoryMHz << " MHz memory";
    }
    std::cout << "\n";
    return;
  }
  if (!cudaInfo.coreClockReported && !cudaInfo.memoryClockReported) {
    return;
  }
  std::cout << "Clocks";
  if (cudaInfo.coreClockReported) {
    std::cout << "  " << formatKHzAsMHz(cudaInfo.coreClockKHz) << " core";
  }
  if (cudaInfo.memoryClockReported) {
    std::cout << "  " << formatKHzAsMHz(cudaInfo.memoryClockKHz) << " memory";
  }
  std::cout << "\n";
}

void printDeviceInfo(const gpuobs::CudaDeviceInfo& cudaInfo, const gpuobs::NvmlMonitor& nvml) {
  std::cout << cudaInfo.name << "\n";
  std::cout << "CUDA " << cudaInfo.deviceId << "   NVML " << nvml.index() << "   " << cudaInfo.pciBusId
            << "\n";
  std::cout << "CC " << cudaInfo.computeMajor << "." << cudaInfo.computeMinor << "   SMs "
            << cudaInfo.smCount << "   Warp " << cudaInfo.warpSize << "   Threads/SM "
            << cudaInfo.maxThreadsPerSm << "   Threads/block " << cudaInfo.maxThreadsPerBlock
            << "\n";
  printClocks(cudaInfo, nvml.clocks());
}

std::string signedGibDelta(std::int64_t deltaBytes) {
  std::ostringstream out;
  const double gib = static_cast<double>(deltaBytes) / kBytesPerGib;
  out << std::showpos << std::fixed << std::setprecision(2) << gib << " GiB";
  return out.str();
}

void printMemorySnapshot(const std::string& label, const gpuobs::CudaMemorySample& cudaMemory,
                         const gpuobs::NvmlMemorySample& nvmlMemory,
                         const gpuobs::NvmlUtilizationSample& activity) {
  const std::int64_t totalGap =
      static_cast<std::int64_t>(nvmlMemory.totalBytes) - static_cast<std::int64_t>(cudaMemory.totalBytes);
  const std::int64_t usedGap =
      static_cast<std::int64_t>(nvmlMemory.usedBytes) - static_cast<std::int64_t>(cudaMemory.usedBytes);
  const std::int64_t freeGap =
      static_cast<std::int64_t>(nvmlMemory.freeBytes) - static_cast<std::int64_t>(cudaMemory.freeBytes);

  std::cout << "\n[" << label << "]  " << timestampLocal() << "   GPU " << activity.gpuPercent
            << "%   MEM " << activity.memoryPercent << "%\n";
  std::cout << "  this program (CUDA)   used " << formatGib(cudaMemory.usedBytes) << "   free "
            << formatGib(cudaMemory.freeBytes) << "   total " << formatGib(cudaMemory.totalBytes)
            << " GiB\n";
  std::cout << "  entire card (NVML)    used " << formatGib(nvmlMemory.usedBytes) << "   free "
            << formatGib(nvmlMemory.freeBytes) << "   total " << formatGib(nvmlMemory.totalBytes)
            << " GiB\n";
  std::cout << "  gap (card - program)  used " << signedGibDelta(usedGap) << "   free "
            << signedGibDelta(freeGap) << "   total " << signedGibDelta(totalGap) << "\n"
            << std::flush;
}

void printMallocDelta(const gpuobs::CudaMemorySample& beforeCuda,
                      const gpuobs::NvmlMemorySample& beforeNvml,
                      const gpuobs::CudaMemorySample& afterCuda,
                      const gpuobs::NvmlMemorySample& afterNvml, std::uint64_t requestedBytes) {
  const std::int64_t cudaUsedDelta = static_cast<std::int64_t>(afterCuda.usedBytes) -
                                     static_cast<std::int64_t>(beforeCuda.usedBytes);
  const std::int64_t nvmlUsedDelta = static_cast<std::int64_t>(afterNvml.usedBytes) -
                                     static_cast<std::int64_t>(beforeNvml.usedBytes);
  const std::int64_t cudaFreeDelta = static_cast<std::int64_t>(afterCuda.freeBytes) -
                                     static_cast<std::int64_t>(beforeCuda.freeBytes);
  const std::int64_t nvmlFreeDelta = static_cast<std::int64_t>(afterNvml.freeBytes) -
                                     static_cast<std::int64_t>(beforeNvml.freeBytes);

  std::cout << "\nWhat changed after cudaMalloc(" << formatGib(requestedBytes) << " GiB):\n";
  std::cout << "  this program (CUDA)  used " << signedGibDelta(cudaUsedDelta) << "   free "
            << signedGibDelta(cudaFreeDelta) << "\n";
  std::cout << "  entire card (NVML)   used " << signedGibDelta(nvmlUsedDelta) << "   free "
            << signedGibDelta(nvmlFreeDelta) << "\n";
  std::cout << "Both saw the same +" << formatGib(requestedBytes)
            << " GiB. Absolute totals still differ (program view vs entire card).\n"
            << std::flush;
}

void waitForEnter() {
  std::cout << "Press Enter to release the allocation.\n" << std::flush;
  while (g_stop == 0) {
    pollfd poller{};
    poller.fd = STDIN_FILENO;
    poller.events = POLLIN;
    const int ready = poll(&poller, 1, 200);
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::runtime_error(std::string("poll: ") + std::strerror(errno));
    }
    if (ready == 0) {
      continue;
    }
    if ((poller.revents & POLLIN) != 0) {
      std::string line;
      std::getline(std::cin, line);
    }
    break;
  }
}

void runAllocationExperiment(gpuobs::CudaMonitor& cuda, const gpuobs::NvmlMonitor& nvml) {
  const auto bytes = static_cast<std::size_t>(kAllocateGib * kBytesPerGib);
  const std::size_t elements = bytes / sizeof(float);

  printDeviceInfo(cuda.info(), nvml);
  std::cout << "\nAllocate 2.00 GiB (" << elements << " floats)\n";
  std::cout << "CUDA = how much this program can allocate.  NVML = entire card.\n";

  const gpuobs::CudaMemorySample beforeCuda = cuda.memory();
  const gpuobs::NvmlMemorySample beforeNvml = nvml.memory();
  printMemorySnapshot("before", beforeCuda, beforeNvml, nvml.utilization());

  {
    gpuobs::CudaBuffer buffer(bytes);
    const gpuobs::CudaMemorySample afterCuda = cuda.memory();
    const gpuobs::NvmlMemorySample afterNvml = nvml.memory();
    printMemorySnapshot("after cudaMalloc", afterCuda, afterNvml, nvml.utilization());
    printMallocDelta(beforeCuda, beforeNvml, afterCuda, afterNvml, bytes);

    const gpuobs::KernelLaunchConfig launch =
        cuda.fillAllocation(buffer.data(), buffer.bytes(), kFillValue);
    std::cout << "\nkernel   " << launch.elementCount << " floats, " << launch.threadsPerBlock
              << " threads/block, " << launch.blocksLaunched << " blocks";
    if (launch.logicalThreads != launch.elementCount) {
      std::cout << ", " << launch.logicalThreads << " logical threads";
    }
    std::cout << "\n";
    std::cout << "readback " << formatFloat(launch.readbackFirst) << "\n" << std::flush;
    if (launch.readbackFirst != kFillValue || launch.readbackLast != kFillValue) {
      throw std::runtime_error("kernel readback did not match the fill value");
    }

    if (g_stop == 0) {
      waitForEnter();
    }
    if (g_stop != 0) {
      std::cout << "Interrupted. Releasing the allocation.\n" << std::flush;
    }
  }

  printMemorySnapshot("after cudaFree", cuda.memory(), nvml.memory(), nvml.utilization());
}

}  // namespace

int main() {
  try {
    installSignalHandlers();

    gpuobs::CudaMonitor cuda(0);
    gpuobs::NvmlMonitor nvml(0);
    runAllocationExperiment(cuda, nvml);

    return g_stop != 0 ? 130 : 0;
  } catch (const gpuobs::GpuApiError& error) {
    std::cerr << "GPU API failure\n"
              << "  API: " << error.api << "\n"
              << "  Error: " << error.description << "\n";
    return 1;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}
