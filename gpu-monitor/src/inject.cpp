// CUPTI injection library for any CUDA process.
//
// Load with CUDA_INJECTION64_PATH pointing at this .so. The driver calls
// InitializeInjection once. This library enables kernel, memcpy, and
// memory-allocation activity, drains CUPTI buffers on a worker thread,
// and pushes a JSON snapshot about once a second to the unix socket in
// GPUOBS_SINK (default /tmp/gpuobs.sock).
//
// No model names. A buffer becomes labeled only if the host process
// calls gpuobs_name_region.

#include "gpuobs_probe.hpp"

#include <cupti.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace {

constexpr std::size_t kBufSize = 8 * 1024 * 1024;
constexpr std::size_t kAlign = 8;
constexpr std::size_t kMaxRecentKernels = 64;
constexpr const char* kDefaultSink = "/tmp/gpuobs.sock";

std::uint8_t* alignBuffer(std::uint8_t* buffer) {
  const auto addr = reinterpret_cast<std::uintptr_t>(buffer);
  const auto rem = addr % kAlign;
  return rem == 0 ? buffer : buffer + (kAlign - rem);
}

struct Allocation {
  std::uint64_t address = 0;
  std::uint64_t bytes = 0;
  std::uint32_t deviceId = 0;
  std::string name;
};

struct KernelRow {
  std::string name;
  std::int32_t gridX = 0;
  std::int32_t gridY = 0;
  std::int32_t gridZ = 0;
  std::int32_t blockX = 0;
  std::int32_t blockY = 0;
  std::int32_t blockZ = 0;
  std::uint64_t logicalThreads = 0;
  std::uint16_t registersPerThread = 0;
  std::int32_t staticSharedMemory = 0;
  std::int32_t dynamicSharedMemory = 0;
  std::uint64_t startNs = 0;
  std::uint64_t endNs = 0;
  std::uint32_t deviceId = 0;
};

struct State {
  std::mutex mutex;
  std::unordered_map<std::uint64_t, Allocation> live;
  std::deque<KernelRow> recent;
  std::atomic<bool> running{false};
  std::atomic<bool> cuptiOk{false};
  int deviceOrdinal = 0;
  std::thread worker;
};

State g_state;
std::mutex g_bufMutex;
std::unordered_map<std::uint8_t*, std::uint8_t*> g_bufBases;

void logOnce(const char* message) {
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    std::cerr << "gpuobs_inject: " << message << "\n";
  }
}

std::string jsonEscape(const std::string& in) {
  std::string out;
  out.reserve(in.size());
  for (char c : in) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

void handleKernel(const CUpti_ActivityKernel9* k) {
  KernelRow row;
  row.name = k->name != nullptr ? k->name : "";
  row.gridX = k->gridX;
  row.gridY = k->gridY;
  row.gridZ = k->gridZ;
  row.blockX = k->blockX;
  row.blockY = k->blockY;
  row.blockZ = k->blockZ;
  const auto blocks = static_cast<std::uint64_t>(k->gridX) * static_cast<std::uint64_t>(k->gridY) *
                      static_cast<std::uint64_t>(k->gridZ);
  const auto threads = static_cast<std::uint64_t>(k->blockX) * static_cast<std::uint64_t>(k->blockY) *
                       static_cast<std::uint64_t>(k->blockZ);
  row.logicalThreads = blocks * threads;
  row.registersPerThread = k->registersPerThread;
  row.staticSharedMemory = k->staticSharedMemory;
  row.dynamicSharedMemory = k->dynamicSharedMemory;
  row.startNs = k->start;
  row.endNs = k->end;
  row.deviceId = k->deviceId;

  std::lock_guard<std::mutex> lock(g_state.mutex);
  g_state.recent.push_back(std::move(row));
  while (g_state.recent.size() > kMaxRecentKernels) {
    g_state.recent.pop_front();
  }
}

void handleMemory(const CUpti_ActivityMemory4* m) {
  std::lock_guard<std::mutex> lock(g_state.mutex);
  if (m->memoryOperationType == CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_ALLOCATION) {
    Allocation alloc;
    alloc.address = m->address;
    alloc.bytes = m->bytes;
    alloc.deviceId = m->deviceId;
    if (m->name != nullptr && m->name[0] != '\0') {
      alloc.name = m->name;
    }
    g_state.live[m->address] = std::move(alloc);
  } else if (m->memoryOperationType == CUPTI_ACTIVITY_MEMORY_OPERATION_TYPE_RELEASE) {
    g_state.live.erase(m->address);
  }
}

void processActivity(CUpti_Activity* record) {
  switch (record->kind) {
    case CUPTI_ACTIVITY_KIND_KERNEL:
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
      handleKernel(reinterpret_cast<CUpti_ActivityKernel9*>(record));
      break;
    case CUPTI_ACTIVITY_KIND_MEMORY2:
      handleMemory(reinterpret_cast<CUpti_ActivityMemory4*>(record));
      break;
    default:
      break;
  }
}

void CUPTIAPI bufferRequested(std::uint8_t** buffer, std::size_t* size, std::size_t* maxNumRecords) {
  auto* raw = new (std::nothrow) std::uint8_t[kBufSize + kAlign];
  if (raw == nullptr) {
    *buffer = nullptr;
    *size = 0;
    *maxNumRecords = 0;
    logOnce("out of memory for CUPTI buffer");
    return;
  }
  std::uint8_t* aligned = alignBuffer(raw);
  {
    std::lock_guard<std::mutex> lock(g_bufMutex);
    g_bufBases[aligned] = raw;
  }
  *buffer = aligned;
  *size = kBufSize;
  *maxNumRecords = 0;
}

void CUPTIAPI bufferCompleted(CUcontext, std::uint32_t, std::uint8_t* buffer, std::size_t,
                              std::size_t validSize) {
  if (buffer == nullptr) {
    return;
  }
  CUpti_Activity* record = nullptr;
  CUptiResult status = CUPTI_SUCCESS;
  do {
    status = cuptiActivityGetNextRecord(buffer, validSize, &record);
    if (status == CUPTI_SUCCESS && record != nullptr) {
      processActivity(record);
    } else {
      break;
    }
  } while (status == CUPTI_SUCCESS);

  std::size_t dropped = 0;
  if (cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped) == CUPTI_SUCCESS && dropped > 0) {
    logOnce("CUPTI dropped activity records (buffer saturated)");
  }

  std::uint8_t* raw = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_bufMutex);
    auto it = g_bufBases.find(buffer);
    if (it != g_bufBases.end()) {
      raw = it->second;
      g_bufBases.erase(it);
    }
  }
  delete[] raw;
}

std::string buildSnapshotJson() {
  std::lock_guard<std::mutex> lock(g_state.mutex);
  std::string out;
  out.reserve(4096);
  out += "{\"pid\":";
  out += std::to_string(static_cast<long long>(::getpid()));
  out += ",\"device_ordinal\":";
  out += std::to_string(g_state.deviceOrdinal);
  out += ",\"allocations\":[";
  bool first = true;
  for (const auto& entry : g_state.live) {
    const Allocation& a = entry.second;
    if (!first) {
      out += ',';
    }
    first = false;
    char hex[32];
    std::snprintf(hex, sizeof(hex), "%llx", static_cast<unsigned long long>(a.address));
    out += "{\"address\":\"0x";
    out += hex;
    out += "\",\"bytes\":";
    out += std::to_string(static_cast<unsigned long long>(a.bytes));
    out += ",\"device_id\":";
    out += std::to_string(a.deviceId);
    out += ",\"name\":\"";
    out += jsonEscape(a.name);
    out += "\"}";
  }
  out += "],\"kernels_recent\":[";
  first = true;
  for (const KernelRow& k : g_state.recent) {
    if (!first) {
      out += ',';
    }
    first = false;
    out += "{\"name\":\"";
    out += jsonEscape(k.name);
    out += "\",\"grid_x\":";
    out += std::to_string(k.gridX);
    out += ",\"grid_y\":";
    out += std::to_string(k.gridY);
    out += ",\"grid_z\":";
    out += std::to_string(k.gridZ);
    out += ",\"block_x\":";
    out += std::to_string(k.blockX);
    out += ",\"block_y\":";
    out += std::to_string(k.blockY);
    out += ",\"block_z\":";
    out += std::to_string(k.blockZ);
    out += ",\"logical_threads\":";
    out += std::to_string(static_cast<unsigned long long>(k.logicalThreads));
    out += ",\"logical_threads_source\":\"calculated\"";
    out += ",\"registers_per_thread\":";
    out += std::to_string(k.registersPerThread);
    out += ",\"static_shared_memory\":";
    out += std::to_string(k.staticSharedMemory);
    out += ",\"dynamic_shared_memory\":";
    out += std::to_string(k.dynamicSharedMemory);
    out += ",\"start_ns\":";
    out += std::to_string(static_cast<unsigned long long>(k.startNs));
    out += ",\"end_ns\":";
    out += std::to_string(static_cast<unsigned long long>(k.endNs));
    out += ",\"device_id\":";
    out += std::to_string(k.deviceId);
    out += '}';
  }
  out += "],\"kernels_inflight\":[]}\n";
  return out;
}

bool sendSnapshot(const std::string& path, const std::string& payload) {
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    return false;
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof(addr.sun_path)) {
    ::close(fd);
    return false;
  }
  std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return false;
  }
  const char* data = payload.data();
  std::size_t left = payload.size();
  while (left > 0) {
    const ssize_t n = ::send(fd, data, left, MSG_NOSIGNAL);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      ::close(fd);
      return false;
    }
    data += n;
    left -= static_cast<std::size_t>(n);
  }
  ::close(fd);
  return true;
}

void workerMain() {
  const char* env = std::getenv("GPUOBS_SINK");
  const std::string sink = (env != nullptr && env[0] != '\0') ? env : kDefaultSink;

  while (g_state.running.load()) {
    if (g_state.cuptiOk.load()) {
      cuptiActivityFlushAll(0);
    }
    const std::string json = buildSnapshotJson();
    sendSnapshot(sink, json);
    for (int i = 0; i < 10 && g_state.running.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  if (g_state.cuptiOk.load()) {
    cuptiActivityFlushAll(1);
  }
}

bool enableActivities() {
  const CUpti_ActivityKind kinds[] = {
      CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
      CUPTI_ACTIVITY_KIND_MEMCPY,
      CUPTI_ACTIVITY_KIND_MEMORY2,
  };
  for (CUpti_ActivityKind kind : kinds) {
    const CUptiResult r = cuptiActivityEnable(kind);
    if (r != CUPTI_SUCCESS) {
      const char* err = nullptr;
      cuptiGetResultString(r, &err);
      std::cerr << "gpuobs_inject: cuptiActivityEnable failed: "
                << (err != nullptr ? err : "unknown") << "\n";
      return false;
    }
  }
  return true;
}

void atExitFlush() {
  g_state.running.store(false);
  if (g_state.worker.joinable()) {
    g_state.worker.join();
  }
  if (g_state.cuptiOk.load()) {
    cuptiActivityFlushAll(1);
  }
}

}  // namespace

extern "C" void gpuobs_name_region(const char* name, const void* device_ptr, std::uint64_t bytes) {
  if (device_ptr == nullptr) {
    return;
  }
  const auto address = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(device_ptr));
  std::lock_guard<std::mutex> lock(g_state.mutex);
  auto it = g_state.live.find(address);
  if (it != g_state.live.end()) {
    if (name != nullptr) {
      it->second.name = name;
    }
    if (bytes != 0) {
      it->second.bytes = bytes;
    }
  } else {
    Allocation alloc;
    alloc.address = address;
    alloc.bytes = bytes;
    if (name != nullptr) {
      alloc.name = name;
    }
    g_state.live[address] = std::move(alloc);
  }
}

extern "C" int InitializeInjection(void) {
  static std::atomic<bool> started{false};
  if (started.exchange(true)) {
    return 1;
  }

  const CUptiResult reg = cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted);
  if (reg != CUPTI_SUCCESS) {
    const char* err = nullptr;
    cuptiGetResultString(reg, &err);
    std::cerr << "gpuobs_inject: cuptiActivityRegisterCallbacks failed: "
              << (err != nullptr ? err : "unknown") << "\n";
    return 1;
  }

  if (!enableActivities()) {
    return 1;
  }

  g_state.cuptiOk.store(true);
  g_state.deviceOrdinal = 0;
  g_state.running.store(true);
  std::atexit(atExitFlush);
  g_state.worker = std::thread(workerMain);
  return 1;
}
