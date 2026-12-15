// gpuobs_collect — host-side observer for every NVML GPU.
//
// Listens on a unix socket for CUPTI injection snapshots (JSON lines, one
// connection per report). Samples NVML for every device and joins probe
// rows by pid. Writes the combined document to a snapshot file the API
// reads, and optionally to stdout.
//
// This program does not name models. A process is a pid and a command line.

#include "nvml_inventory.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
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

constexpr const char* kDefaultSink = "/tmp/gpuobs.sock";
constexpr const char* kDefaultSnapshot = "/tmp/gpuobs.snapshot.json";

std::mutex g_probeMutex;
std::unordered_map<unsigned int, std::string> g_probes;  // pid -> raw JSON object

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

bool parsePid(const std::string& json, unsigned int* pidOut) {
  const auto pos = json.find("\"pid\"");
  if (pos == std::string::npos) {
    return false;
  }
  const auto colon = json.find(':', pos);
  if (colon == std::string::npos) {
    return false;
  }
  std::size_t i = colon + 1;
  while (i < json.size() && (json[i] == ' ' || json[i] == '\t')) {
    ++i;
  }
  if (i >= json.size() || json[i] < '0' || json[i] > '9') {
    return false;
  }
  unsigned long value = 0;
  while (i < json.size() && json[i] >= '0' && json[i] <= '9') {
    value = value * 10UL + static_cast<unsigned long>(json[i] - '0');
    ++i;
  }
  *pidOut = static_cast<unsigned int>(value);
  return true;
}

std::string trimObject(std::string line) {
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r' || line.back() == ' ')) {
    line.pop_back();
  }
  return line;
}

void handleClient(int clientFd) {
  std::string buffer;
  char chunk[4096];
  while (true) {
    const ssize_t n = ::recv(clientFd, chunk, sizeof(chunk), 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (n == 0) {
      break;
    }
    buffer.append(chunk, static_cast<std::size_t>(n));
    if (buffer.size() > 8 * 1024 * 1024) {
      break;
    }
  }
  ::close(clientFd);

  const std::string line = trimObject(buffer);
  if (line.empty() || line.front() != '{') {
    return;
  }
  unsigned int pid = 0;
  if (!parsePid(line, &pid)) {
    return;
  }
  std::lock_guard<std::mutex> lock(g_probeMutex);
  g_probes[pid] = line;
}

void acceptLoop(int listenFd) {
  while (g_stop == 0) {
    pollfd poller{};
    poller.fd = listenFd;
    poller.events = POLLIN;
    const int ready = ::poll(&poller, 1, 200);
    if (ready < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    if (ready == 0) {
      continue;
    }
    const int client = ::accept(listenFd, nullptr, nullptr);
    if (client < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }
    std::thread(handleClient, client).detach();
  }
}

int openSink(const std::string& path) {
  ::unlink(path.c_str());
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error(std::string("socket: ") + std::strerror(errno));
  }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (path.size() >= sizeof(addr.sun_path)) {
    ::close(fd);
    throw std::runtime_error("GPUOBS_SINK path is too long");
  }
  std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(std::string("bind ") + path + ": " + std::strerror(err));
  }
  if (::listen(fd, 64) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error(std::string("listen: ") + std::strerror(err));
  }
  return fd;
}

std::string buildDocument(const std::vector<gpuobs::NvmlDeviceSnapshot>& devices) {
  std::unordered_map<unsigned int, std::string> probes;
  {
    std::lock_guard<std::mutex> lock(g_probeMutex);
    probes = g_probes;
  }

  std::ostringstream doc;
  doc << "{\"source\":\"gpuobs_collect\",\"gpus\":[";
  for (std::size_t i = 0; i < devices.size(); ++i) {
    const gpuobs::NvmlDeviceSnapshot& d = devices[i];
    if (i > 0) {
      doc << ',';
    }
    doc << '{'
        << "\"index\":" << d.index << ','
        << "\"name\":\"" << jsonEscape(d.name) << "\","
        << "\"pci_bus_id\":\"" << jsonEscape(d.pciBusId) << "\","
        << "\"memory\":{"
        << "\"total_bytes\":" << d.totalBytes << ','
        << "\"used_bytes\":" << d.usedBytes << ','
        << "\"free_bytes\":" << d.freeBytes
        << "},"
        << "\"utilization\":{"
        << "\"gpu_percent\":" << d.gpuPercent << ','
        << "\"memory_percent\":" << d.memoryPercent
        << "}";
    if (d.maxSmReported || d.maxMemoryReported) {
      doc << ",\"clocks\":{";
      bool firstClock = true;
      if (d.maxSmReported) {
        doc << "\"max_sm_mhz\":" << d.maxSmMHz;
        firstClock = false;
      }
      if (d.maxMemoryReported) {
        if (!firstClock) {
          doc << ',';
        }
        doc << "\"max_memory_mhz\":" << d.maxMemoryMHz;
      }
      doc << '}';
    }
    if (d.smCountReported) {
      doc << ",\"cuda\":{"
          << "\"ordinal\":" << d.cudaOrdinal << ','
          << "\"sm_count\":" << d.smCount << ','
          << "\"warp_size\":" << d.warpSize << ','
          << "\"max_threads_per_sm\":" << d.maxThreadsPerSm << ','
          << "\"max_threads_per_block\":" << d.maxThreadsPerBlock << ','
          << "\"compute_major\":" << d.computeMajor << ','
          << "\"compute_minor\":" << d.computeMinor
          << '}';
    }
    doc << ",\"processes\":[";
    for (std::size_t p = 0; p < d.processes.size(); ++p) {
      const gpuobs::NvmlProcessRow& row = d.processes[p];
      if (p > 0) {
        doc << ',';
      }
      doc << '{'
          << "\"pid\":" << row.pid << ','
          << "\"command\":\"" << jsonEscape(row.command) << "\",";
      if (row.usedBytesKnown) {
        doc << "\"used_bytes\":" << row.usedBytes;
      } else {
        doc << "\"used_bytes\":null";
      }
      auto probeIt = probes.find(row.pid);
      if (probeIt != probes.end()) {
        doc << ",\"probe\":" << probeIt->second;
      } else {
        doc << ",\"probe\":null";
      }
      doc << '}';
    }
    doc << "]}";
  }
  doc << "]}";
  return doc.str();
}

void writeAtomically(const std::string& path, const std::string& body) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      throw std::runtime_error("cannot write snapshot tmp file");
    }
    out << body;
    out.flush();
    if (!out) {
      throw std::runtime_error("failed writing snapshot tmp file");
    }
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    throw std::runtime_error(std::string("rename snapshot: ") + std::strerror(errno));
  }
}

void printUsage(const char* argv0) {
  std::cerr << "Usage: " << argv0 << " [--sink PATH] [--snapshot PATH] [--interval MS] [--stdout]\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    installSignalHandlers();

    std::string sink = kDefaultSink;
    std::string snapshot = kDefaultSnapshot;
    int intervalMs = 1000;
    bool mirrorStdout = false;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--sink" && i + 1 < argc) {
        sink = argv[++i];
      } else if (arg == "--snapshot" && i + 1 < argc) {
        snapshot = argv[++i];
      } else if (arg == "--interval" && i + 1 < argc) {
        intervalMs = std::stoi(argv[++i]);
      } else if (arg == "--stdout") {
        mirrorStdout = true;
      } else if (arg == "--help" || arg == "-h") {
        printUsage(argv[0]);
        return 0;
      } else {
        printUsage(argv[0]);
        return 2;
      }
    }
    if (intervalMs < 100) {
      intervalMs = 100;
    }

    const char* envSink = std::getenv("GPUOBS_SINK");
    if (envSink != nullptr && envSink[0] != '\0' && sink == kDefaultSink) {
      sink = envSink;
    }
    const char* envSnap = std::getenv("GPUOBS_SNAPSHOT");
    if (envSnap != nullptr && envSnap[0] != '\0' && snapshot == kDefaultSnapshot) {
      snapshot = envSnap;
    }

    const int listenFd = openSink(sink);
    std::thread acceptor(acceptLoop, listenFd);

    gpuobs::NvmlInventory inventory;
    std::cerr << "gpuobs_collect listening on " << sink << ", writing " << snapshot << "\n";

    while (g_stop == 0) {
      const auto devices = inventory.sample();
      const std::string doc = buildDocument(devices);
      writeAtomically(snapshot, doc);
      if (mirrorStdout) {
        std::cout << doc << "\n" << std::flush;
      }
      for (int waited = 0; waited < intervalMs && g_stop == 0; waited += 50) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    }

    ::close(listenFd);
    ::unlink(sink.c_str());
    if (acceptor.joinable()) {
      acceptor.join();
    }
    return 0;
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
