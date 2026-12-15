#pragma once

#include <cstddef>
#include <cstdint>

// Optional naming hook for a device allocation. Any CUDA process that
// loaded libgpuobs_inject.so can call this to attach a label to a range
// already tracked from CUPTI memory activity. The collector and the page
// show the label; they do not invent one.
//
// Safe to call when the injection library is not loaded: the weak stub
// in this header is a no-op. Prefer linking against the shared library
// and declaring the symbol yourself when the probe is required.

#if defined(__cplusplus)
extern "C" {
#endif

void gpuobs_name_region(const char* name, const void* device_ptr, std::uint64_t bytes);

#if defined(__cplusplus)
}
#endif
