#pragma once

#include <string>

namespace myllama {

struct ModelParams {
    std::string path;
};

struct ContextParams {
    int n_ctx     = 4096;
    int n_threads = 8;
    // Prefill chunk size in tokens. 0 = single forward for the whole prompt.
    int prefill_chunk_size = 1024;
    // One default chat slot + up to 8 concurrent DHARA field sequences.
    int max_slots = 16;
    // Physical KV blocks at startup; 0 = legacy reserve ceil(n_ctx * max_slots / 16).
    int kv_initial_blocks = 0;
    int kv_grow_blocks    = 32;
    int kv_max_blocks     = 0;
    size_t kv_max_bytes   = 0;
};

} // namespace myllama