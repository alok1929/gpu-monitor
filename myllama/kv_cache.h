#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <vector>

namespace myllama {

// One-slot KV cache: K/V per layer, shape [n_embd_kv, n_ctx] (F32), row index = token position.
struct KvCache {
    int      n_ctx     = 0;
    int      n_embd_kv = 0;
    int      n_layer   = 0;
    int      n_past    = 0; // tokens already stored in cache (host-side)

    ggml_context        * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;

    void init(ggml_backend_t backend, int n_layer_, int n_ctx_, int n_embd_kv_);
    void clear() { n_past = 0; }
    void free();
    ~KvCache() { free(); }
};

} // namespace myllama