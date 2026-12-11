#pragma once

#include "engine/services/kv_cache/paged_kv_pool.h"

namespace myllama {

// Slot-based facade over the paged KV pool (default slot for single-stream chat / prefix cache).
struct KvCache {
    PagedKvPool pool;
    int slot   = -1;
    int n_past = 0;

    void init(ggml_backend_t backend, int n_layer, int n_ctx, int n_embd_kv, int max_slots = 8,
              PagedKvPoolConfig pool_cfg = {});
    void clear();
    void free();
    ~KvCache() { free(); }

    ggml_tensor * k_layer(int il) { return pool.k[il]; }
    ggml_tensor * v_layer(int il) { return pool.v[il]; }
};

} // namespace myllama