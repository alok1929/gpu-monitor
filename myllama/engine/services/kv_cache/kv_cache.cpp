#include "engine/services/kv_cache/kv_cache.h"
#include "common.h"

namespace myllama {

void KvCache::init(ggml_backend_t backend, int n_layer, int n_ctx, int n_embd_kv, int max_slots,
                   PagedKvPoolConfig pool_cfg) {
    free();
    pool.init(backend, n_layer, n_embd_kv, n_ctx, max_slots, pool_cfg);
    slot = pool.alloc_slot();
    n_past = 0;
}

void KvCache::clear() {
    if (slot < 0) {
        slot = pool.alloc_slot();
    } else {
        pool.reset_slot(slot);
    }
    n_past = 0;
}

void KvCache::free() {
    if (slot >= 0) {
        pool.free_slot(slot);
        slot = -1;
    }
    pool.free();
    n_past = 0;
}

} // namespace myllama