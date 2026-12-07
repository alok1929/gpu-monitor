#include "engine/kv_cache.h"
#include "common.h"

namespace myllama {

void KvCache::init(ggml_backend_t backend, int n_layer_, int n_ctx_, int n_embd_kv_) {
    free();

    n_layer   = n_layer_;
    n_ctx     = n_ctx_;
    n_embd_kv = n_embd_kv_;
    n_past    = 0;

    const size_t n_tensors = (size_t) n_layer * 2;
    ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, /*no_alloc=*/true };
    ctx = ggml_init(ip);

    k.resize(n_layer);
    v.resize(n_layer);
    for (int il = 0; il < n_layer; il++) {
        k[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_kv, n_ctx);
        v[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_kv, n_ctx);
        ggml_format_name(k[il], "kv_k_%d", il);
        ggml_format_name(v[il], "kv_v_%d", il);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) {
        MYLLAMA_ABORT("KV cache allocation failed (n_layer=%d n_ctx=%d n_embd_kv=%d)",
                      n_layer, n_ctx, n_embd_kv);
    }
}

void KvCache::free() {
    if (buf) {
        ggml_backend_buffer_free(buf);
        buf = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
    k.clear();
    v.clear();
    n_past = 0;
}

} // namespace myllama