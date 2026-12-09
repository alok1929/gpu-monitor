#include "engine/services/kv_cache/paged_kv_pool.h"
#include "common.h"

namespace myllama {

void PagedKvPool::init(ggml_backend_t backend, int n_layer_, int n_embd_kv_, int n_ctx, int max_slots_) {
    free();

    n_layer   = n_layer_;
    n_embd_kv = n_embd_kv_;
    max_slots = max_slots_;
    const int max_tokens = n_ctx * max_slots;
    n_blocks  = (max_tokens + kBlockSize - 1) / kBlockSize;
    pool_rows = n_blocks * kBlockSize;

    const size_t n_tensors = (size_t) n_layer * 2;
    ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, true };
    ctx = ggml_init(ip);

    k.resize(n_layer);
    v.resize(n_layer);
    for (int il = 0; il < n_layer; il++) {
        k[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_kv, pool_rows);
        v[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_kv, pool_rows);
        ggml_format_name(k[il], "kv_k_%d", il);
        ggml_format_name(v[il], "kv_v_%d", il);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buf) MYLLAMA_ABORT("paged KV alloc failed");

    free_blocks.resize(n_blocks);
    for (int i = 0; i < n_blocks; i++) free_blocks[i] = i;

    slots.resize(max_slots);
}

void PagedKvPool::free() {
    if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    k.clear();
    v.clear();
    slots.clear();
    free_blocks.clear();
}

int PagedKvPool::alloc_slot() {
    for (int i = 0; i < max_slots; i++) {
        if (!slots[i].used) {
            slots[i].used = true;
            slots[i].seq_len = 0;
            slots[i].page_blocks.clear();
            return i;
        }
    }
    MYLLAMA_ABORT("no free KV slots (max_slots=%d)", max_slots);
}

void PagedKvPool::free_slot(int slot) {
    if (slot < 0 || slot >= max_slots) return;
    for (int b : slots[slot].page_blocks) free_blocks.push_back(b);
    slots[slot] = Slot{};
}

void PagedKvPool::reset_slot(int slot) { free_slot(slot); slots[slot].used = true; }

void PagedKvPool::rollback_slot(int slot, int seq_len) {
    if (slot < 0 || slot >= max_slots) MYLLAMA_ABORT("bad slot %d", slot);
    Slot & S = slots[slot];
    if (seq_len < 0 || seq_len > S.seq_len) MYLLAMA_ABORT("rollback slot %d to %d (seq_len=%d)", slot, seq_len, S.seq_len);
    const int need_blocks = seq_len > 0 ? (seq_len + kBlockSize - 1) / kBlockSize : 0;
    while ((int) S.page_blocks.size() > need_blocks) {
        free_blocks.push_back(S.page_blocks.back());
        S.page_blocks.pop_back();
    }
    S.seq_len = seq_len;
}

int64_t PagedKvPool::physical_row(int slot, int logical_pos) const {
    const Slot & S = slots[slot];
    const int lb = logical_pos / kBlockSize;
    const int off = logical_pos % kBlockSize;
    if (lb < 0 || lb >= (int) S.page_blocks.size()) MYLLAMA_ABORT("logical pos %d out of page table", logical_pos);
    return (int64_t) S.page_blocks[lb] * kBlockSize + off;
}

void PagedKvPool::fill_write_row_indices(int slot, int pos_start, int n_tokens, int64_t * out) const {
    for (int i = 0; i < n_tokens; i++) out[i] = physical_row(slot, pos_start + i);
}

void PagedKvPool::fill_gather_row_indices(int slot, int n_kv, int64_t * out) const {
    for (int j = 0; j < n_kv; j++) out[j] = physical_row(slot, j);
}

void PagedKvPool::seq_commit(int slot, int new_seq_len) {
  Slot & S = slots[slot];
  const int need_blocks = new_seq_len > 0 ? (new_seq_len + kBlockSize - 1) / kBlockSize : 0;
  while ((int) S.page_blocks.size() < need_blocks) {
    if (free_blocks.empty()) MYLLAMA_ABORT("KV pool out of blocks");
    S.page_blocks.push_back(free_blocks.back());
    free_blocks.pop_back();
  }
  S.seq_len = new_seq_len;
}

} // namespace myllama