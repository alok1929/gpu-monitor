#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <vector>

namespace myllama {

// Physical KV pool: fixed-size pages (blocks). Each slot has a page table mapping logical
// token positions to physical block ids (vLLM-style, CPU).
struct PagedKvPool {
    static constexpr int kBlockSize = 16;

    int n_layer   = 0;
    int n_embd_kv = 0;
    int n_blocks  = 0;
    int pool_rows = 0; // n_blocks * kBlockSize
    int max_slots = 0;

    ggml_context        * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;

    struct Slot {
        bool              used = false;
        int               seq_len = 0;
        std::vector<int>  page_blocks;
    };
    std::vector<Slot> slots;
    std::vector<int>  free_blocks;

    void init(ggml_backend_t backend, int n_layer_, int n_embd_kv_, int n_ctx, int max_slots_);
    void free();

    int  alloc_slot();
    void free_slot(int slot);
    void reset_slot(int slot);
    void rollback_slot(int slot, int seq_len);

    int64_t physical_row(int slot, int logical_pos) const;
    void fill_write_row_indices(int slot, int pos_start, int n_tokens, int64_t * out) const;
    void fill_gather_row_indices(int slot, int n_kv, int64_t * out) const;

    void seq_commit(int slot, int new_seq_len);
};

} // namespace myllama