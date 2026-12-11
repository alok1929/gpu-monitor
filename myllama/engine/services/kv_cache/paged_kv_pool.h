#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace myllama {

struct PagedKvPoolConfig {
    // Physical blocks at startup. 0 = legacy ceil(n_ctx * max_slots / kBlockSize).
    int initial_blocks = 0;
    int grow_blocks    = 32;
    int max_blocks     = 0; // 0 = no block cap
    size_t max_bytes   = 0; // 0 = use max_blocks only
};

enum class AllocStatus {
    Ok,
    WouldExceedBudget,
    OutOfCapacity,
};

struct PoolStats {
    int initial_capacity_blocks = 0;
    int current_capacity_blocks = 0;
    int allocated_blocks        = 0;
    int free_blocks             = 0;
    int shared_blocks           = 0;
    int private_blocks          = 0;
    int peak_allocated_blocks   = 0;
    int growth_operations       = 0;
    size_t bytes_committed      = 0;
    size_t peak_committed_bytes = 0;
    int allocation_failures     = 0;
    int blocks_reused           = 0;
};

struct PagedKvPool {
    static constexpr int kBlockSize = 16;

    int n_layer   = 0;
    int n_embd_kv = 0;
    int n_blocks  = 0;
    int pool_rows = 0;
    int max_slots = 0;

    PagedKvPoolConfig cfg;
    ggml_backend_t        backend = nullptr;
    ggml_context        * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> k;
    std::vector<ggml_tensor *> v;

    struct Slot {
        bool              used = false;
        int               seq_len = 0;
        std::vector<int>  page_blocks;
        int               prefix_id = -1;
        int               prefix_blocks = 0;
    };
    std::vector<Slot> slots;
    std::vector<int>  free_blocks;
    std::vector<int>  block_refcount;

    struct PrefixEntry {
        bool             live = false;
        int              token_len = 0;
        std::vector<int> blocks;
    };
    std::vector<PrefixEntry> prefixes;
    int next_prefix_id = 1;

    int initial_blocks_   = 0;
    int peak_blocks_live_ = 0;
    size_t peak_bytes_    = 0;
    int growth_ops_       = 0;
    int alloc_failures_   = 0;
    int blocks_reused_    = 0;

    void init(ggml_backend_t backend, int n_layer_, int n_embd_kv_, int n_ctx, int max_slots_,
              PagedKvPoolConfig config = {});
    void free();

    int  alloc_slot();
    void free_slot(int slot);
    void reset_slot(int slot);
    void rollback_slot(int slot, int seq_len);

    int64_t physical_row(int slot, int logical_pos) const;
    void fill_write_row_indices(int slot, int pos_start, int n_tokens, int64_t * out) const;
    void fill_gather_row_indices(int slot, int n_kv, int64_t * out) const;

    bool seq_commit(int slot, int new_seq_len);
    bool ensure_private(int slot, int pos_start, int n_tokens);

    int  capture_prefix(int slot);
    // Capture first token_len tokens from an occupied slot (token_len <= seq_len).
    // Prefer block-aligned token_len so the last published block is fully valid.
    int  capture_prefix_range(int slot, int token_len);
    // New PrefixEntry sharing the first token_len tokens of an existing prefix.
    int  clone_prefix_truncated(int prefix_id, int token_len);
    void attach_prefix(int slot, int prefix_id);
    void release_prefix(int prefix_id);
    int  prefix_token_len(int prefix_id) const;
    bool prefix_live(int prefix_id) const;

    AllocStatus try_alloc_block(int & out_block);
    bool grow_pool(int additional_blocks);

    int block_ref(int block) const;
    size_t block_bytes() const;
    PoolStats stats() const;
    static int blocks_for_seq_len(int seq_len);
    // Whether extra physical blocks can be obtained (free list + growth within budget).
    bool has_block_budget(int extra_blocks) const;

    struct Utilization {
        int slots_in_use = 0;
        int blocks_in_use = 0;
        int max_blocks = 0;
    };
    Utilization utilization() const;

private:
    bool alloc_tensors(int n_blocks_total);
    void note_peak_live();
    bool would_exceed_budget(int additional_blocks) const;

    int  alloc_block_strict();
    void retain_block(int block);
    void release_block(int block);
    void copy_block_data(int dst_block, int src_block);
    void release_slot_pages(Slot & S);
};

} // namespace myllama