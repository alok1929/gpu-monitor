#include "engine/services/kv_cache/paged_kv_pool.h"
#include "common.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace myllama {

int PagedKvPool::blocks_for_seq_len(int seq_len) {
    if (seq_len <= 0) return 0;
    return (seq_len + kBlockSize - 1) / kBlockSize;
}

size_t PagedKvPool::block_bytes() const {
    return (size_t) kBlockSize * (size_t) n_embd_kv * 2u * (size_t) n_layer * sizeof(float);
}

bool PagedKvPool::would_exceed_budget(int additional_blocks) const {
    if (additional_blocks <= 0) return false;
    const int new_total = n_blocks + additional_blocks;
    if (cfg.max_blocks > 0 && new_total > cfg.max_blocks) return true;
    if (cfg.max_bytes > 0) {
        const size_t need = (size_t) new_total * block_bytes();
        if (need > cfg.max_bytes) return true;
    }
    return false;
}

bool PagedKvPool::alloc_tensors(int n_blocks_total) {
    if (n_blocks_total <= 0) return false;
    const int new_pool_rows = n_blocks_total * kBlockSize;

    const size_t n_tensors = (size_t) n_layer * 2;
    ggml_init_params ip = { ggml_tensor_overhead() * n_tensors, nullptr, true };
    ggml_context * new_ctx = ggml_init(ip);
    if (!new_ctx) return false;

    std::vector<ggml_tensor *> new_k(n_layer);
    std::vector<ggml_tensor *> new_v(n_layer);
    for (int il = 0; il < n_layer; il++) {
        new_k[il] = ggml_new_tensor_2d(new_ctx, GGML_TYPE_F32, n_embd_kv, new_pool_rows);
        new_v[il] = ggml_new_tensor_2d(new_ctx, GGML_TYPE_F32, n_embd_kv, new_pool_rows);
        ggml_format_name(new_k[il], "kv_k_%d", il);
        ggml_format_name(new_v[il], "kv_v_%d", il);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors_from_buft(new_ctx, buft);
    if (!new_buf) {
        ggml_free(new_ctx);
        return false;
    }

    const size_t row_bytes = (size_t) n_embd_kv * sizeof(float);
    const int old_rows = pool_rows;
    if (ctx && buf && old_rows > 0) {
        const size_t copy_bytes = (size_t) old_rows * row_bytes;
        for (int il = 0; il < n_layer; il++) {
            std::vector<char> tmp(copy_bytes);
            ggml_backend_tensor_get(k[il], tmp.data(), 0, copy_bytes);
            ggml_backend_tensor_set(new_k[il], tmp.data(), 0, copy_bytes);
            ggml_backend_tensor_get(v[il], tmp.data(), 0, copy_bytes);
            ggml_backend_tensor_set(new_v[il], tmp.data(), 0, copy_bytes);
        }
    }

    if (buf) ggml_backend_buffer_free(buf);
    if (ctx) ggml_free(ctx);
    ctx = new_ctx;
    buf = new_buf;
    k = std::move(new_k);
    v = std::move(new_v);
    pool_rows = new_pool_rows;
    n_blocks = n_blocks_total;
    return true;
}

void PagedKvPool::note_peak_live() {
    int live = 0;
    for (int r : block_refcount) if (r > 0) live++;
    if (live > peak_blocks_live_) peak_blocks_live_ = live;
    const size_t bytes = (size_t) n_blocks * block_bytes();
    if (bytes > peak_bytes_) peak_bytes_ = bytes;
}

void PagedKvPool::init(ggml_backend_t backend_, int n_layer_, int n_embd_kv_, int n_ctx, int max_slots_,
                       PagedKvPoolConfig config) {
    free();

    backend   = backend_;
    n_layer   = n_layer_;
    n_embd_kv = n_embd_kv_;
    max_slots = max_slots_;
    cfg       = config;

    int start_blocks = cfg.initial_blocks;
    if (start_blocks <= 0) {
        const int max_tokens = n_ctx * max_slots;
        start_blocks = (max_tokens + kBlockSize - 1) / kBlockSize;
    }
    if (cfg.max_blocks > 0) start_blocks = std::min(start_blocks, cfg.max_blocks);
    if (start_blocks < 1) start_blocks = 1;

    if (!alloc_tensors(start_blocks)) MYLLAMA_ABORT("paged KV alloc failed");
    initial_blocks_ = n_blocks;

    free_blocks.resize(n_blocks);
    for (int i = 0; i < n_blocks; i++) free_blocks[i] = n_blocks - 1 - i;
    block_refcount.assign(n_blocks, 0);
    prefixes.clear();
    next_prefix_id = 1;
    peak_blocks_live_ = 0;
    peak_bytes_ = (size_t) n_blocks * block_bytes();
    growth_ops_ = 0;
    alloc_failures_ = 0;
    blocks_reused_ = 0;
    slots.resize(max_slots);
}

void PagedKvPool::free() {
    if (buf) { ggml_backend_buffer_free(buf); buf = nullptr; }
    if (ctx) { ggml_free(ctx); ctx = nullptr; }
    k.clear();
    v.clear();
    slots.clear();
    free_blocks.clear();
    block_refcount.clear();
    prefixes.clear();
    next_prefix_id = 1;
    backend = nullptr;
    n_blocks = 0;
    pool_rows = 0;
}

bool PagedKvPool::grow_pool(int additional_blocks) {
    if (additional_blocks <= 0) return false;
    if (would_exceed_budget(additional_blocks)) {
        alloc_failures_++;
        return false;
    }
    const int old_n = n_blocks;
    const int new_n = old_n + additional_blocks;
    if (!alloc_tensors(new_n)) {
        alloc_failures_++;
        return false;
    }

    block_refcount.resize(new_n, 0);
    for (int i = new_n - 1; i >= old_n; i--) free_blocks.push_back(i);
    growth_ops_++;
    note_peak_live();
    return true;
}

AllocStatus PagedKvPool::try_alloc_block(int & out_block) {
    if (!free_blocks.empty()) {
        out_block = free_blocks.back();
        free_blocks.pop_back();
        block_refcount[out_block] = 1;
        blocks_reused_++;
        note_peak_live();
        return AllocStatus::Ok;
    }

    const int grow = cfg.grow_blocks > 0 ? cfg.grow_blocks : 32;
    if (would_exceed_budget(grow)) {
        alloc_failures_++;
        return AllocStatus::WouldExceedBudget;
    }
    if (!grow_pool(grow)) {
        return AllocStatus::OutOfCapacity;
    }
    if (free_blocks.empty()) {
        alloc_failures_++;
        return AllocStatus::OutOfCapacity;
    }
    out_block = free_blocks.back();
    free_blocks.pop_back();
    block_refcount[out_block] = 1;
    note_peak_live();
    return AllocStatus::Ok;
}

int PagedKvPool::alloc_block_strict() {
    int b = -1;
    const AllocStatus st = try_alloc_block(b);
    if (st != AllocStatus::Ok) MYLLAMA_ABORT("KV pool out of blocks");
    return b;
}

void PagedKvPool::retain_block(int block) {
    if (block < 0 || block >= n_blocks) MYLLAMA_ABORT("retain bad block %d", block);
    if (block_refcount[block] <= 0) MYLLAMA_ABORT("retain free block %d", block);
    block_refcount[block]++;
}

void PagedKvPool::release_block(int block) {
    if (block < 0 || block >= n_blocks) MYLLAMA_ABORT("release bad block %d", block);
    if (block_refcount[block] <= 0) MYLLAMA_ABORT("double-free block %d", block);
    if (--block_refcount[block] == 0) {
        free_blocks.push_back(block);
    }
}

void PagedKvPool::copy_block_data(int dst_block, int src_block) {
    const size_t row_bytes = (size_t) n_embd_kv * sizeof(float);
    const size_t block_bytes = row_bytes * (size_t) kBlockSize;
    std::vector<char> tmp(block_bytes);
    for (int il = 0; il < n_layer; il++) {
        const size_t src_off = (size_t) src_block * (size_t) kBlockSize * row_bytes;
        const size_t dst_off = (size_t) dst_block * (size_t) kBlockSize * row_bytes;
        ggml_backend_tensor_get(k[il], tmp.data(), src_off, block_bytes);
        ggml_backend_tensor_set(k[il], tmp.data(), dst_off, block_bytes);
        ggml_backend_tensor_get(v[il], tmp.data(), src_off, block_bytes);
        ggml_backend_tensor_set(v[il], tmp.data(), dst_off, block_bytes);
    }
}

void PagedKvPool::release_slot_pages(Slot & S) {
    for (int b : S.page_blocks) release_block(b);
    S.page_blocks.clear();
    S.seq_len = 0;
    S.prefix_id = -1;
    S.prefix_blocks = 0;
}

int PagedKvPool::alloc_slot() {
    for (int i = 0; i < max_slots; i++) {
        if (!slots[i].used) {
            slots[i].used = true;
            slots[i].seq_len = 0;
            slots[i].page_blocks.clear();
            slots[i].prefix_id = -1;
            slots[i].prefix_blocks = 0;
            return i;
        }
    }
    MYLLAMA_ABORT("no free KV slots (max_slots=%d)", max_slots);
}

void PagedKvPool::free_slot(int slot) {
    if (slot < 0 || slot >= max_slots) return;
    if (!slots[slot].used) return;
    release_slot_pages(slots[slot]);
    slots[slot] = Slot{};
}

void PagedKvPool::reset_slot(int slot) {
    free_slot(slot);
    slots[slot].used = true;
}

void PagedKvPool::rollback_slot(int slot, int seq_len) {
    if (slot < 0 || slot >= max_slots) MYLLAMA_ABORT("bad slot %d", slot);
    Slot & S = slots[slot];
    if (seq_len < 0 || seq_len > S.seq_len) {
        MYLLAMA_ABORT("rollback slot %d to %d (seq_len=%d)", slot, seq_len, S.seq_len);
    }
    if (S.prefix_id >= 0 && seq_len < S.prefix_blocks * kBlockSize &&
        seq_len < prefix_token_len(S.prefix_id)) {
        const int plen = prefix_token_len(S.prefix_id);
        if (seq_len != plen) {
            MYLLAMA_ABORT("rollback into shared prefix (slot=%d seq_len=%d prefix=%d)",
                          slot, seq_len, plen);
        }
    }
    const int need_blocks = blocks_for_seq_len(seq_len);
    while ((int) S.page_blocks.size() > need_blocks) {
        release_block(S.page_blocks.back());
        S.page_blocks.pop_back();
    }
    S.seq_len = seq_len;
    if (S.prefix_id >= 0) {
        const int plen = prefix_token_len(S.prefix_id);
        if (seq_len < plen) {
            S.prefix_id = -1;
            S.prefix_blocks = 0;
        } else {
            S.prefix_blocks = std::min(S.prefix_blocks, need_blocks);
        }
    }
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

bool PagedKvPool::seq_commit(int slot, int new_seq_len) {
    Slot & S = slots[slot];
    if (!S.used) MYLLAMA_ABORT("seq_commit on free slot %d", slot);
    const int need_blocks = blocks_for_seq_len(new_seq_len);
    const int had_blocks = (int) S.page_blocks.size();
    Slot snapshot = S;

    while ((int) S.page_blocks.size() < need_blocks) {
        int b = -1;
        const AllocStatus st = try_alloc_block(b);
        if (st != AllocStatus::Ok) {
            while ((int) S.page_blocks.size() > had_blocks) {
                release_block(S.page_blocks.back());
                S.page_blocks.pop_back();
            }
            S.seq_len = snapshot.seq_len;
            return false;
        }
        S.page_blocks.push_back(b);
    }
    S.seq_len = new_seq_len;
    note_peak_live();
    return true;
}

int PagedKvPool::capture_prefix(int slot) {
    if (slot < 0 || slot >= max_slots || !slots[slot].used) {
        MYLLAMA_ABORT("capture_prefix bad slot %d", slot);
    }
    Slot & S = slots[slot];
    if (S.seq_len <= 0) MYLLAMA_ABORT("capture_prefix empty slot %d", slot);
    return capture_prefix_range(slot, S.seq_len);
}

int PagedKvPool::capture_prefix_range(int slot, int token_len) {
    if (slot < 0 || slot >= max_slots || !slots[slot].used) {
        MYLLAMA_ABORT("capture_prefix_range bad slot %d", slot);
    }
    Slot & S = slots[slot];
    if (token_len <= 0 || token_len > S.seq_len) {
        MYLLAMA_ABORT("capture_prefix_range bad len %d (seq_len=%d)", token_len, S.seq_len);
    }
    const int n_blocks = blocks_for_seq_len(token_len);
    if (n_blocks > (int) S.page_blocks.size()) {
        MYLLAMA_ABORT("capture_prefix_range blocks missing slot=%d", slot);
    }

    PrefixEntry e;
    e.live = true;
    e.token_len = token_len;
    e.blocks.assign(S.page_blocks.begin(), S.page_blocks.begin() + n_blocks);
    for (int b : e.blocks) retain_block(b);

    const int id = next_prefix_id++;
    if ((int) prefixes.size() <= id) prefixes.resize(id + 1);
    prefixes[id] = std::move(e);

    // Keep slot bookkeeping aligned with the longest capture on this slot.
    if (token_len == S.seq_len) {
        S.prefix_id = id;
        S.prefix_blocks = n_blocks;
    }
    return id;
}

int PagedKvPool::clone_prefix_truncated(int prefix_id, int token_len) {
    if (prefix_id < 0 || prefix_id >= (int) prefixes.size() || !prefixes[prefix_id].live) {
        MYLLAMA_ABORT("clone_prefix_truncated bad prefix_id %d", prefix_id);
    }
    const PrefixEntry & P = prefixes[prefix_id];
    if (token_len <= 0 || token_len > P.token_len) {
        MYLLAMA_ABORT("clone_prefix_truncated bad len %d (src=%d)", token_len, P.token_len);
    }
    const int n_blocks = blocks_for_seq_len(token_len);
    if (n_blocks > (int) P.blocks.size()) {
        MYLLAMA_ABORT("clone_prefix_truncated blocks missing id=%d", prefix_id);
    }

    PrefixEntry e;
    e.live = true;
    e.token_len = token_len;
    e.blocks.assign(P.blocks.begin(), P.blocks.begin() + n_blocks);
    for (int b : e.blocks) retain_block(b);

    const int id = next_prefix_id++;
    if ((int) prefixes.size() <= id) prefixes.resize(id + 1);
    prefixes[id] = std::move(e);
    return id;
}

bool PagedKvPool::prefix_live(int prefix_id) const {
    return prefix_id >= 0 && prefix_id < (int) prefixes.size() && prefixes[prefix_id].live;
}

void PagedKvPool::attach_prefix(int slot, int prefix_id) {
    if (slot < 0 || slot >= max_slots || !slots[slot].used) {
        MYLLAMA_ABORT("attach_prefix bad slot %d", slot);
    }
    if (prefix_id < 0 || prefix_id >= (int) prefixes.size() || !prefixes[prefix_id].live) {
        MYLLAMA_ABORT("attach_prefix bad prefix_id %d", prefix_id);
    }
    Slot & S = slots[slot];
    if (S.seq_len != 0 || !S.page_blocks.empty()) {
        MYLLAMA_ABORT("attach_prefix requires empty slot %d (seq_len=%d)", slot, S.seq_len);
    }
    const PrefixEntry & P = prefixes[prefix_id];
    S.page_blocks = P.blocks;
    for (int b : S.page_blocks) retain_block(b);
    S.seq_len = P.token_len;
    S.prefix_id = prefix_id;
    S.prefix_blocks = (int) P.blocks.size();
}

void PagedKvPool::release_prefix(int prefix_id) {
    if (prefix_id < 0 || prefix_id >= (int) prefixes.size() || !prefixes[prefix_id].live) return;
    PrefixEntry & P = prefixes[prefix_id];
    for (int b : P.blocks) release_block(b);
    P.live = false;
    P.blocks.clear();
    P.token_len = 0;
}

int PagedKvPool::prefix_token_len(int prefix_id) const {
    if (prefix_id < 0 || prefix_id >= (int) prefixes.size() || !prefixes[prefix_id].live) {
        MYLLAMA_ABORT("prefix_token_len bad id %d", prefix_id);
    }
    return prefixes[prefix_id].token_len;
}

bool PagedKvPool::ensure_private(int slot, int pos_start, int n_tokens) {
    if (n_tokens <= 0) return true;
    if (slot < 0 || slot >= max_slots || !slots[slot].used) {
        MYLLAMA_ABORT("ensure_private bad slot %d", slot);
    }
    Slot & S = slots[slot];
    const int pos_end = pos_start + n_tokens;
    if (pos_end > S.seq_len) {
        if (pos_start > S.seq_len) {
            MYLLAMA_ABORT("ensure_private gap slot=%d pos_start=%d seq_len=%d",
                          slot, pos_start, S.seq_len);
        }
    }
    const int first_block = pos_start / kBlockSize;
    const int last_block  = (pos_end - 1) / kBlockSize;
    for (int lb = first_block; lb <= last_block; lb++) {
        if (lb < 0 || lb >= (int) S.page_blocks.size()) {
            MYLLAMA_ABORT("ensure_private page %d missing (slot=%d)", lb, slot);
        }
        const int old_b = S.page_blocks[lb];
        if (block_refcount[old_b] <= 1) continue;
        int new_b = -1;
        if (try_alloc_block(new_b) != AllocStatus::Ok) return false;
        copy_block_data(new_b, old_b);
        S.page_blocks[lb] = new_b;
        release_block(old_b);
    }
    return true;
}

int PagedKvPool::block_ref(int block) const {
    if (block < 0 || block >= n_blocks) return 0;
    return block_refcount[block];
}

bool PagedKvPool::has_block_budget(int extra_blocks) const {
    if (extra_blocks <= 0) return true;
    int available = (int) free_blocks.size();
    int cap = n_blocks;
    const int grow = cfg.grow_blocks > 0 ? cfg.grow_blocks : 32;
    const int max_b = cfg.max_blocks > 0 ? cfg.max_blocks : 1 << 28;
    while (available < extra_blocks && cap < max_b) {
        const int add = std::min(grow, max_b - cap);
        if (add <= 0) break;
        if (cfg.max_bytes > 0 && (size_t) (cap + add) * block_bytes() > cfg.max_bytes) break;
        cap += add;
        available += add;
    }
    return available >= extra_blocks;
}

PoolStats PagedKvPool::stats() const {
    PoolStats s;
    s.initial_capacity_blocks = initial_blocks_;
    s.current_capacity_blocks = n_blocks;
    s.free_blocks = (int) free_blocks.size();
    int shared = 0;
    int priv = 0;
    for (int r : block_refcount) {
        if (r > 0) {
            s.allocated_blocks++;
            if (r > 1) shared++;
            else priv++;
        }
    }
    s.shared_blocks = shared;
    s.private_blocks = priv;
    s.peak_allocated_blocks = peak_blocks_live_;
    s.growth_operations = growth_ops_;
    s.bytes_committed = (size_t) n_blocks * block_bytes();
    s.peak_committed_bytes = peak_bytes_;
    s.allocation_failures = alloc_failures_;
    s.blocks_reused = blocks_reused_;
    return s;
}

PagedKvPool::Utilization PagedKvPool::utilization() const {
    Utilization u;
    u.max_blocks = n_blocks;
    for (const Slot & S : slots) {
        if (S.used) u.slots_in_use++;
    }
    for (int r : block_refcount) {
        if (r > 0) u.blocks_in_use++;
    }
    return u;
}

} // namespace myllama