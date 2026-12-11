#pragma once

#include "engine/services/kv_cache/paged_kv_pool.h"

#include <cstdint>
#include <list>
#include <string>
#include <unordered_map>
#include <vector>

namespace myllama {

// Identity for KV reuse: never share blocks across incompatible model configs.
struct PrefixCacheProfile {
    std::string model_path;
    std::string vocab_fingerprint; // e.g. n_vocab + special ids
    int n_ctx = 0;
    int block_size = PagedKvPool::kBlockSize;
    int rope_dim = 0; // 0 = unspecified / unused in compare

    bool compatible(const PrefixCacheProfile & o) const;
};

struct PrefixCacheMetrics {
    int hits = 0;
    int misses = 0;
    int partial_hits = 0;
    int publishes = 0;
    int evictions = 0;
    int tokens_cached_total = 0; // sum of matched tokens on hits
    int tokens_prefill_avoided = 0;
    int blocks_shared = 0;
    int active_refs = 0;
    int entries = 0;
};

struct PrefixCacheLookup {
    bool hit = false;
    int  matched_tokens = 0;
    int  prefix_id = -1;      // pool PrefixEntry id to attach
    int  cache_entry_id = -1; // ReusablePrefixCache entry (for release/touch)
};

// Exact token-ID prefix matching + refcounted PagedKvPool prefixes + LRU eviction.
// No radix tree. Sits on top of the existing pool — does not allocate KV tensors.
class ReusablePrefixCache {
public:
    explicit ReusablePrefixCache(int max_entries = 64);

    void set_profile(const PrefixCacheProfile & profile);
    const PrefixCacheProfile & profile() const { return profile_; }
    void set_enabled(bool on) { enabled_ = on; }
    bool enabled() const { return enabled_; }
    void set_max_entries(int n);
    int  max_entries() const { return max_entries_; }

    // Longest exact token-ID prefix among live entries. On hit, retains an
    // active-sequence reference on the cache entry (call release_lookup later).
    PrefixCacheLookup lookup(PagedKvPool & pool, const std::vector<int32_t> & tokens);

    // Drop the active-sequence reference taken by lookup (safe if id < 0).
    void release_lookup(int cache_entry_id);

    // Publish block-aligned KV from an occupied slot after valid prefill.
    // token_len should be <= slot.seq_len; will floor to complete blocks unless
    // token_len already equals a prior full capture length.
    // Returns cache entry id or -1 if skipped.
    int publish_from_slot(PagedKvPool & pool, int slot,
                          const std::vector<int32_t> & tokens, int token_len);

    // Insert an already-captured pool prefix_id (cache takes ownership of one
    // registry retain — caller must not release_prefix while entry is live).
    int insert_captured(PagedKvPool & pool, int prefix_id,
                        const std::vector<int32_t> & tokens);

    void clear(PagedKvPool & pool);
    PrefixCacheMetrics metrics() const;
    void reset_metrics();

    // Evict LRU entries with zero active refs until under capacity.
    void evict_to_capacity(PagedKvPool & pool);

    static int common_prefix_len(const std::vector<int32_t> & a,
                                 const std::vector<int32_t> & b);
    static int align_complete_blocks(int n_tokens);

private:
    struct Entry {
        int id = 0;
        int prefix_id = -1;
        std::vector<int32_t> tokens;
        int active_refs = 0; // sequences currently using this entry
        uint64_t last_used = 0;
    };

    bool enabled_ = true;
    int max_entries_ = 64;
    PrefixCacheProfile profile_;
    PrefixCacheMetrics metrics_;
    std::unordered_map<int, Entry> entries_;
    std::list<int> lru_; // front = most recent
    std::unordered_map<int, std::list<int>::iterator> lru_pos_;
    int next_entry_id_ = 1;
    uint64_t clock_ = 1;

    void touch(int entry_id);
    void erase_entry(PagedKvPool & pool, int entry_id);
    Entry * find_best(const std::vector<int32_t> & tokens, int & matched);
};

} // namespace myllama
