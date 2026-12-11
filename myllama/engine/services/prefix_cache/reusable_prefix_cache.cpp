#include "engine/services/prefix_cache/reusable_prefix_cache.h"
#include "common.h"

#include <algorithm>

namespace myllama {

bool PrefixCacheProfile::compatible(const PrefixCacheProfile & o) const {
    if (model_path != o.model_path) return false;
    if (vocab_fingerprint != o.vocab_fingerprint) return false;
    if (n_ctx != o.n_ctx) return false;
    if (block_size != o.block_size) return false;
    if (rope_dim != 0 && o.rope_dim != 0 && rope_dim != o.rope_dim) return false;
    return true;
}

ReusablePrefixCache::ReusablePrefixCache(int max_entries) {
    set_max_entries(max_entries);
}

void ReusablePrefixCache::set_profile(const PrefixCacheProfile & profile) {
    profile_ = profile;
}

void ReusablePrefixCache::set_max_entries(int n) {
    max_entries_ = std::max(1, n);
}

int ReusablePrefixCache::common_prefix_len(const std::vector<int32_t> & a,
                                           const std::vector<int32_t> & b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    for (; i < n; i++) {
        if (a[i] != b[i]) break;
    }
    return (int) i;
}

int ReusablePrefixCache::align_complete_blocks(int n_tokens) {
    if (n_tokens <= 0) return 0;
    return (n_tokens / PagedKvPool::kBlockSize) * PagedKvPool::kBlockSize;
}

void ReusablePrefixCache::touch(int entry_id) {
    auto it = lru_pos_.find(entry_id);
    if (it == lru_pos_.end()) return;
    lru_.erase(it->second);
    lru_.push_front(entry_id);
    lru_pos_[entry_id] = lru_.begin();
    auto e = entries_.find(entry_id);
    if (e != entries_.end()) {
        e->second.last_used = clock_++;
    }
}

void ReusablePrefixCache::erase_entry(PagedKvPool & pool, int entry_id) {
    auto it = entries_.find(entry_id);
    if (it == entries_.end()) return;
    Entry & e = it->second;
    if (e.active_refs > 0) {
        MYLLAMA_ABORT("erase_entry with active_refs=%d id=%d", e.active_refs, entry_id);
    }
    if (e.prefix_id >= 0) {
        pool.release_prefix(e.prefix_id);
        e.prefix_id = -1;
    }
    auto lp = lru_pos_.find(entry_id);
    if (lp != lru_pos_.end()) {
        lru_.erase(lp->second);
        lru_pos_.erase(lp);
    }
    entries_.erase(it);
    metrics_.evictions++;
}

void ReusablePrefixCache::evict_to_capacity(PagedKvPool & pool) {
    while ((int) entries_.size() > max_entries_ && !lru_.empty()) {
        // Evict LRU with zero active refs (scan from back).
        bool removed = false;
        for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
            auto eit = entries_.find(*rit);
            if (eit == entries_.end()) continue;
            if (eit->second.active_refs > 0) continue;
            erase_entry(pool, *rit);
            removed = true;
            break;
        }
        if (!removed) break; // all remaining entries are pinned by active sequences
    }
}

ReusablePrefixCache::Entry * ReusablePrefixCache::find_best(
    const std::vector<int32_t> & tokens, int & matched) {
    matched = 0;
    Entry * best = nullptr;
    for (auto & kv : entries_) {
        Entry & e = kv.second;
        if (e.prefix_id < 0 || e.tokens.empty()) continue;
        const int common = common_prefix_len(e.tokens, tokens);
        if (common <= 0) continue;
        int usable = 0;
        if (common == (int) e.tokens.size()) {
            // Full entry match — may include a valid partial final block.
            usable = common;
        } else {
            // Truncating mid-entry: only complete blocks.
            usable = align_complete_blocks(common);
        }
        if (usable > matched) {
            matched = usable;
            best = &e;
        }
    }
    return best;
}

PrefixCacheLookup ReusablePrefixCache::lookup(PagedKvPool & pool,
                                              const std::vector<int32_t> & tokens) {
    PrefixCacheLookup out;
    if (!enabled_ || tokens.empty()) {
        metrics_.misses++;
        return out;
    }

    int matched = 0;
    Entry * best = find_best(tokens, matched);
    if (!best || matched <= 0) {
        metrics_.misses++;
        return out;
    }

    if (!pool.prefix_live(best->prefix_id)) {
        metrics_.misses++;
        return out;
    }

    int entry_id = best->id;
    int prefix_id = best->prefix_id;

    if (matched < (int) best->tokens.size()) {
        // Truncating mid-entry: only complete blocks → dedicated PrefixEntry.
        const int cloned = pool.clone_prefix_truncated(best->prefix_id, matched);
        std::vector<int32_t> sub(tokens.begin(), tokens.begin() + matched);
        entry_id = insert_captured(pool, cloned, sub);
        if (entry_id < 0) {
            metrics_.misses++;
            return out;
        }
        prefix_id = entries_[entry_id].prefix_id;
        metrics_.partial_hits++;
    }

    entries_[entry_id].active_refs++;
    touch(entry_id);
    metrics_.hits++;
    metrics_.tokens_cached_total += matched;
    metrics_.tokens_prefill_avoided += matched;
    metrics_.blocks_shared += PagedKvPool::blocks_for_seq_len(matched);
    metrics_.active_refs++;

    out.hit = true;
    out.matched_tokens = matched;
    out.prefix_id = prefix_id;
    out.cache_entry_id = entry_id;
    return out;
}

void ReusablePrefixCache::release_lookup(int cache_entry_id) {
    if (cache_entry_id < 0) return;
    auto it = entries_.find(cache_entry_id);
    if (it == entries_.end()) return;
    if (it->second.active_refs > 0) {
        it->second.active_refs--;
        if (metrics_.active_refs > 0) metrics_.active_refs--;
    }
}

int ReusablePrefixCache::insert_captured(PagedKvPool & pool, int prefix_id,
                                         const std::vector<int32_t> & tokens) {
    if (!enabled_ || prefix_id < 0 || tokens.empty()) return -1;
    if (!pool.prefix_live(prefix_id)) return -1;

    // Dedup: if identical token sequence already cached, release the new prefix
    // and bump the existing entry.
    for (auto & kv : entries_) {
        if (kv.second.tokens == tokens) {
            touch(kv.second.id);
            pool.release_prefix(prefix_id);
            return kv.second.id;
        }
    }

    evict_to_capacity(pool);
    // If still over capacity because everything is pinned, skip publish.
    if ((int) entries_.size() >= max_entries_) {
        bool any_free = false;
        for (const auto & kv : entries_) {
            if (kv.second.active_refs == 0) { any_free = true; break; }
        }
        if (!any_free && (int) entries_.size() >= max_entries_) {
            pool.release_prefix(prefix_id);
            return -1;
        }
        evict_to_capacity(pool);
    }

    Entry e;
    e.id = next_entry_id_++;
    e.prefix_id = prefix_id;
    e.tokens = tokens;
    e.active_refs = 0;
    e.last_used = clock_++;
    const int id = e.id;
    entries_[id] = std::move(e);
    lru_.push_front(id);
    lru_pos_[id] = lru_.begin();
    metrics_.publishes++;
    metrics_.entries = (int) entries_.size();
    return id;
}

int ReusablePrefixCache::publish_from_slot(PagedKvPool & pool, int slot,
                                           const std::vector<int32_t> & tokens,
                                           int token_len) {
    if (!enabled_ || slot < 0 || tokens.empty() || token_len <= 0) return -1;
    if (token_len > (int) tokens.size()) token_len = (int) tokens.size();

    // Prefer complete blocks so we never advertise uninitialized KV positions.
    int publish_len = align_complete_blocks(token_len);
    if (publish_len <= 0) return -1;

    const int prefix_id = pool.capture_prefix_range(slot, publish_len);
    std::vector<int32_t> sub(tokens.begin(), tokens.begin() + publish_len);
    return insert_captured(pool, prefix_id, sub);
}

void ReusablePrefixCache::clear(PagedKvPool & pool) {
    std::vector<int> ids;
    ids.reserve(entries_.size());
    for (const auto & kv : entries_) ids.push_back(kv.first);
    for (int id : ids) {
        auto it = entries_.find(id);
        if (it == entries_.end()) continue;
        it->second.active_refs = 0;
        erase_entry(pool, id);
    }
    metrics_ = PrefixCacheMetrics{};
}

PrefixCacheMetrics ReusablePrefixCache::metrics() const {
    PrefixCacheMetrics m = metrics_;
    m.entries = (int) entries_.size();
    m.active_refs = 0;
    for (const auto & kv : entries_) m.active_refs += kv.second.active_refs;
    return m;
}

void ReusablePrefixCache::reset_metrics() {
    const int entries = (int) entries_.size();
    int active = 0;
    for (const auto & kv : entries_) active += kv.second.active_refs;
    metrics_ = PrefixCacheMetrics{};
    metrics_.entries = entries;
    metrics_.active_refs = active;
}

} // namespace myllama
