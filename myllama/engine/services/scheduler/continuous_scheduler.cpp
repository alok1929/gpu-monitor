#include "engine/services/scheduler/continuous_scheduler.h"
#include "engine/model_runner.h"
#include "tokenizer/vocab.h"
#include "common.h"

#include <algorithm>
#include <cstdio>

namespace myllama {

ContinuousScheduler::ContinuousScheduler(SchedulerLimits limits) : limits_(limits) {
    if (limits_.max_active < 1) limits_.max_active = 1;
    epoch_ms_ = now_ms();
}

int64_t ContinuousScheduler::now_ms() {
    using clock = ScheduledRequest::clock;
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        clock::now().time_since_epoch()).count();
}

void ContinuousScheduler::reset_stats() {
    stats_ = SchedulerStats{};
}

int ContinuousScheduler::submit(ScheduledRequest req, int stagger_index, int stagger_ms) {
    const int id = req.request_id > 0 ? req.request_id : next_id_++;
    req.request_id = id;
    req.state = SequenceState::Waiting;
    req.enqueued_at = ScheduledRequest::clock::now();
    if (stagger_ms > 0) {
        req.admit_after_ms = epoch_ms_ + (int64_t) stagger_index * stagger_ms;
    } else {
        req.admit_after_ms = 0;
    }
    if (req.full_prompt_tokens.empty()) req.full_prompt_tokens = req.prompt_tokens;
    if (req.prefix_id < 0 && shared_prefix_id_ >= 0) req.prefix_id = shared_prefix_id_;
    by_id_[id] = std::move(req);
    waiting_.push_back(id);
    return id;
}

bool ContinuousScheduler::cancel(int request_id) {
    auto it = by_id_.find(request_id);
    if (it == by_id_.end()) return false;
    ScheduledRequest & r = it->second;
    if (r.state == SequenceState::Completed || r.state == SequenceState::Cancelled) return false;
    r.state = SequenceState::Cancelled;
    r.done = true;
    stats_.cancelled_count++;
    return true;
}

void ContinuousScheduler::attach_shared_prefix(int prefix_id) {
    shared_prefix_id_ = prefix_id;
}

int ContinuousScheduler::extra_blocks_for(const ScheduledRequest & req, int prefix_len) const {
    const int total_tokens = prefix_len + (int) req.prompt_tokens.size() + req.max_new_tokens;
    const int need = PagedKvPool::blocks_for_seq_len(total_tokens);
    return need;
}

bool ContinuousScheduler::estimate_kv_for_admit(const ScheduledRequest & req, int prefix_len_tokens,
                                                const PagedKvPool & pool) const {
    int prefix_blocks = 0;
    if (req.prefix_id >= 0 && req.prefix_id < (int) pool.prefixes.size() &&
        pool.prefixes[req.prefix_id].live) {
        prefix_blocks = (int) pool.prefixes[req.prefix_id].blocks.size();
    }
    const int need = extra_blocks_for(req, prefix_len_tokens);
    const int extra = std::max(0, need - prefix_blocks);
    return pool.has_block_budget(extra);
}

bool ContinuousScheduler::try_admit_one(ModelRunner & runner) {
    const int64_t t = now_ms();
    for (auto it = waiting_kv_.begin(); it != waiting_kv_.end(); ++it) {
        const int id = *it;
        auto found = by_id_.find(id);
        if (found == by_id_.end()) continue;
        if (found->second.admit_after_ms > t) continue;
        if (active_count_ >= limits_.max_active) return false;
        // retry KV waiting at front
        waiting_kv_.erase(it);
        waiting_.push_front(id);
        found->second.state = SequenceState::Waiting;
        break;
    }

    if (waiting_.empty()) return false;
    if (active_count_ >= limits_.max_active) return false;

    const int id = waiting_.front();
    auto it = by_id_.find(id);
    if (it == by_id_.end()) {
        waiting_.pop_front();
        return false;
    }
    ScheduledRequest & r = it->second;
    if (r.state != SequenceState::Waiting) {
        waiting_.pop_front();
        return false;
    }
    if (r.admit_after_ms > t) return false;

    // Cross-request reusable cache (exact token prefix). Manual shared_prefix_id
    // / explicit req.prefix_id still take precedence when already set.
    const bool cache_applied_now =
        (r.prefix_id < 0 && prefix_cache_ && prefix_cache_->enabled());
    apply_reusable_prefix_cache(runner, r);

    int prefix_len = 0;
    if (r.prefix_id >= 0) prefix_len = runner.prefix_len(r.prefix_id);
    if (!estimate_kv_for_admit(r, prefix_len, runner.kv.pool)) {
        if (cache_applied_now && r.cache_entry_id >= 0) {
            prefix_cache_->release_lookup(r.cache_entry_id);
            r.cache_entry_id = -1;
            r.cached_prefix_tokens = 0;
            r.prefix_id = (shared_prefix_id_ >= 0) ? shared_prefix_id_ : -1;
            r.prompt_tokens = r.full_prompt_tokens;
        }
        r.state = SequenceState::WaitingForKv;
        waiting_.pop_front();
        waiting_kv_.push_back(id);
        stats_.admission_failures_kv++;
        return false;
    }

    const int slot = (r.prefix_id >= 0) ? runner.open_sequence(r.prefix_id)
                                          : runner.kv.pool.alloc_slot();
    if (r.prefix_id >= 0) prefix_users_++;
    r.slot = slot;
    r.pos_start = prefix_len;
    r.prefill_offset = 0;
    r.state = SequenceState::Prefilling;
    const auto now = ScheduledRequest::clock::now();
    r.admitted_at = now;
    stats_.admission_latency_sum_ms +=
        std::chrono::duration<double, std::milli>(now - r.enqueued_at).count();
    stats_.admission_latency_count++;
    waiting_.pop_front();
    active_count_++;
    stats_.admissions++;
    return true;
}

int ContinuousScheduler::admit_waiting(ModelRunner & runner) {
    int n = 0;
    while (try_admit_one(runner)) n++;
    return n;
}

int ContinuousScheduler::chunk_size_for(const ScheduledRequest & r) const {
    const int rest = (int) r.prompt_tokens.size() - r.prefill_offset;
    if (rest <= 0) return 0;
    if (limits_.prefill_chunk <= 0) return rest;
    int chunk = std::min(limits_.prefill_chunk, rest);
    if (chunk < 8 && r.prefill_offset + chunk < (int) r.prompt_tokens.size()) {
        chunk = std::min(8, rest);
    }
    return chunk;
}

bool ContinuousScheduler::prefill_batch(ModelRunner & runner) {
    std::vector<BatchSequence> batch;
    std::vector<int> ids;
    std::vector<int> chunks;
    for (auto & kv : by_id_) {
        ScheduledRequest & r = kv.second;
        if (r.state != SequenceState::Prefilling || r.slot < 0) continue;
        if (r.prefill_offset >= (int) r.prompt_tokens.size()) {
            // Full cache hit: nothing to prefill; still publish if we computed KV.
            maybe_publish_prefix(runner, r);
            r.state = SequenceState::Decoding;
            continue;
        }
        const int chunk = chunk_size_for(r);
        if (chunk <= 0) continue;
        std::vector<int32_t> piece(r.prompt_tokens.begin() + r.prefill_offset,
                                   r.prompt_tokens.begin() + r.prefill_offset + chunk);
        batch.push_back({r.slot, piece, r.pos_start + r.prefill_offset});
        ids.push_back(r.request_id);
        chunks.push_back(chunk);
    }
    if (batch.empty()) return false;

    const auto t0 = ScheduledRequest::clock::now();
    BatchForwardResult fwd = runner.forward_continuous_batch(batch);
    stats_.suffix_prefill_ms += std::chrono::duration<double, std::milli>(
        ScheduledRequest::clock::now() - t0).count();

    if (!fwd.ok) {
        for (int id : ids) {
            ScheduledRequest & r = by_id_[id];
            if (r.slot >= 0) {
                finish_request(runner, r);
            }
            r.state = SequenceState::WaitingForKv;
            waiting_kv_.push_back(id);
        }
        stats_.admission_failures_kv += (int) ids.size();
        return false;
    }

    stats_.forward_calls++;
    for (size_t i = 0; i < ids.size(); i++) {
        ScheduledRequest & r = by_id_[ids[i]];
        r.seed_logits = fwd.logits[i];
        r.prefill_offset += chunks[i];
        if (r.prefill_offset >= (int) r.prompt_tokens.size()) {
            // Publish while the slot still holds prompt KV (decode may close it).
            maybe_publish_prefix(runner, r);
            r.state = SequenceState::Decoding;
        }
    }
    return true;
}

int ContinuousScheduler::decode_one_step(ModelRunner & runner, const Vocab & vocab,
                                           bool close_finished) {
    std::vector<DecodeRequest> reqs;
    std::vector<int> ids;
    for (auto & kv : by_id_) {
        ScheduledRequest & r = kv.second;
        if (r.state != SequenceState::Decoding || r.done) continue;
        DecodeRequest d;
        d.slot = r.slot;
        d.max_new_tokens = r.max_new_tokens;
        d.eos_id = r.eos_id >= 0 ? r.eos_id : vocab.eos_id;
        d.out = r.out;
        d.text = r.text;
        d.seed_logits = r.seed_logits;
        d.done = r.done;
        reqs.push_back(std::move(d));
        ids.push_back(r.request_id);
    }
    if (reqs.empty()) return 0;

    DecodeStepResult step = decode_batch_step(runner, vocab, reqs, close_finished);
    if (!step.ran && step.active_count == 0) {
        // May have finished via seed-only EOS.
    }
    stats_.forward_calls += step.partial.steps;
    if (step.active_count > 0) {
        stats_.decode_active_sum += step.active_count;
        stats_.decode_active_steps++;
        stats_.max_decode_batch = std::max(stats_.max_decode_batch, step.active_count);
    }

    int completed = 0;
    for (size_t i = 0; i < ids.size(); i++) {
        ScheduledRequest & r = by_id_[ids[i]];
        const std::string prev = r.text;
        r.out = reqs[i].out;
        r.text = reqs[i].text;
        r.seed_logits = reqs[i].seed_logits;
        r.done = reqs[i].done;
        r.slot = reqs[i].slot;
        if (r.done) {
            r.state = SequenceState::Completed;
            if (close_finished) finish_request(runner, r);
            stats_.completed_count++;
            completed++;
        }
        (void) prev;
    }
    return completed;
}

int ContinuousScheduler::decode_active(ModelRunner & runner, const Vocab & vocab,
                                         bool close_finished) {
    std::vector<DecodeRequest> reqs;
    std::vector<int> ids;
    for (auto & kv : by_id_) {
        ScheduledRequest & r = kv.second;
        if (r.state != SequenceState::Decoding || r.done) continue;
        DecodeRequest d;
        d.slot = r.slot;
        d.max_new_tokens = r.max_new_tokens;
        d.eos_id = r.eos_id >= 0 ? r.eos_id : vocab.eos_id;
        d.out = r.out;
        d.text = r.text;
        d.seed_logits = r.seed_logits;
        d.done = r.done;
        reqs.push_back(std::move(d));
        ids.push_back(r.request_id);
    }
    if (reqs.empty()) return 0;

    DecodeBatchStats st = decode_batch(runner, vocab, reqs, close_finished);
    stats_.decode_ms += st.decode_ms;
    stats_.forward_calls += st.steps;
    if (!st.active_per_step.empty()) {
        for (int a : st.active_per_step) {
            stats_.decode_active_sum += a;
            stats_.decode_active_steps++;
            stats_.max_decode_batch = std::max(stats_.max_decode_batch, a);
        }
    }

    int completed = 0;
    for (size_t i = 0; i < ids.size(); i++) {
        ScheduledRequest & r = by_id_[ids[i]];
        r.out = reqs[i].out;
        r.text = reqs[i].text;
        r.seed_logits = reqs[i].seed_logits;
        r.done = reqs[i].done;
        r.slot = reqs[i].slot;
        if (r.done) {
            r.state = SequenceState::Completed;
            if (close_finished) finish_request(runner, r);
            stats_.completed_count++;
            completed++;
        }
    }
    return completed;
}

void ContinuousScheduler::mark_ready_for_decode(int request_id, int slot,
                                                 std::vector<float> seed_logits) {
    auto it = by_id_.find(request_id);
    if (it == by_id_.end()) return;
    ScheduledRequest & r = it->second;
    r.slot = slot;
    r.seed_logits = std::move(seed_logits);
    r.state = SequenceState::Decoding;
    r.prefill_offset = (int) r.prompt_tokens.size();
}

void ContinuousScheduler::apply_reusable_prefix_cache(ModelRunner & runner,
                                                      ScheduledRequest & r) {
    if (!prefix_cache_ || !prefix_cache_->enabled()) return;
    if (r.prefix_id >= 0) return; // explicit / batch shared prefix already bound
    if (r.full_prompt_tokens.empty()) r.full_prompt_tokens = r.prompt_tokens;
    if (r.full_prompt_tokens.empty()) return;

    PrefixCacheLookup hit = prefix_cache_->lookup(runner.kv.pool, r.full_prompt_tokens);
    if (!hit.hit || hit.matched_tokens <= 0) {
        stats_.prefix_cache_misses++;
        return;
    }
    int matched = hit.matched_tokens;
    // Always leave ≥1 token for a suffix prefill (seed_logits for decode).
    if (matched >= (int) r.full_prompt_tokens.size()) {
        const int want = ReusablePrefixCache::align_complete_blocks(
            (int) r.full_prompt_tokens.size() - 1);
        if (want <= 0) {
            prefix_cache_->release_lookup(hit.cache_entry_id);
            stats_.prefix_cache_misses++;
            return;
        }
        matched = want;
    }
    if (matched < hit.matched_tokens) {
        // Attach a truncated PrefixEntry; keep cache entry ref for LRU/lifetime.
        r.prefix_id = runner.kv.pool.clone_prefix_truncated(hit.prefix_id, matched);
        // Cloned prefix is owned by this request until finish_request; release then.
        r.owned_pool_prefix = true;
    } else {
        r.prefix_id = hit.prefix_id;
        r.owned_pool_prefix = false;
    }
    stats_.prefix_cache_hits++;
    stats_.prefix_cache_tokens_avoided += matched;
    r.cache_entry_id = hit.cache_entry_id;
    r.cached_prefix_tokens = matched;
    r.prompt_tokens.assign(r.full_prompt_tokens.begin() + matched,
                           r.full_prompt_tokens.end());
}

void ContinuousScheduler::maybe_publish_prefix(ModelRunner & runner, ScheduledRequest & r) {
    if (!prefix_cache_ || !prefix_cache_->enabled()) return;
    if (!r.publish_prefix || r.prefix_published) return;
    if (r.slot < 0) return;
    if (r.full_prompt_tokens.empty()) return;
    // Slot must hold at least the prompt KV (decode may have extended seq_len).
    const int prompt_len = (int) r.full_prompt_tokens.size();
    if (r.slot >= (int) runner.kv.pool.slots.size() || !runner.kv.pool.slots[r.slot].used) return;
    if (runner.kv.pool.slots[r.slot].seq_len < prompt_len) return;
    const int id = prefix_cache_->publish_from_slot(
        runner.kv.pool, r.slot, r.full_prompt_tokens, prompt_len);
    if (id >= 0) r.prefix_published = true;
    prefix_cache_->evict_to_capacity(runner.kv.pool);
}

void ContinuousScheduler::finish_request(ModelRunner & runner, ScheduledRequest & r) {
    if (r.slot >= 0) {
        // Prefer publish-at-prefill-complete; retry here if decode left the slot open.
        maybe_publish_prefix(runner, r);
        runner.close_sequence(r.slot);
        r.slot = -1;
        if (r.prefix_id >= 0 && prefix_users_ > 0) prefix_users_--;
    }
    if (r.owned_pool_prefix && r.prefix_id >= 0) {
        runner.release_prefix(r.prefix_id);
        r.owned_pool_prefix = false;
    }
    if (prefix_cache_ && r.cache_entry_id >= 0) {
        prefix_cache_->release_lookup(r.cache_entry_id);
        r.cache_entry_id = -1;
    }
    r.prefix_id = -1;
    if (active_count_ > 0) active_count_--;
}

void ContinuousScheduler::maybe_release_shared_prefix(ModelRunner & runner) {
    if (shared_prefix_id_ < 0) return;
    if (prefix_users_ > 0) return;
    runner.release_prefix(shared_prefix_id_);
    shared_prefix_id_ = -1;
}

bool ContinuousScheduler::all_idle() const {
    if (!waiting_.empty() || !waiting_kv_.empty()) return false;
    for (const auto & kv : by_id_) {
        const SequenceState s = kv.second.state;
        if (s == SequenceState::Prefilling || s == SequenceState::Decoding) return false;
        if (s == SequenceState::Waiting || s == SequenceState::WaitingForKv) return false;
    }
    return true;
}

SchedulerStepResult ContinuousScheduler::run_step(ModelRunner & runner, const Vocab & vocab) {
    SchedulerStepResult out;
    stats_.iterations++;
    out.admitted = admit_waiting(runner);
    out.prefill_ran = prefill_batch(runner);

    const int n = decode_active(runner, vocab, true);
    out.decode_ran = (n > 0);
    out.completed = n;

    for (auto & kv : by_id_) {
        if (kv.second.state == SequenceState::Cancelled && kv.second.slot >= 0) {
            finish_request(runner, kv.second);
        }
    }
    maybe_release_shared_prefix(runner);
    return out;
}

SchedulerStepResult ContinuousScheduler::run_stream_step(ModelRunner & runner,
                                                         const Vocab & vocab) {
    SchedulerStepResult out;
    stats_.iterations++;
    out.admitted = admit_waiting(runner);
    while (prefill_batch(runner)) {
        out.prefill_ran = true;
    }
    const int n = decode_one_step(runner, vocab, true);
    out.decode_ran = (n > 0) || out.decode_ran;
    out.completed = n;

    for (auto & kv : by_id_) {
        if (kv.second.state == SequenceState::Cancelled && kv.second.slot >= 0) {
            finish_request(runner, kv.second);
        }
    }
    maybe_release_shared_prefix(runner);
    return out;
}

RunUntilIdleResult ContinuousScheduler::run_until_idle(ModelRunner & runner, const Vocab & vocab,
                                                       int max_steps) {
    using clock = ScheduledRequest::clock;
    const auto t0 = clock::now();
    int steps = 0;
    while (!all_idle() && steps < max_steps) {
        admit_waiting(runner);
        while (prefill_batch(runner)) { /* drain suffix chunks */ }
        decode_active(runner, vocab, true);
        maybe_release_shared_prefix(runner);
        steps++;
        stats_.iterations++;
    }
    RunUntilIdleResult result;
    result.wall_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    result.stats = stats_;
    result.pool = runner.kv.pool.stats();
    return result;
}

void print_pool_stats(const PagedKvPool & pool) {
    const PoolStats s = pool.stats();
    printf("KV pool: initial_blocks=%d capacity=%d allocated=%d free=%d shared=%d private=%d\n",
           s.initial_capacity_blocks, s.current_capacity_blocks, s.allocated_blocks,
           s.free_blocks, s.shared_blocks, s.private_blocks);
    printf("         peak_allocated=%d growth_ops=%d reused=%d alloc_failures=%d bytes=%.2f MiB peak_bytes=%.2f MiB\n",
           s.peak_allocated_blocks, s.growth_operations, s.blocks_reused, s.allocation_failures,
           s.bytes_committed / (1024.0 * 1024.0), s.peak_committed_bytes / (1024.0 * 1024.0));
}

} // namespace myllama