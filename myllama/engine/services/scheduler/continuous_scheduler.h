#pragma once

#include "engine/services/batch_decode/batch_decode.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "engine/services/kv_cache/paged_kv_pool.h"
#include "engine/services/prefix_cache/reusable_prefix_cache.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace myllama {

class ModelRunner;
class Vocab;

// Simple batch manager: FIFO queue + active sequences + batched prefill/decode.
// No multi-stage scheduler policies — same decode path as fixed batch when work is ready.

enum class SequenceState {
    Waiting,
    Prefilling,
    Decoding,
    Completed,
    Cancelled,
    WaitingForKv,
};

struct ScheduledRequest {
    int                  request_id = 0;
    SequenceState        state = SequenceState::Waiting;
    int                  slot = -1;
    int                  prefix_id = -1;
    std::vector<int32_t> prompt_tokens;
    // Full prompt before reusable-cache suffix trim (for publish + metrics).
    std::vector<int32_t> full_prompt_tokens;
    int                  cache_entry_id = -1;
    int                  cached_prefix_tokens = 0;
    bool                 publish_prefix = true;
    bool                 prefix_published = false;
    bool                 owned_pool_prefix = false; // clone_prefix_truncated for this request
    int                  prefill_offset = 0;
    int                  pos_start = 0;
    int                  max_new_tokens = 64;
    int                  eos_id = -1;
    std::vector<int32_t> out;
    std::string          text;
    std::vector<float>   seed_logits;
    bool                 done = false;
    int64_t              admit_after_ms = 0; // stagger: steady_clock ms since epoch

    using clock = std::chrono::steady_clock;
    clock::time_point enqueued_at{};
    clock::time_point admitted_at{};
};

struct SchedulerStats {
    int     iterations = 0;
    int     forward_calls = 0;
    int     admissions = 0;
    int     admission_failures_kv = 0;
    double  suffix_prefill_ms = 0;
    double  decode_ms = 0;
    double  decode_active_sum = 0;
    int     decode_active_steps = 0;
    int     max_decode_batch = 0;
    double  admission_latency_sum_ms = 0;
    int     admission_latency_count = 0;
    int     completed_count = 0;
    int     cancelled_count = 0;
    int     prefix_cache_hits = 0;
    int     prefix_cache_misses = 0;
    int     prefix_cache_tokens_avoided = 0;
};

struct SchedulerLimits {
    int max_active = 16;
    int prefill_chunk = 1024;
};

struct SchedulerStepResult {
    int admitted = 0;
    bool prefill_ran = false;
    bool decode_ran = false;
    int decode_active = 0;
    int completed = 0;
};

struct RunUntilIdleResult {
    double wall_ms = 0;
    SchedulerStats stats;
    PoolStats pool;
};

class ContinuousScheduler {
public:
    explicit ContinuousScheduler(SchedulerLimits limits = {});

    void set_prefix_cache(ReusablePrefixCache * cache) { prefix_cache_ = cache; }
    ReusablePrefixCache * prefix_cache() const { return prefix_cache_; }

    int  submit(ScheduledRequest req, int stagger_index = 0, int stagger_ms = 0);
    bool cancel(int request_id);
    void attach_shared_prefix(int prefix_id);
    int  shared_prefix_id() const { return shared_prefix_id_; }

    bool try_admit_one(ModelRunner & runner);
    int  admit_waiting(ModelRunner & runner);
    bool prefill_batch(ModelRunner & runner);
    int  decode_active(ModelRunner & runner, const Vocab & vocab, bool close_finished = true);
    // Single greedy decode step for streaming / cooperative serving (not full decode_batch).
    int  decode_one_step(ModelRunner & runner, const Vocab & vocab, bool close_finished = true);

    SchedulerStepResult run_step(ModelRunner & runner, const Vocab & vocab);
    // Like run_step but one greedy decode token (for SSE streaming).
    SchedulerStepResult run_stream_step(ModelRunner & runner, const Vocab & vocab);
    RunUntilIdleResult run_until_idle(ModelRunner & runner, const Vocab & vocab,
                                      int max_steps = 1 << 20);

    void mark_ready_for_decode(int request_id, int slot, std::vector<float> seed_logits);

    bool all_idle() const;
    SchedulerStats stats() const { return stats_; }
    void reset_stats();
    const std::unordered_map<int, ScheduledRequest> & requests() const { return by_id_; }

private:
    SchedulerLimits limits_;
    SchedulerStats stats_;
    std::deque<int> waiting_;
    std::deque<int> waiting_kv_;
    std::unordered_map<int, ScheduledRequest> by_id_;
    int next_id_ = 1;
    int shared_prefix_id_ = -1;
    int active_count_ = 0;
    int prefix_users_ = 0;
    int64_t epoch_ms_ = 0;
    ReusablePrefixCache * prefix_cache_ = nullptr;

    static int64_t now_ms();
    int extra_blocks_for(const ScheduledRequest & req, int prefix_len) const;
    bool estimate_kv_for_admit(const ScheduledRequest & req, int prefix_len_tokens,
                               const PagedKvPool & pool) const;
    void apply_reusable_prefix_cache(ModelRunner & runner, ScheduledRequest & r);
    void maybe_publish_prefix(ModelRunner & runner, ScheduledRequest & r);
    void finish_request(ModelRunner & runner, ScheduledRequest & r);
    void maybe_release_shared_prefix(ModelRunner & runner);
    int chunk_size_for(const ScheduledRequest & r) const;
};

void print_pool_stats(const PagedKvPool & pool);

} // namespace myllama