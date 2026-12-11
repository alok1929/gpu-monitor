#pragma once

#include "engine/services/batch_decode/batch_decode.h"
#include "engine/services/kv_cache/paged_kv_pool.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <vector>

namespace myllama {

class ModelRunner;
class Vocab;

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
    int                  prefill_offset = 0;
    int                  pos_start = 0;
    int                  max_new_tokens = 64;
    int                  eos_id = -1;
    std::vector<int32_t> out;
    std::string          text;
    std::vector<float>   seed_logits;
    bool                 done = false;

    using clock = std::chrono::steady_clock;
    clock::time_point enqueued_at{};
    clock::time_point admitted_at{};
    clock::time_point first_decode_at{};
};

struct SchedulerStats {
    int     iterations = 0;
    int     forward_calls = 0;
    int     admissions = 0;
    int     admission_failures_kv = 0;
    double  decode_active_sum = 0;
    int     decode_active_steps = 0;
    int     max_decode_batch = 0;
};

struct SchedulerLimits {
    int max_active = 16;
    int prefill_chunk = 1024;
};

struct SchedulerStepResult {
    int admitted = 0;
    bool decode_ran = false;
    int decode_active = 0;
    int completed = 0;
};

class ContinuousScheduler {
public:
    explicit ContinuousScheduler(SchedulerLimits limits = {});

    int  submit(ScheduledRequest req);
    bool cancel(int request_id);
    void attach_shared_prefix(int prefix_id);

    // FIFO: allocate slot, attach prefix, move to Prefilling.
    bool try_admit_one(ModelRunner & runner);
    int  admit_waiting(ModelRunner & runner);

    // One prefill chunk for the first Prefilling request (Phase B helper).
    bool prefill_one_chunk(ModelRunner & runner);

    // Admit waiting, optionally one prefill chunk, one decode step (full continuous loop in Plan 2).
    SchedulerStepResult run_step(ModelRunner & runner, Vocab & vocab);

    // Mark externally prefilled work ready to decode.
    void mark_ready_for_decode(int request_id, int slot, std::vector<float> seed_logits);

    SchedulerStats stats() const { return stats_; }
    const std::unordered_map<int, ScheduledRequest> & requests() const { return by_id_; }

private:
    SchedulerLimits limits_;
    SchedulerStats stats_;
    std::deque<int> waiting_;
    std::unordered_map<int, ScheduledRequest> by_id_;
    int next_id_ = 1;
    int shared_prefix_id_ = -1;
    int active_count_ = 0;

    bool estimate_kv_for_admit(const ScheduledRequest & req, int prefix_len_tokens) const;
    void finish_request(ModelRunner & runner, ScheduledRequest & r);
};

void print_pool_stats(const PagedKvPool & pool);

} // namespace myllama