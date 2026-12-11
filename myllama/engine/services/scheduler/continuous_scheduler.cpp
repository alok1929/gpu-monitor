#include "engine/services/scheduler/continuous_scheduler.h"
#include "engine/model_runner.h"
#include "tokenizer/vocab.h"
#include "common.h"

#include <algorithm>
#include <cstdio>

namespace myllama {

ContinuousScheduler::ContinuousScheduler(SchedulerLimits limits) : limits_(limits) {
    if (limits_.max_active < 1) limits_.max_active = 1;
}

int ContinuousScheduler::submit(ScheduledRequest req) {
    const int id = req.request_id > 0 ? req.request_id : next_id_++;
    req.request_id = id;
    req.state = SequenceState::Waiting;
    req.enqueued_at = ScheduledRequest::clock::now();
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
    if (r.slot >= 0) {
        // Slot freed by caller's runner in finish path — store for run_step cleanup
    }
    return true;
}

void ContinuousScheduler::attach_shared_prefix(int prefix_id) {
    shared_prefix_id_ = prefix_id;
}

bool ContinuousScheduler::estimate_kv_for_admit(const ScheduledRequest & req,
                                              int prefix_len_tokens) const {
    const int total_prompt = prefix_len_tokens + (int) req.prompt_tokens.size();
    const int need = PagedKvPool::blocks_for_seq_len(total_prompt + 1);
    (void) need;
    return true;
}

bool ContinuousScheduler::try_admit_one(ModelRunner & runner) {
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

    int prefix_len = 0;
    if (r.prefix_id >= 0) prefix_len = runner.prefix_len(r.prefix_id);
  if (!estimate_kv_for_admit(r, prefix_len)) {
        stats_.admission_failures_kv++;
        r.state = SequenceState::WaitingForKv;
        waiting_.pop_front();
        return false;
    }

    int slot = -1;
    if (r.prefix_id >= 0) {
        slot = runner.open_sequence(r.prefix_id);
    } else {
        slot = runner.kv.pool.alloc_slot();
    }
    r.slot = slot;

    r.pos_start = prefix_len;
    r.prefill_offset = 0;
    r.state = SequenceState::Prefilling;
    r.admitted_at = ScheduledRequest::clock::now();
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

bool ContinuousScheduler::prefill_one_chunk(ModelRunner & runner) {
    for (auto & kv : by_id_) {
        ScheduledRequest & r = kv.second;
        if (r.state != SequenceState::Prefilling || r.slot < 0) continue;
        if (r.prefill_offset >= (int) r.prompt_tokens.size()) {
            r.state = SequenceState::Decoding;
            continue;
        }
        int chunk = limits_.prefill_chunk > 0 ? limits_.prefill_chunk : (int) r.prompt_tokens.size();
        chunk = std::min(chunk, (int) r.prompt_tokens.size() - r.prefill_offset);
        if (limits_.prefill_chunk > 0 && chunk < 8 && r.prefill_offset + chunk < (int) r.prompt_tokens.size()) {
            chunk = std::min(8, (int) r.prompt_tokens.size() - r.prefill_offset);
        }
        std::vector<int32_t> piece(r.prompt_tokens.begin() + r.prefill_offset,
                                   r.prompt_tokens.begin() + r.prefill_offset + chunk);
        const int pos = r.pos_start + r.prefill_offset;
        r.seed_logits = runner.forward_slot_chunk(r.slot, piece, pos);
        r.prefill_offset += chunk;
        stats_.forward_calls++;
        if (r.prefill_offset >= (int) r.prompt_tokens.size()) {
            r.state = SequenceState::Decoding;
            r.first_decode_at = ScheduledRequest::clock::now();
        }
        return true;
    }
    return false;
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
    r.first_decode_at = ScheduledRequest::clock::now();
}

void ContinuousScheduler::finish_request(ModelRunner & runner, ScheduledRequest & r) {
    if (r.slot >= 0) {
        runner.close_sequence(r.slot);
        r.slot = -1;
    }
    if (active_count_ > 0) active_count_--;
}

SchedulerStepResult ContinuousScheduler::run_step(ModelRunner & runner, Vocab & vocab) {
    SchedulerStepResult out;
    stats_.iterations++;

    out.admitted = admit_waiting(runner);

    (void) prefill_one_chunk(runner);

    std::vector<DecodeRequest> decode_reqs;
    std::vector<int> decode_ids;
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
        decode_reqs.push_back(std::move(d));
        decode_ids.push_back(r.request_id);
    }

    if (!decode_reqs.empty()) {
        DecodeStepResult step = decode_batch_step(runner, vocab, decode_reqs, /*close_finished=*/false);
        out.decode_ran = step.ran;
        out.decode_active = step.active_count;
        if (step.ran) {
            stats_.forward_calls++;
            stats_.decode_active_sum += step.active_count;
            stats_.decode_active_steps++;
            stats_.max_decode_batch = std::max(stats_.max_decode_batch, step.active_count);
        }
        for (size_t i = 0; i < decode_ids.size(); i++) {
            ScheduledRequest & r = by_id_[decode_ids[i]];
            r.out = decode_reqs[i].out;
            r.text = decode_reqs[i].text;
            r.seed_logits = decode_reqs[i].seed_logits;
            r.done = decode_reqs[i].done;
            r.slot = decode_reqs[i].slot;
            if (r.done) {
                r.state = SequenceState::Completed;
                finish_request(runner, r);
                out.completed++;
            }
        }
    }

    for (auto it = by_id_.begin(); it != by_id_.end(); ) {
        if (it->second.state == SequenceState::Cancelled && it->second.slot >= 0) {
            finish_request(runner, it->second);
        }
        ++it;
    }
    return out;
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