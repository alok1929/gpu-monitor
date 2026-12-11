#include "engine/services/batch_decode/batch_decode.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "common.h"

#include <algorithm>
#include <chrono>

namespace myllama {

static int32_t argmax_logits(const std::vector<float> & logits) {
    return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
}

static void seed_first_token_if_needed(DecodeRequest & r, const Vocab & vocab) {
    if (r.eos_id < 0) r.eos_id = vocab.eos_id;
    if (r.out.empty()) {
        if (r.seed_logits.empty()) {
            MYLLAMA_ABORT("decode_batch: need seed_logits or a seeded out token");
        }
        const int32_t first = argmax_logits(r.seed_logits);
        r.out.push_back(first);
        r.text += vocab.token_to_piece(first);
        r.seed_logits.clear();
    }
    if (r.eos_id >= 0 && r.out.back() == r.eos_id) r.done = true;
    if ((int) r.out.size() >= r.max_new_tokens) r.done = true;
}

DecodeStepResult decode_batch_step(ModelRunner & runner, const Vocab & vocab,
                                   std::vector<DecodeRequest> & reqs,
                                   bool close_finished) {
    DecodeStepResult result;
    if (reqs.empty()) return result;

    for (auto & r : reqs) {
        if (r.done) continue;
        seed_first_token_if_needed(r, vocab);
        if (r.done && close_finished && r.slot >= 0) {
            runner.close_sequence(r.slot);
            r.slot = -1;
        }
    }

    std::vector<size_t> active;
    for (size_t i = 0; i < reqs.size(); i++) {
        if (!reqs[i].done) active.push_back(i);
    }
    if (active.empty()) return result;

    std::vector<size_t> step_active;
    for (size_t idx : active) {
        if ((int) reqs[idx].out.size() < reqs[idx].max_new_tokens) {
            step_active.push_back(idx);
        } else {
            reqs[idx].done = true;
            if (close_finished && reqs[idx].slot >= 0) {
                runner.close_sequence(reqs[idx].slot);
                reqs[idx].slot = -1;
            }
        }
    }
    if (step_active.empty()) return result;

    result.ran = true;
    result.active_count = (int) step_active.size();
    result.partial.active_per_step.push_back((int) step_active.size());
    result.partial.steps = 1;

    std::vector<BatchSequence> batch;
    batch.reserve(step_active.size());
    for (size_t idx : step_active) {
        DecodeRequest & r = reqs[idx];
        const int pos = runner.kv.pool.slots[r.slot].seq_len;
        batch.push_back({r.slot, {r.out.back()}, pos});
    }

    BatchForwardResult fwd = runner.forward_continuous_batch(batch);
    if (!fwd.ok) {
        result.ran = false;
        return result;
    }

    for (size_t bi = 0; bi < step_active.size(); bi++) {
        DecodeRequest & r = reqs[step_active[bi]];
        const int32_t next = argmax_logits(fwd.logits[bi]);
        r.out.push_back(next);
        r.text += vocab.token_to_piece(next);
        result.partial.total_new_tokens++;
        const bool hit_eos = (r.eos_id >= 0 && next == r.eos_id);
        const bool hit_max = (int) r.out.size() >= r.max_new_tokens;
        if (hit_eos || hit_max) {
            r.done = true;
            if (close_finished && r.slot >= 0) {
                runner.close_sequence(r.slot);
                r.slot = -1;
            }
        }
    }
    return result;
}

DecodeBatchStats decode_batch(ModelRunner & runner, const Vocab & vocab,
                              std::vector<DecodeRequest> & reqs,
                              bool close_finished) {
    using clock = std::chrono::steady_clock;
    DecodeBatchStats stats;
    if (reqs.empty()) return stats;

    for (auto & r : reqs) {
        seed_first_token_if_needed(r, vocab);
        if (r.done && close_finished) {
            if (r.slot >= 0) runner.close_sequence(r.slot);
            r.slot = -1;
        }
    }

    const auto t0 = clock::now();
    while (true) {
        DecodeStepResult step = decode_batch_step(runner, vocab, reqs, close_finished);
        if (!step.ran) break;
        stats.steps++;
        stats.total_new_tokens += step.partial.total_new_tokens;
        if (!step.partial.active_per_step.empty()) {
            stats.active_per_step.push_back(step.partial.active_per_step.back());
        }
    }
    stats.decode_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    return stats;
}

} // namespace myllama