#pragma once

#include "engine/model_runner.h"
#include "tokenizer/vocab.h"

#include <cstdint>
#include <string>
#include <vector>

namespace myllama {

struct DecodeRequest {
    int                  slot = -1;
    int                  max_new_tokens = 64;
    int                  eos_id = -1;
    bool                 done = false;
    std::vector<int32_t> out;
    std::string          text;
    std::vector<float>   seed_logits;
};

struct DecodeBatchStats {
    int    steps = 0;
    int    total_new_tokens = 0;
    double decode_ms = 0.0;
    std::vector<int> active_per_step;
};

struct DecodeStepResult {
    bool ran = false;
    int  active_count = 0;
    DecodeBatchStats partial;
};

// One greedy decode iteration over active (non-done) requests.
DecodeStepResult decode_batch_step(ModelRunner & runner, const Vocab & vocab,
                                   std::vector<DecodeRequest> & reqs,
                                   bool close_finished = true);

DecodeBatchStats decode_batch(ModelRunner & runner, const Vocab & vocab,
                              std::vector<DecodeRequest> & reqs,
                              bool close_finished = true);

} // namespace myllama