#pragma once

#include <cstdint>
#include <vector>

namespace myllama {

class ModelRunner;
class Vocab;

struct BatchSequence {
    int                  slot = -1;
    std::vector<int32_t> tokens;
    int                  pos_start = 0;
};

struct BatchForwardResult {
    bool ok = true;
    std::vector<std::vector<float>> logits;
};

BatchForwardResult run_continuous_batch(ModelRunner & runner, const std::vector<BatchSequence> & seqs);
int              run_continuous_batch_bench(ModelRunner & runner, const Vocab & vocab);

} // namespace myllama