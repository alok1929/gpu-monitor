#pragma once

#include "engine/model_runner.h"
#include "tokenizer/vocab.h"

#include <string>
#include <vector>

namespace myllama {

// One column / row check from the harmonization tool (suffix only; file context is shared).
struct InferenceRequest {
    std::string suffix;
};

struct InferenceResponse {
    std::vector<float> label_probs; // softmax over constructor labels (e.g. Yes / No)
};

// Desktop harmonization API: pass N requests, engine picks wave size up to KV slot count.
class BatchInference {
public:
    BatchInference(ModelRunner & runner, const Vocab & vocab, std::vector<std::string> labels);

    // File-level prompt (tokenized once on the host). Required before run().
    void set_shared_prefix(const std::string & prefix_text);

    // Process all requests in order.
    // max_concurrency=0 (auto): one shared prefix → serial suffix cache (best for one CSV).
    // max_concurrency>0: fused multi-slot waves up to min(requests, max_concurrency, max_slots).
    std::vector<InferenceResponse> run(const std::vector<InferenceRequest> & requests,
                                     int max_concurrency = 0);

    int max_slots() const;
    int choose_concurrency(int n_requests, int max_concurrency = 0) const;

private:
    std::vector<float> label_probs(const std::vector<float> & logits) const;
    std::vector<InferenceResponse> run_parallel_waves(const std::vector<InferenceRequest> & requests,
                                                      int concurrency);

    ModelRunner &            runner;
    const Vocab &            vocab;
    std::vector<std::string> labels;
    std::vector<int32_t>     label_ids;
    std::vector<int32_t>     prefix_tokens;
};

} // namespace myllama