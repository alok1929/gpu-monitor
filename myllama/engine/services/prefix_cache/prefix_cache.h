#pragma once

#include "engine/model_runner.h"
#include "tokenizer/vocab.h"

#include <string>
#include <vector>

namespace myllama {

// Scores a fixed set of single-token labels after (prefix + suffix), with the prefix's K/V
// computed once and reused. The caller owns prompt construction; this only runs the model.
//
//   set_prefix("<start_of_turn>user\n...shared instructions + context...")
//   classify("...item...<end_of_turn>\n<start_of_turn>model\n")  -> probs over labels
struct PrefixClassifier {
    ModelRunner & runner;
    const Vocab & vocab;
    std::vector<std::string> labels;
    std::vector<int32_t>     label_ids;

    std::vector<int32_t> prefix_tokens;
    int                  checkpoint = -1; // kv position after prefix prefill; -1 = no prefix set

    PrefixClassifier(ModelRunner & r, const Vocab & v, std::vector<std::string> labels_);

    // Prefill the shared prefix (with BOS) into the KV cache and remember its length.
    void set_prefix(const std::string & prefix_text);

    // Softmax over label logits after prefix + suffix. Only the suffix is computed.
    std::vector<float> classify(const std::string & suffix_text);

    // Baseline: recompute prefix + suffix from an empty cache (no reuse).
    std::vector<float> classify_uncached(const std::string & suffix_text);

    int last_suffix_tokens = 0;

private:
    std::vector<float> label_probs(const std::vector<float> & logits) const;
};

} // namespace myllama
