#include "engine/services/prefix_cache/prefix_cache.h"
#include "common.h"

#include <algorithm>
#include <cmath>

namespace myllama {

PrefixClassifier::PrefixClassifier(ModelRunner & r, const Vocab & v, std::vector<std::string> labels_)
    : runner(r), vocab(v), labels(std::move(labels_)) {
    for (const auto & l : labels) {
        auto it = vocab.token_to_id.find(l);
        if (it == vocab.token_to_id.end()) {
            MYLLAMA_ABORT("label \"%s\" is not a single vocab token", l.c_str());
        }
        label_ids.push_back(it->second);
    }
}

void PrefixClassifier::set_prefix(const std::string & prefix_text) {
    prefix_tokens = vocab.tokenize(prefix_text, true);
    runner.kv_clear();
    runner.append_tokens(prefix_tokens);
    checkpoint = runner.kv_pos();
}

std::vector<float> PrefixClassifier::classify(const std::string & suffix_text) {
    if (checkpoint < 0) MYLLAMA_ABORT("PrefixClassifier::classify before set_prefix");
    const std::vector<int32_t> suffix = vocab.tokenize(suffix_text, false);
    last_suffix_tokens = (int) suffix.size();
    runner.kv_rollback(checkpoint);
    return label_probs(runner.append_tokens(suffix));
}

std::vector<float> PrefixClassifier::classify_uncached(const std::string & suffix_text) {
    const std::vector<int32_t> suffix = vocab.tokenize(suffix_text, false);
    last_suffix_tokens = (int) suffix.size();
    std::vector<int32_t> full = prefix_tokens;
    full.insert(full.end(), suffix.begin(), suffix.end());
    runner.kv_clear();
    checkpoint = -1;
    return label_probs(runner.append_tokens(full));
}

std::vector<float> PrefixClassifier::label_probs(const std::vector<float> & logits) const {
    std::vector<float> p(label_ids.size());
    float mx = -INFINITY;
    for (size_t i = 0; i < label_ids.size(); i++) mx = std::max(mx, logits[label_ids[i]]);
    float sum = 0.0f;
    for (size_t i = 0; i < label_ids.size(); i++) {
        p[i] = expf(logits[label_ids[i]] - mx);
        sum += p[i];
    }
    for (float & x : p) x /= sum;
    return p;
}

} // namespace myllama
