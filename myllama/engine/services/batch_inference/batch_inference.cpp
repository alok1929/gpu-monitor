#include "engine/services/batch_inference/batch_inference.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "engine/services/prefix_cache/prefix_cache.h"
#include "common.h"

#include <algorithm>
#include <cmath>

namespace myllama {

BatchInference::BatchInference(ModelRunner & r, const Vocab & v, std::vector<std::string> labels_)
    : runner(r), vocab(v), labels(std::move(labels_)) {
    for (const auto & l : labels) {
        auto it = vocab.token_to_id.find(l);
        if (it == vocab.token_to_id.end()) {
            MYLLAMA_ABORT("label \"%s\" is not a single vocab token", l.c_str());
        }
        label_ids.push_back(it->second);
    }
}

void BatchInference::set_shared_prefix(const std::string & prefix_text) {
    prefix_tokens = vocab.tokenize(prefix_text, true);
    if (prefix_tokens.empty()) {
        MYLLAMA_ABORT("shared prefix tokenized to empty sequence");
    }
}

int BatchInference::max_slots() const { return runner.kv.pool.max_slots; }

int BatchInference::choose_concurrency(int n_requests, int max_concurrency) const {
    if (n_requests <= 0) return 0;
    // ModelRunner keeps one slot for single-stream append_tokens / PrefixClassifier.
    const int cap = std::max(1, max_slots() - 1);
    if (max_concurrency > 0) {
        return std::min({n_requests, max_concurrency, cap});
    }
    // Auto (shared file prefix): one KV stream + suffix reuse beats N duplicate prefills on CPU.
    (void) cap;
    return 1;
}

std::vector<float> BatchInference::label_probs(const std::vector<float> & logits) const {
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

static std::vector<InferenceResponse> run_serial(PrefixClassifier & clf,
                                                 const std::vector<InferenceRequest> & requests) {
    std::vector<InferenceResponse> out(requests.size());
    for (size_t i = 0; i < requests.size(); i++) {
        out[i].label_probs = clf.classify(requests[i].suffix);
    }
    return out;
}

std::vector<InferenceResponse> BatchInference::run_parallel_waves(
    const std::vector<InferenceRequest> & requests, int conc) {
    std::vector<InferenceResponse> out(requests.size());
    const int prefix_len = (int) prefix_tokens.size();

    // Prefill the shared prefix once into physical blocks; every wave attaches to it.
    const int prefix_id = runner.prefill_shared_prefix(prefix_tokens);

    for (size_t base = 0; base < requests.size(); base += (size_t) conc) {
        const size_t wave = std::min((size_t) conc, requests.size() - base);

        std::vector<int> slots(wave);
        std::vector<BatchSequence> seqs;
        std::vector<std::vector<int32_t>> suffix_tok(wave);

        for (size_t i = 0; i < wave; i++) {
            slots[i] = runner.open_sequence(prefix_id);
            suffix_tok[i] = vocab.tokenize(requests[base + i].suffix, false);
            if (prefix_len + (int) suffix_tok[i].size() > runner.cp.n_ctx) {
                MYLLAMA_ABORT("request %zu exceeds n_ctx", base + i);
            }
        }

        seqs.clear();
        for (size_t i = 0; i < wave; i++) {
            seqs.push_back({slots[i], suffix_tok[i], prefix_len});
        }
        const BatchForwardResult batch = runner.forward_continuous_batch(seqs);

        for (size_t i = 0; i < wave; i++) {
            out[base + i].label_probs = label_probs(batch.logits[i]);
            runner.close_sequence(slots[i]);
        }
    }

    runner.release_prefix(prefix_id);
    return out;
}

std::vector<InferenceResponse> BatchInference::run(const std::vector<InferenceRequest> & requests,
                                                 int max_concurrency) {
    if (prefix_tokens.empty()) {
        MYLLAMA_ABORT("BatchInference::run before set_shared_prefix");
    }

    const int conc = choose_concurrency((int) requests.size(), max_concurrency);
    if (conc <= 0) return {};

    if (conc == 1) {
        PrefixClassifier clf(runner, vocab, labels);
        clf.prefix_tokens = prefix_tokens;
        runner.kv_clear();
        runner.append_tokens(prefix_tokens);
        clf.checkpoint = runner.kv_pos();
        return run_serial(clf, requests);
    }

    return run_parallel_waves(requests, conc);
}

} // namespace myllama
