#include "layers/lm_head.h"
#include "layers/ops.h"
#include "tokenizer/vocab.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace myllama {

ggml_tensor * lm_head_logits(ggml_context * ctx, ggml_cgraph * gf,
                             ggml_tensor * hidden,
                             ggml_tensor * output_norm_weight,
                             ggml_tensor * output_weight,
                             float rms_eps) {
    ggml_tensor * cur = rms_norm(ctx, hidden, output_norm_weight, rms_eps);
    cur = linear(ctx, output_weight, cur);
    ggml_build_forward_expand(gf, cur);
    return cur;
}

static std::vector<float> read_logits_last_col(ggml_backend_t backend, ggml_tensor * logits) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    const int64_t n_vocab  = logits->ne[0];
    const int64_t n_tokens = logits->ne[1];
    GGML_ASSERT(n_tokens >= 1);

    const size_t col = (size_t) (n_tokens - 1);
    const size_t nbytes = (size_t) n_vocab * sizeof(float);
    std::vector<float> col_data((size_t) n_vocab);
    ggml_backend_tensor_get(logits, col_data.data(),
                            col * logits->nb[1], nbytes);
    return col_data;
}

int32_t lm_head_greedy_last(ggml_backend_t backend, ggml_tensor * logits) {
    const std::vector<float> v = read_logits_last_col(backend, logits);
    int32_t best = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < (int32_t) v.size(); i++) {
        if (v[i] > best_val) {
            best_val = v[i];
            best = i;
        }
    }
    return best;
}

std::vector<int32_t> lm_head_top_k_last(ggml_backend_t backend, ggml_tensor * logits, int k) {
    const std::vector<float> v = read_logits_last_col(backend, logits);
    if (k <= 0) return {};
    k = std::min(k, (int) v.size());

    std::vector<int32_t> idx((size_t) v.size());
    for (int32_t i = 0; i < (int32_t) v.size(); i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        return v[a] > v[b];
    });
    idx.resize((size_t) k);
    return idx;
}

static void lm_head_print_decode_step(FILE * out, const std::vector<float> & logits_col,
                                      const std::vector<float> & probs, int32_t greedy,
                                      const std::vector<int32_t> & top_ids, const Vocab & vocab,
                                      int top_k, int decode_step, int n_tokens) {
    fprintf(out, "-------- decode step %d (seq_len=%d, predict token after last position) --------\n",
            decode_step, n_tokens);
    fprintf(out, "  LM head: RMSNorm(output_norm) @ tied output.weight  -> logits[vocab, positions]\n");
    fprintf(out, "  Reading last column (position %d). Greedy = argmax (no sampling).\n", n_tokens - 1);
    fprintf(out, "  top-%d by logit:\n", top_k);
    for (int32_t id : top_ids) {
        const char * mark = (id == greedy) ? " <-- greedy" : "";
        fprintf(out, "    id=%7d logit=% .5f prob=%.4f  [%s]%s\n",
                id, logits_col[id], probs[id], vocab.token_to_piece(id).c_str(), mark);
    }
    fprintf(out, "  chosen: id=%d [%s]\n\n", greedy, vocab.token_to_piece(greedy).c_str());
    fflush(out);
}

void lm_head_log_decode_step(FILE * out, ggml_backend_t backend, ggml_tensor * logits,
                             const Vocab & vocab, int top_k, int decode_step, int n_tokens,
                             FILE * log_dup) {
    const std::vector<float> logits_col = read_logits_last_col(backend, logits);
    const int n_vocab = (int) logits_col.size();

    float max_l = -std::numeric_limits<float>::infinity();
    for (float v : logits_col) max_l = std::max(max_l, v);

    std::vector<float> probs((size_t) n_vocab);
    double sum = 0.0;
    for (int i = 0; i < n_vocab; i++) {
        const float p = expf(logits_col[i] - max_l);
        probs[i] = p;
        sum += p;
    }
    if (sum > 0.0) {
        for (int i = 0; i < n_vocab; i++) probs[i] = (float) (probs[i] / sum);
    }

    int32_t greedy = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; i++) {
        if (logits_col[i] > best_val) {
            best_val = logits_col[i];
            greedy = i;
        }
    }

    std::vector<int32_t> idx((size_t) n_vocab);
    for (int32_t i = 0; i < n_vocab; i++) idx[i] = i;
    const int k = std::min(top_k, n_vocab);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int32_t a, int32_t b) {
        return logits_col[a] > logits_col[b];
    });
    idx.resize((size_t) k);

    lm_head_print_decode_step(out, logits_col, probs, greedy, idx, vocab, top_k, decode_step, n_tokens);
    if (log_dup && log_dup != out) {
        lm_head_print_decode_step(log_dup, logits_col, probs, greedy, idx, vocab, top_k, decode_step,
                                  n_tokens);
    }
}

} // namespace myllama