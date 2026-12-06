#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace myllama {

struct Vocab;

// Final RMSNorm + vocab projection (logits). For Gemma3, output_weight is usually tied token_embd.weight.
ggml_tensor * lm_head_logits(ggml_context * ctx, ggml_cgraph * gf,
                             ggml_tensor * hidden,
                             ggml_tensor * output_norm_weight,
                             ggml_tensor * output_weight,
                             float rms_eps);

// Argmax over the last token column of logits [n_vocab, n_tokens].
int32_t lm_head_greedy_last(ggml_backend_t backend, ggml_tensor * logits);

// Top-k token ids from the last column (descending logit).
std::vector<int32_t> lm_head_top_k_last(ggml_backend_t backend, ggml_tensor * logits, int k);

// Print top-k logits + softmax prob for last position; highlight greedy argmax.
void lm_head_log_decode_step(FILE * out, ggml_backend_t backend, ggml_tensor * logits,
                             const Vocab & vocab, int top_k, int decode_step, int n_tokens,
                             FILE * log_dup = nullptr);

} // namespace myllama