#pragma once

#include "ggml.h"

#include <vector>

namespace myllama {

// One sequence's query/key range inside a fused batch forward.
struct AttnSegment {
    int q_offset = 0;    // into the concatenated query/token axis
    int n_q = 0;
    int kv_offset = 0;   // into the packed gather-index vector
    int n_kv = 0;
    int q_pos_start = 0; // absolute position of the first query token
};

// Prefill self-attention: Q/K/V are [head_dim, n_head|n_head_kv, n_tokens] after RoPE.
ggml_tensor * build_attention_prefill(ggml_context * ctx, ggml_cgraph * gf,
                                      ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                      ggml_tensor * attn_mask,
                                      int head_dim, int n_head, int n_head_kv, float scale,
                                      ggml_tensor ** out_attn_probs = nullptr);

// Paged attention: scatter K/V rows into the pool, gather n_kv rows, then attend.
ggml_tensor * build_attention_paged(ggml_context * ctx, ggml_cgraph * gf,
                                    ggml_tensor * q, ggml_tensor * k_cur, ggml_tensor * v_cur,
                                    ggml_tensor * k_pool, ggml_tensor * v_pool,
                                    ggml_tensor * kv_write_idxs, ggml_tensor * kv_gather_idxs,
                                    ggml_tensor * attn_mask, int n_kv,
                                    int head_dim, int n_head, int n_head_kv, float scale,
                                    ggml_tensor ** out_attn_probs = nullptr);

// Fused multi-sequence attention: write all new K/V once, then attend per segment so
// cross-sequence QK scores are never computed. masks[i] is [n_kv_i, n_q_i] for segment i.
ggml_tensor * build_attention_segmented(ggml_context * ctx, ggml_cgraph * gf,
                                        ggml_tensor * q, ggml_tensor * k_cur, ggml_tensor * v_cur,
                                        ggml_tensor * k_pool, ggml_tensor * v_pool,
                                        ggml_tensor * kv_write_idxs, ggml_tensor * kv_gather_idxs,
                                        const std::vector<AttnSegment> & segs,
                                        const std::vector<ggml_tensor *> & masks,
                                        int head_dim, int n_head, int n_head_kv, float scale);

} // namespace myllama
