#pragma once

#include "ggml.h"

namespace myllama {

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

} // namespace myllama