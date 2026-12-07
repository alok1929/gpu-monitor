#pragma once

#include "ggml.h"

namespace myllama {

// Prefill self-attention: Q/K/V are [head_dim, n_head|n_head_kv, n_tokens] after RoPE.
ggml_tensor * build_attention_prefill(ggml_context * ctx, ggml_cgraph * gf,
                                      ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                      ggml_tensor * attn_mask,
                                      int head_dim, int n_head, int n_head_kv, float scale,
                                      ggml_tensor ** out_attn_probs = nullptr);

// Cached attention: write k_cur/v_cur rows into k_cache/v_cache, attend over first n_kv positions.
ggml_tensor * build_attention_cached(ggml_context * ctx, ggml_cgraph * gf,
                                     ggml_tensor * q, ggml_tensor * k_cur, ggml_tensor * v_cur,
                                     ggml_tensor * k_cache, ggml_tensor * v_cache,
                                     ggml_tensor * kv_idxs, ggml_tensor * attn_mask,
                                     int n_kv,
                                     int head_dim, int n_head, int n_head_kv, float scale,
                                     ggml_tensor ** out_attn_probs = nullptr);

} // namespace myllama