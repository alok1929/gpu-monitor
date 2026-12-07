#pragma once

#include "models/model.h"
#include "ggml.h"

namespace myllama {

struct KvCache;

struct DecoderLayerDebug {
    ggml_tensor * attn_norm_out = nullptr;
    ggml_tensor * Q_rope        = nullptr;
    ggml_tensor * K_rope        = nullptr;
    ggml_tensor * attn_probs    = nullptr; // after softmax
    ggml_tensor * attn_out      = nullptr; // after wo
    ggml_tensor * block_out     = nullptr;
};

struct gemma3_layer {
    ggml_tensor * attn_norm           = nullptr;
    ggml_tensor * wq                  = nullptr;
    ggml_tensor * wk                  = nullptr;
    ggml_tensor * wv                  = nullptr;
    ggml_tensor * wo                  = nullptr;
    ggml_tensor * attn_q_norm         = nullptr;
    ggml_tensor * attn_k_norm         = nullptr;
    ggml_tensor * ffn_norm            = nullptr;
    ggml_tensor * ffn_gate            = nullptr;
    ggml_tensor * ffn_up              = nullptr;
    ggml_tensor * ffn_down            = nullptr;
    ggml_tensor * post_attention_norm = nullptr;
    ggml_tensor * post_ffw_norm       = nullptr;
};

struct gemma3_model : Model {
    ggml_tensor * tok_embd    = nullptr;
    ggml_tensor * output_norm = nullptr;
    ggml_tensor * output      = nullptr; // LM head weights (tied to tok_embd for Gemma3)
    std::vector<gemma3_layer> layers;

    float rope_freq_for_layer(int il) const;

    // Prefill: run stack through RoPE on Q/K for each layer (attention + FFN not implemented yet).
    // Stops propagating hidden state after layer 0 — layer 1+ RoPE stats use layer-0 output as input
    // only when full block exists; for now runs each layer's Q/K RoPE from the same embedding
    // for layers > 0 we need full forward — we implement full pre-rope chain per layer up to il
    // using inp hidden carried through norm+proj only on layer 0; layers 1+ use carried hidden after
    // a placeholder identity (documented in runner).
    void build_rope_trace_graph(ggml_context * ctx, ggml_cgraph * gf,
                                ggml_tensor * embd_in, ggml_tensor * pos,
                                int layer_index,
                                ggml_tensor ** out_q_rope, ggml_tensor ** out_k_rope) const;

    // Full prefill forward → logits [n_vocab, n_tokens] (last column = next-token distribution).
    ggml_tensor * build_forward_graph(ggml_context * ctx, ggml_cgraph * gf,
                                      ggml_tensor * embd_in, ggml_tensor * pos,
                                      ggml_tensor * mask_sliding, ggml_tensor * mask_global,
                                      KvCache * kv = nullptr, int n_kv = 0,
                                      ggml_tensor * kv_idxs = nullptr) const;

    // One transformer block: hidden_in -> hidden_out ([n_embd, n_tokens]).
    ggml_tensor * build_decoder_layer_graph(ggml_context * ctx, ggml_cgraph * gf,
                                          ggml_tensor * hidden_in, ggml_tensor * pos,
                                          ggml_tensor * mask_sliding, ggml_tensor * mask_global,
                                          int layer_index, DecoderLayerDebug * dbg = nullptr,
                                          KvCache * kv = nullptr, int n_kv = 0,
                                          ggml_tensor * kv_idxs = nullptr) const;
};

bool gemma3_load(gemma3_model & model, const ModelParams & mp);

} // namespace myllama