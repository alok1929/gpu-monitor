#include "models/gemma3.h"
#include "engine/services/kv_cache/kv_cache.h"
#include "utils/gguf.h"
#include "common.h"
#include "layers/ops.h"
#include "layers/attention/attention.h"
#include "layers/lm_head.h"

#include <cmath>

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>

namespace myllama {

float gemma3_model::rope_freq_for_layer(int il) const {
    if (is_gemma3_global_layer(il)) {
        return hparams.rope_theta_global;
    }
    return GEMMA3_ROPE_LOCAL;
}

bool gemma3_load(gemma3_model & model, const ModelParams & mp) {
    GgufFile gf(mp.path);

    model.arch = gf.str(gkey::ARCH);
    model.name = gf.has(gkey::NAME) ? gf.str(gkey::NAME) : "gemma3";

    auto & hp = model.hparams;
    const std::string & a = model.arch;
    hp.n_layer          = gf.u32(arch_key(gkey::BLOCK_COUNT, a));
    hp.n_embd           = gf.u32(arch_key(gkey::EMBD_LEN, a));
    hp.n_ff             = gf.u32(arch_key(gkey::FF_LEN, a));
    hp.n_head           = gf.u32(arch_key(gkey::N_HEAD, a));
    hp.n_head_kv        = gf.u32(arch_key(gkey::N_HEAD_KV, a));
    hp.head_dim         = gf.u32(arch_key(gkey::KEY_LEN, a));
    hp.n_ctx_train      = gf.u32(arch_key(gkey::CTX_LEN, a));
    hp.rms_eps          = gf.f32(arch_key(gkey::RMS_EPS, a));
    hp.rope_theta_global = gf.f32_or(arch_key(gkey::ROPE_FREQ_BASE, a), GEMMA3_ROPE_GLOBAL);
    if (gf.has(arch_key(gkey::SLIDING_WINDOW, a))) {
        hp.sliding_window = (int32_t) gf.u32(arch_key(gkey::SLIDING_WINDOW, a));
    }

    ggml_tensor * te = gf.tensor("token_embd.weight");
    if (!te) MYLLAMA_ABORT("missing token_embd.weight");
    hp.n_vocab = (int32_t) te->ne[1];

    MYLLAMA_LOG("model: %s | layers=%d embd=%d heads=%d/%d head_dim=%d vocab=%d",
                model.name.c_str(), hp.n_layer, hp.n_embd, hp.n_head, hp.n_head_kv,
                hp.head_dim, hp.n_vocab);

    const size_t n_tensors = 3 + (size_t) hp.n_layer * 13;
    ggml_init_params ip = { ggml_tensor_overhead() * (n_tensors + 4), nullptr, /*no_alloc=*/true };
    model.ctx_meta = ggml_init(ip);

    auto dup = [&](const char * name) -> ggml_tensor * {
        ggml_tensor * src = gf.tensor(name);
        if (!src) return nullptr;
        ggml_tensor * t = ggml_dup_tensor(model.ctx_meta, src);
        ggml_set_name(t, name);
        return t;
    };

    model.tok_embd    = dup("token_embd.weight");
    model.output_norm = dup("output_norm.weight");
    model.output      = dup("output.weight");
    if (!model.output) {
        model.output = model.tok_embd;
        MYLLAMA_LOG("model: tied LM head (no output.weight; using token_embd.weight)");
    }

    model.layers.resize(hp.n_layer);
    char nm[128];
    for (int i = 0; i < hp.n_layer; i++) {
        auto & L = model.layers[i];
#define DUP(field, fmt) snprintf(nm, sizeof(nm), fmt, i); L.field = dup(nm); \
    if (!L.field) MYLLAMA_ABORT("missing tensor: %s", nm);
        DUP(attn_norm,           "blk.%d.attn_norm.weight");
        DUP(wq,                  "blk.%d.attn_q.weight");
        DUP(wk,                  "blk.%d.attn_k.weight");
        DUP(wv,                  "blk.%d.attn_v.weight");
        DUP(wo,                  "blk.%d.attn_output.weight");
        DUP(attn_q_norm,         "blk.%d.attn_q_norm.weight");
        DUP(attn_k_norm,         "blk.%d.attn_k_norm.weight");
        DUP(ffn_norm,            "blk.%d.ffn_norm.weight");
        DUP(ffn_gate,            "blk.%d.ffn_gate.weight");
        DUP(ffn_up,              "blk.%d.ffn_up.weight");
        DUP(ffn_down,            "blk.%d.ffn_down.weight");
        DUP(post_attention_norm, "blk.%d.post_attention_norm.weight");
        DUP(post_ffw_norm,       "blk.%d.post_ffw_norm.weight");
#undef DUP
    }

    ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(model.ctx_meta, buft);
    if (!buf) MYLLAMA_ABORT("failed to allocate weight buffer");
    model.bufs.push_back(buf);

    std::vector<ggml_tensor *> tensors = { model.tok_embd, model.output_norm };
    if (model.output != model.tok_embd) {
        tensors.push_back(model.output);
    }
    for (auto & L : model.layers) {
        tensors.insert(tensors.end(), {
            L.attn_norm, L.wq, L.wk, L.wv, L.wo, L.attn_q_norm, L.attn_k_norm,
            L.ffn_norm, L.ffn_gate, L.ffn_up, L.ffn_down,
            L.post_attention_norm, L.post_ffw_norm,
        });
    }
    load_tensors(mp.path, gf, tensors);
    load_embd(model, model.tok_embd);

    MYLLAMA_LOG("model: weights loaded (%zu tensors)", tensors.size());
    return true;
}

void gemma3_model::build_rope_trace_graph(ggml_context * ctx, ggml_cgraph * gf,
                                          ggml_tensor * embd_in, ggml_tensor * pos,
                                          int layer_index,
                                          ggml_tensor ** out_q_rope,
                                          ggml_tensor ** out_k_rope) const {
    const auto & hp = hparams;
    const int hd = hp.head_dim;
    const int n_head = hp.n_head;
    const int n_head_kv = hp.n_head_kv;
    const auto & L = layers[layer_index];

    ggml_tensor * cur = rms_norm(ctx, embd_in, L.attn_norm, hp.rms_eps);
    ggml_build_forward_expand(gf, cur);

    ggml_tensor * Q = linear(ctx, L.wq, cur);
    ggml_tensor * K = linear(ctx, L.wk, cur);
    ggml_build_forward_expand(gf, Q);
    ggml_build_forward_expand(gf, K);

    const int64_t n_tokens = cur->ne[1];
    Q = ggml_reshape_3d(ctx, Q, hd, n_head, n_tokens);
    K = ggml_reshape_3d(ctx, K, hd, n_head_kv, n_tokens);

    Q = rms_norm(ctx, Q, L.attn_q_norm, hp.rms_eps);
    K = rms_norm(ctx, K, L.attn_k_norm, hp.rms_eps);
    ggml_build_forward_expand(gf, Q);
    ggml_build_forward_expand(gf, K);

    const float freq = rope_freq_for_layer(layer_index);
    ggml_tensor * Q_rope = rope_neox(ctx, Q, pos, hd, freq, hp.n_ctx_train);
    ggml_tensor * K_rope = rope_neox(ctx, K, pos, hd, freq, hp.n_ctx_train);
    ggml_build_forward_expand(gf, Q_rope);
    ggml_build_forward_expand(gf, K_rope);

    if (out_q_rope) *out_q_rope = Q_rope;
    if (out_k_rope) *out_k_rope = K_rope;
}

ggml_tensor * gemma3_model::build_decoder_layer_graph(ggml_context * ctx, ggml_cgraph * gf,
                                                      ggml_tensor * hidden_in, ggml_tensor * pos,
                                                      ggml_tensor * mask_sliding,
                                                      ggml_tensor * mask_global,
                                                      int layer_index,
                                                      DecoderLayerDebug * dbg,
                                                      KvCache * kv, int n_kv,
                                                      ggml_tensor * kv_write_idxs,
                                                      ggml_tensor * kv_gather_idxs,
                                                      const std::vector<AttnSegment> * segs,
                                                      const std::vector<ggml_tensor *> * seg_masks_sliding,
                                                      const std::vector<ggml_tensor *> * seg_masks_global) const {
    const auto & hp = hparams;
    const int hd = hp.head_dim;
    const int n_head = hp.n_head;
    const int n_head_kv = hp.n_head_kv;
    const float kq_scale = 1.0f / sqrtf((float) hd);
    const auto & L = layers[layer_index];

    ggml_tensor * inpSA = hidden_in;

    ggml_tensor * cur = rms_norm(ctx, hidden_in, L.attn_norm, hp.rms_eps);
    if (dbg) dbg->attn_norm_out = cur;

    ggml_tensor * Q = linear(ctx, L.wq, cur);
    ggml_tensor * K = linear(ctx, L.wk, cur);
    ggml_tensor * V = linear(ctx, L.wv, cur);

    const int64_t n_tokens = cur->ne[1];
    Q = ggml_reshape_3d(ctx, Q, hd, n_head, n_tokens);
    K = ggml_reshape_3d(ctx, K, hd, n_head_kv, n_tokens);
    V = ggml_reshape_3d(ctx, V, hd, n_head_kv, n_tokens);

    Q = rms_norm(ctx, Q, L.attn_q_norm, hp.rms_eps);
    K = rms_norm(ctx, K, L.attn_k_norm, hp.rms_eps);

    const float freq = rope_freq_for_layer(layer_index);
    Q = rope_neox(ctx, Q, pos, hd, freq, hp.n_ctx_train);
    K = rope_neox(ctx, K, pos, hd, freq, hp.n_ctx_train);
    if (dbg) {
        dbg->Q_rope = Q;
        dbg->K_rope = K;
    }

    ggml_tensor * mask = is_gemma3_global_layer(layer_index) ? mask_global : mask_sliding;
    ggml_tensor * attn_probs = nullptr;
    if (kv && kv_write_idxs && kv_gather_idxs && segs && !segs->empty() &&
        seg_masks_sliding && seg_masks_global) {
        const auto & masks = is_gemma3_global_layer(layer_index) ? *seg_masks_global
                                                                  : *seg_masks_sliding;
        cur = build_attention_segmented(ctx, gf, Q, K, V, kv->k_layer(layer_index),
                                        kv->v_layer(layer_index), kv_write_idxs, kv_gather_idxs,
                                        *segs, masks, hd, n_head, n_head_kv, kq_scale);
    } else if (kv && kv_write_idxs && kv_gather_idxs) {
        cur = build_attention_paged(ctx, gf, Q, K, V, kv->k_layer(layer_index), kv->v_layer(layer_index),
                                    kv_write_idxs, kv_gather_idxs, mask, n_kv, hd, n_head, n_head_kv, kq_scale,
                                    dbg ? &attn_probs : nullptr);
    } else {
        cur = build_attention_prefill(ctx, gf, Q, K, V, mask, hd, n_head, n_head_kv, kq_scale,
                                      dbg ? &attn_probs : nullptr);
    }
    if (dbg) dbg->attn_probs = attn_probs;

    cur = linear(ctx, L.wo, cur);
    if (dbg) dbg->attn_out = cur;

    cur = ggml_add(ctx, inpSA, rms_norm(ctx, cur, L.post_attention_norm, hp.rms_eps));

    inpSA = cur;
    cur = rms_norm(ctx, cur, L.ffn_norm, hp.rms_eps);
    ggml_tensor * gate = linear(ctx, L.ffn_gate, cur);
    ggml_tensor * up   = linear(ctx, L.ffn_up, cur);
    cur = gelu_glu(ctx, gate, up);
    cur = linear(ctx, L.ffn_down, cur);
    ggml_tensor * out = ggml_add(ctx, inpSA, rms_norm(ctx, cur, L.post_ffw_norm, hp.rms_eps));
    if (dbg) dbg->block_out = out;
    return out;
}

ggml_tensor * gemma3_model::build_forward_graph(ggml_context * ctx, ggml_cgraph * gf,
                                                ggml_tensor * embd_in, ggml_tensor * pos,
                                                ggml_tensor * mask_sliding,
                                                ggml_tensor * mask_global,
                                                KvCache * kv, int n_kv,
                                                ggml_tensor * kv_write_idxs,
                                                ggml_tensor * kv_gather_idxs,
                                                ggml_tensor * logits_col_idxs,
                                                const std::vector<AttnSegment> * segs,
                                                const std::vector<ggml_tensor *> * seg_masks_sliding,
                                                const std::vector<ggml_tensor *> * seg_masks_global) const {
    const auto & hp = hparams;

    ggml_tensor * inpL = ggml_scale(ctx, embd_in, sqrtf((float) hp.n_embd));

    for (int il = 0; il < hp.n_layer; il++) {
        inpL = build_decoder_layer_graph(ctx, gf, inpL, pos, mask_sliding, mask_global, il, nullptr,
                                         kv, n_kv, kv_write_idxs, kv_gather_idxs,
                                         segs, seg_masks_sliding, seg_masks_global);
    }

    if (logits_col_idxs) {
        inpL = ggml_get_rows(ctx, inpL, logits_col_idxs);
    } else {
        const int64_t n_tokens = inpL->ne[1];
        if (n_tokens > 1) {
            inpL = ggml_view_2d(ctx, inpL, inpL->ne[0], 1, inpL->nb[1],
                                (size_t) (n_tokens - 1) * inpL->nb[1]);
        }
    }

    return lm_head_logits(ctx, gf, inpL, output_norm, output, hp.rms_eps);
}

} // namespace myllama