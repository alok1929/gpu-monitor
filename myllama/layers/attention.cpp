#include "layers/attention.h"

namespace myllama {

ggml_tensor * build_attention_prefill(ggml_context * ctx, ggml_cgraph * gf,
                                      ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                      ggml_tensor * attn_mask,
                                      int head_dim, int n_head, int n_head_kv, float scale,
                                      ggml_tensor ** out_attn_probs) {
    const int64_t n_tokens = q->ne[2];

    ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, v, 0, 2, 1, 3);

    ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
    ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
    kq = ggml_soft_max_ext(ctx, kq, attn_mask, scale, 0.0f);
    if (out_attn_probs) {
        *out_attn_probs = kq;
    }

    ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, vp));
    ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);
    ggml_tensor * cur = ggml_permute(ctx, kqv, 0, 2, 1, 3);
    cur = ggml_cont_2d(ctx, cur, (int64_t) head_dim * n_head, n_tokens);

    ggml_build_forward_expand(gf, cur);
    return cur;
}

} // namespace myllama