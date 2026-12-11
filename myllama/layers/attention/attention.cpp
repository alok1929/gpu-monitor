#include "layers/attention/attention.h"
#include "common.h"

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

ggml_tensor * build_attention_paged(ggml_context * ctx, ggml_cgraph * gf,
                                    ggml_tensor * q, ggml_tensor * k_cur, ggml_tensor * v_cur,
                                    ggml_tensor * k_pool, ggml_tensor * v_pool,
                                    ggml_tensor * kv_write_idxs, ggml_tensor * kv_gather_idxs,
                                    ggml_tensor * attn_mask, int n_kv,
                                    int head_dim, int n_head, int n_head_kv, float scale,
                                    ggml_tensor ** out_attn_probs) {
    const int64_t n_tokens = q->ne[2];
    const int64_t n_embd_kv = (int64_t) head_dim * n_head_kv;

    ggml_tensor * k_rows = ggml_reshape_2d(ctx, k_cur, n_embd_kv, n_tokens);
    ggml_tensor * v_rows = ggml_reshape_2d(ctx, v_cur, n_embd_kv, n_tokens);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_pool, k_rows, kv_write_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_pool, v_rows, kv_write_idxs));

    ggml_tensor * k_g = ggml_get_rows(ctx, k_pool, kv_gather_idxs);
    ggml_tensor * v_g = ggml_get_rows(ctx, v_pool, kv_gather_idxs);
    ggml_tensor * k = ggml_reshape_3d(ctx, k_g, head_dim, n_head_kv, n_kv);
    ggml_tensor * v = ggml_reshape_3d(ctx, v_g, head_dim, n_head_kv, n_kv);

    return build_attention_prefill(ctx, gf, q, k, v, attn_mask, head_dim, n_head, n_head_kv, scale,
                                   out_attn_probs);
}

ggml_tensor * build_attention_segmented(ggml_context * ctx, ggml_cgraph * gf,
                                        ggml_tensor * q, ggml_tensor * k_cur, ggml_tensor * v_cur,
                                        ggml_tensor * k_pool, ggml_tensor * v_pool,
                                        ggml_tensor * kv_write_idxs, ggml_tensor * kv_gather_idxs,
                                        const std::vector<AttnSegment> & segs,
                                        const std::vector<ggml_tensor *> & masks,
                                        int head_dim, int n_head, int n_head_kv, float scale) {
    if (segs.empty()) MYLLAMA_ABORT("build_attention_segmented: no segments");
    if (masks.size() != segs.size()) MYLLAMA_ABORT("build_attention_segmented: mask count mismatch");

    const int64_t n_tokens = q->ne[2];
    const int64_t n_embd_kv = (int64_t) head_dim * n_head_kv;
    const int64_t n_embd = (int64_t) head_dim * n_head;

    ggml_tensor * k_rows = ggml_reshape_2d(ctx, k_cur, n_embd_kv, n_tokens);
    ggml_tensor * v_rows = ggml_reshape_2d(ctx, v_cur, n_embd_kv, n_tokens);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, k_pool, k_rows, kv_write_idxs));
    ggml_build_forward_expand(gf, ggml_set_rows(ctx, v_pool, v_rows, kv_write_idxs));

    ggml_tensor * out = nullptr;
    for (size_t si = 0; si < segs.size(); si++) {
        const AttnSegment & S = segs[si];
        if (S.n_q <= 0 || S.n_kv <= 0) MYLLAMA_ABORT("empty attention segment");

        ggml_tensor * q_seg = ggml_view_3d(ctx, q, head_dim, n_head, S.n_q,
                                           q->nb[1], q->nb[2],
                                           (size_t) S.q_offset * q->nb[2]);
        q_seg = ggml_cont(ctx, q_seg);

        ggml_tensor * gather_seg = ggml_view_1d(ctx, kv_gather_idxs, S.n_kv,
                                                (size_t) S.kv_offset * ggml_element_size(kv_gather_idxs));
        gather_seg = ggml_cont(ctx, gather_seg);

        ggml_tensor * k_g = ggml_get_rows(ctx, k_pool, gather_seg);
        ggml_tensor * v_g = ggml_get_rows(ctx, v_pool, gather_seg);
        ggml_tensor * k = ggml_reshape_3d(ctx, k_g, head_dim, n_head_kv, S.n_kv);
        ggml_tensor * v = ggml_reshape_3d(ctx, v_g, head_dim, n_head_kv, S.n_kv);

        ggml_tensor * cur = build_attention_prefill(ctx, gf, q_seg, k, v, masks[si],
                                                    head_dim, n_head, n_head_kv, scale, nullptr);
        // cur is [n_embd, n_q]
        if (!out) {
            out = cur;
        } else {
            out = ggml_concat(ctx, out, cur, 1);
            ggml_build_forward_expand(gf, out);
        }
    }

    // Ensure contiguous [n_embd, n_tokens] for downstream linear layers.
    if (out->ne[0] != n_embd || out->ne[1] != n_tokens) {
        MYLLAMA_ABORT("segmented attn shape mismatch: got [%lld,%lld] want [%lld,%lld]",
                      (long long) out->ne[0], (long long) out->ne[1],
                      (long long) n_embd, (long long) n_tokens);
    }
    return out;
}

} // namespace myllama
