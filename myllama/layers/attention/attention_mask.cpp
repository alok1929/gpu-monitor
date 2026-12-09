#include "layers/attention/attention_mask.h"

#include <cmath>

namespace myllama {

void build_attn_masks_kv(int n_q, int n_kv, int query_pos_start, int sliding_window,
                         std::vector<float> & mask_global,
                         std::vector<float> & mask_sliding) {
    const size_t n = (size_t) n_q * n_kv;
    mask_global.assign(n, 0.0f);
    mask_sliding.assign(n, 0.0f);
    for (int i = 0; i < n_q; i++) {
        const int qi = query_pos_start + i;
        for (int j = 0; j < n_kv; j++) {
            const size_t ij = (size_t) i * n_kv + j;
            if (j > qi) {
                mask_global[ij] = -INFINITY;
                mask_sliding[ij] = -INFINITY;
            } else if (qi - j >= sliding_window) {
                mask_sliding[ij] = -INFINITY;
            }
        }
    }
}

void build_attn_masks_continuous_batch(const std::vector<int> & n_q_per_seq,
                                       const std::vector<int> & n_kv_per_seq,
                                       const std::vector<int> & q_pos_start,
                                       int sliding_window,
                                       std::vector<float> & mask_global,
                                       std::vector<float> & mask_sliding) {
    const int n_seq = (int) n_q_per_seq.size();
    int n_q = 0;
    int n_kv = 0;
    for (int i = 0; i < n_seq; i++) {
        n_q += n_q_per_seq[i];
        n_kv += n_kv_per_seq[i];
    }
    const size_t n = (size_t) n_q * n_kv;
    mask_global.assign(n, 0.0f);
    mask_sliding.assign(n, 0.0f);

    int q_base = 0;
    for (int s = 0; s < n_seq; s++) {
        const int nqs = n_q_per_seq[s];
        const int p0  = q_pos_start[s];
        for (int iq = 0; iq < nqs; iq++) {
            const int qi = p0 + iq;
            const int gq = q_base + iq;
            for (int kj = 0; kj < n_kv; kj++) {
                const size_t ij = (size_t) gq * n_kv + kj;
                int seq_k = 0;
                int k_local = kj;
                int acc = 0;
                for (int t = 0; t < n_seq; t++) {
                    if (kj < acc + n_kv_per_seq[t]) {
                        seq_k = t;
                        k_local = kj - acc;
                        break;
                    }
                    acc += n_kv_per_seq[t];
                }
                if (seq_k != s) {
                    mask_global[ij] = -INFINITY;
                    mask_sliding[ij] = -INFINITY;
                } else if (k_local > qi) {
                    mask_global[ij] = -INFINITY;
                    mask_sliding[ij] = -INFINITY;
                } else if (qi - k_local >= sliding_window) {
                    mask_sliding[ij] = -INFINITY;
                }
            }
        }
        q_base += nqs;
    }
}

} // namespace myllama
