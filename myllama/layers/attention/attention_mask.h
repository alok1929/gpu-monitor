#pragma once

#include <vector>

namespace myllama {

// Additive attention masks laid out [n_kv, n_q] (key index fastest): 0 = attend, -inf = blocked.
// Query i sits at absolute position query_pos_start + i; keys are positions 0..n_kv-1.
// mask_global: causal only. mask_sliding: causal + keys at least sliding_window behind the query.
void build_attn_masks_kv(int n_q, int n_kv, int query_pos_start, int sliding_window,
                         std::vector<float> & mask_global,
                         std::vector<float> & mask_sliding);

// Continuous batching: queries and keys concatenated per sequence in order.
void build_attn_masks_continuous_batch(const std::vector<int> & n_q_per_seq,
                                       const std::vector<int> & n_kv_per_seq,
                                       const std::vector<int> & q_pos_start,
                                       int sliding_window,
                                       std::vector<float> & mask_global,
                                       std::vector<float> & mask_sliding);

} // namespace myllama
