#pragma once

#include "config.h"
#include "engine/generate_options.h"
#include "engine/services/kv_cache/kv_cache.h"
#include "models/gemma3.h"
#include "tokenizer/vocab.h"

#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cstdio>
#include <vector>

namespace myllama {

struct BatchSequence;
struct BatchForwardResult;

// Accumulated when ContextParams::profile_layers is true (zero cost when off).
struct ForwardProfileStats {
    int    calls = 0;
    double embed_ms = 0;
    double kv_alloc_ms = 0;
    double mask_ms = 0;
    double graph_setup_ms = 0;
    double compute_ms = 0;
    double total_ms = 0;
    // Filled by profile_decoder_layers() — one sample pass, not every forward.
    std::vector<double> layer_total_ms;
    double final_norm_ms = 0;
    double lm_head_ms = 0;
};

struct ModelRunner {
    const gemma3_model * model = nullptr;
    ContextParams        cp;

    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc  = nullptr;
    KvCache        kv;
    std::vector<char> graph_mem;
    std::vector<char> forward_graph_mem;
    ForwardProfileStats profile;

    void init(const gemma3_model & m, const ContextParams & cp_);
    void free();
    ~ModelRunner() { free(); }

    void reset_profile();
    void print_profile(FILE * out = stdout) const;
    // Optional expensive pass: time each decoder layer on tokens (diagnostic only).
    void profile_decoder_layers(const std::vector<int32_t> & tokens);

    // Tokenize prompt, embed, run each layer's pre-attention path through RoPE; print debug values.
    void trace_rope_for_prompt(const Vocab & vocab, const std::string & prompt);

    // Greedy continuation (new tokens only as SentencePiece pieces).
    std::string generate_greedy(const Vocab & vocab, const std::string & prompt,
                                const GenerateOptions & opt = {});

    // Run tokens at positions [kv_pos(), kv_pos()+n) and keep their K/V; returns next-token logits.
    // Honors ContextParams::prefill_chunk_size when tokens.size() is large.
    std::vector<float> append_tokens(const std::vector<int32_t> & tokens);
    int  kv_pos() const { return kv.n_past; }
    void kv_clear() { kv.clear(); }
    // Forget everything after n_past (a prefix checkpoint); later appends overwrite those slots.
    void kv_rollback(int n_past);

    BatchForwardResult forward_continuous_batch(const std::vector<BatchSequence> & seqs);

    // Prefill one chunk into an arbitrary slot (segmented batch of size 1).
    std::vector<float> forward_slot_chunk(int slot, const std::vector<int32_t> & tokens, int pos_start);
    bool try_forward_slot_chunk(int slot, const std::vector<int32_t> & tokens, int pos_start,
                                std::vector<float> & out_logits);

    // Shared-prefix API: prefill once, attach many sequences, release when done.
    int  prefill_shared_prefix(const std::vector<int32_t> & tokens);
    int  open_sequence(int prefix_id);
    void close_sequence(int slot);
    void release_prefix(int prefix_id);
    int  prefix_len(int prefix_id) const;

    void set_cpu_threads(int n_threads);

private:
    void log_tokenization(const Vocab & vocab, const std::vector<int32_t> & tokens,
                          const GenerateOptions & opt) const;
    void trace_forward_stack(const std::vector<int32_t> & tokens,
                             const std::vector<float> & mask_global,
                             const std::vector<float> & mask_sliding,
                             const GenerateOptions & opt,
                             std::vector<float> * final_hidden) const;
};

} // namespace myllama