#pragma once

#include "config.h"
#include "engine/generate_options.h"
#include "engine/kv_cache.h"
#include "models/gemma3.h"
#include "tokenizer/vocab.h"

#include "ggml-backend.h"
#include "ggml-alloc.h"

namespace myllama {

struct ModelRunner {
    const gemma3_model * model = nullptr;
    ContextParams        cp;

    ggml_backend_t backend = nullptr;
    ggml_gallocr_t galloc  = nullptr;
    KvCache        kv;
    std::vector<char> graph_mem;

    void init(const gemma3_model & m, const ContextParams & cp_);
    void free();
    ~ModelRunner() { free(); }

    // Tokenize prompt, embed, run each layer's pre-attention path through RoPE; print debug values.
    void trace_rope_for_prompt(const Vocab & vocab, const std::string & prompt);

    // Greedy continuation (new tokens only as SentencePiece pieces).
    std::string generate_greedy(const Vocab & vocab, const std::string & prompt,
                                const GenerateOptions & opt = {});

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