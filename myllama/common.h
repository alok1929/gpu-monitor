#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

namespace myllama {

#define MYLLAMA_LOG(...)  do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } while (0)
#define MYLLAMA_ABORT(...) do { fprintf(stderr, "myllama: fatal: "); fprintf(stderr, __VA_ARGS__); \
                             fputc('\n', stderr); abort(); } while (0)

namespace gkey {
    constexpr const char * ARCH           = "general.architecture";
    constexpr const char * NAME           = "general.name";
    constexpr const char * BLOCK_COUNT    = "%s.block_count";
    constexpr const char * CTX_LEN        = "%s.context_length";
    constexpr const char * EMBD_LEN       = "%s.embedding_length";
    constexpr const char * FF_LEN         = "%s.feed_forward_length";
    constexpr const char * N_HEAD         = "%s.attention.head_count";
    constexpr const char * N_HEAD_KV      = "%s.attention.head_count_kv";
    constexpr const char * KEY_LEN        = "%s.attention.key_length";
    constexpr const char * RMS_EPS        = "%s.attention.layer_norm_rms_epsilon";
    constexpr const char * ROPE_FREQ_BASE = "%s.rope.freq_base";
    constexpr const char * SLIDING_WINDOW = "%s.attention.sliding_window";

    constexpr const char * TOK_LIST       = "tokenizer.ggml.tokens";
    constexpr const char * TOK_SCORES     = "tokenizer.ggml.scores";
    constexpr const char * TOK_TYPES      = "tokenizer.ggml.token_type";
    constexpr const char * TOK_MODEL      = "tokenizer.ggml.model";
    constexpr const char * TOK_BOS        = "tokenizer.ggml.bos_token_id";
    constexpr const char * TOK_EOS        = "tokenizer.ggml.eos_token_id";
    constexpr const char * TOK_UNK        = "tokenizer.ggml.unknown_token_id";
    constexpr const char * TOK_ADD_BOS    = "tokenizer.ggml.add_bos_token";
    constexpr const char * TOK_ADD_EOS    = "tokenizer.ggml.add_eos_token";
    constexpr const char * TOK_ADD_PREFIX = "tokenizer.ggml.add_space_prefix";
}

inline std::string arch_key(const char * fmt, const std::string & arch) {
    char buf[256];
    snprintf(buf, sizeof(buf), fmt, arch.c_str());
    return buf;
}

inline bool is_gemma3_global_layer(int il) {
    return (il + 1) % 6 == 0;
}

constexpr float GEMMA3_ROPE_LOCAL  = 10000.0f;
constexpr float GEMMA3_ROPE_GLOBAL = 1000000.0f;

} // namespace myllama