#pragma once

#include "utils/gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace myllama {

// GGUF token_type values (llama.cpp LLAMA_TOKEN_TYPE_*).
enum TokenType : int32_t {
    TOK_UNDEFINED    = 0,
    TOK_NORMAL       = 1,
    TOK_UNKNOWN      = 2,
    TOK_CONTROL      = 3,
    TOK_USER_DEFINED = 4,
    TOK_UNUSED       = 5,
    TOK_BYTE         = 6,
};

struct Vocab {
    std::vector<std::string> id_to_token;
    std::vector<float>       scores;
    std::vector<int32_t>     token_types;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::vector<int32_t>     special_tokens; // CONTROL|USER_DEFINED|UNKNOWN, longest-first

    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t unk_id = 3;
    bool    add_bos = true;
    bool    add_eos = false;
    bool    add_space_prefix = false;
    std::string tokenizer_model; // "llama" => SPM

    void load(const GgufFile & gf);

    // llama.cpp-compatible SPM tokenization (score-priority BPE merges).
    // add_special controls BOS/EOS; parse_special extracts CONTROL/UNKNOWN specials.
    std::vector<int32_t> tokenize(const std::string & text,
                                  bool add_special = true,
                                  bool parse_special = true) const;
    std::string token_to_piece(int32_t id) const;

    // Gemma-3-IT: user turn wrapper from the model card chat template.
    std::string wrap_user_prompt(const std::string & user_message) const;

    // SentencePiece-style pieces → readable text (▁ → space).
    std::string pieces_to_text(const std::string & pieces) const;

    int32_t text_to_token(const std::string & text) const;
    int32_t byte_to_token(uint8_t ch) const;
};

} // namespace myllama
