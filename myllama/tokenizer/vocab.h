#pragma once

#include "utils/gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace myllama {

struct Vocab {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int32_t> token_to_id;
    std::vector<std::vector<int32_t>> by_first_byte;

    int32_t bos_id = -1;
    int32_t eos_id = -1;
    bool    add_bos  = true;

    void load(const GgufFile & gf);

    // Longest-prefix match over the vocab (Gemma GGUF has no BPE merges list).
    // add_special=false skips BOS (for suffixes appended after a cached prefix).
    std::vector<int32_t> tokenize(const std::string & text, bool add_special = true) const;
    std::string token_to_piece(int32_t id) const;

    // Gemma-3-IT: user turn wrapper from the model card chat template.
    std::string wrap_user_prompt(const std::string & user_message) const;

    // SentencePiece-style pieces → readable text (▁ → space).
    std::string pieces_to_text(const std::string & pieces) const;
};

} // namespace myllama