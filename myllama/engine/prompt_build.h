#pragma once

#include "tokenizer/vocab.h"

#include <cstdio>
#include <string>
#include <vector>

namespace myllama {

// Build the user-turn body. Context (e.g. a CSV table) is attached explicitly so a
// question cannot be replaced by dataset rows.
std::string build_user_message(const std::string & question, const std::string & context = {});

struct PromptStageLog {
    std::string raw_user_input;
    std::string before_template;
    std::string serialized_chat_prompt;
    std::string tokenizer_input;
    std::string decoded_tokens;
    std::vector<int32_t> token_ids;
};

// Construct the Gemma chat prompt and record every stage for corruption checks.
PromptStageLog build_and_trace_prompt(const Vocab & vocab,
                                      const std::string & question,
                                      const std::string & context = {},
                                      FILE * log = nullptr);

// True if question appears unchanged in the serialized prompt and decoded tokens.
bool prompt_contains_question(const PromptStageLog & stages, const std::string & question);

} // namespace myllama
