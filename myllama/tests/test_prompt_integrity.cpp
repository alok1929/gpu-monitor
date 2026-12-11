#include "engine/prompt_build.h"
#include "tokenizer/vocab.h"
#include "utils/gguf.h"
#include "common.h"

#include <cstdio>
#include <fstream>
#include <string>

using namespace myllama;

static int g_fails = 0;
#define CHECK(cond) do { \
    if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); g_fails++; } \
} while (0)

int main() {
    const char * model = "models/gemma-3-1b-it-Q4_K_M.gguf";
    GgufFile gf(model);
    Vocab vocab;
    vocab.load(gf);

    const std::string question = "Tell number of males in MCD";
    const std::string csv_tail = ",ALL,299,260,1,560,0,0,0,0,299,260,1,560";

    // 1) Question alone must survive every stage.
    {
        PromptStageLog s = build_and_trace_prompt(vocab, question);
        CHECK(s.raw_user_input == question);
        CHECK(prompt_contains_question(s, question));
        CHECK(s.serialized_chat_prompt.find(csv_tail) == std::string::npos);
        CHECK(s.decoded_tokens.find(csv_tail) == std::string::npos);
    }

    // 2) CSV as context + question: question must remain; CSV must not replace it.
    {
        std::ifstream in("../Still Birth Table-2024.xlsx - S-1.csv");
        if (!in) in.open("Still Birth Table-2024.xlsx - S-1.csv");
        if (!in) in.open("../gpu-shit/Still Birth Table-2024.xlsx - S-1.csv");
        std::string context;
        if (in) {
            context.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        } else {
            // Minimal stand-in if the CSV is not on the relative path.
            context = "TABLE : S-1\nSTILL BIRTH...\n1,MCD,786,594,...\n" + csv_tail + "\n";
        }
        PromptStageLog s = build_and_trace_prompt(vocab, question, context);
        CHECK(s.raw_user_input == question);
        CHECK(prompt_contains_question(s, question));
        CHECK(s.before_template.find("Question:\n" + question) != std::string::npos);
        CHECK(s.before_template.find("male=") != std::string::npos ||
              s.before_template.find("MCD") != std::string::npos);
        CHECK(s.decoded_tokens.find("<unk>") == std::string::npos);
        // Decoded path still contains the natural-language question.
        CHECK(s.decoded_tokens.find("Tell number of males in MCD") != std::string::npos ||
              s.decoded_tokens.find("males") != std::string::npos);
    }

    // 3) Accidental CSV-only input must NOT be treated as containing the question.
    {
        PromptStageLog s = build_and_trace_prompt(vocab, csv_tail);
        CHECK(s.raw_user_input == csv_tail);
        CHECK(!prompt_contains_question(s, question));
        CHECK(s.serialized_chat_prompt.find(question) == std::string::npos);
    }

    if (g_fails) {
        fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    printf("test_prompt_integrity: ok\n");
    return 0;
}
