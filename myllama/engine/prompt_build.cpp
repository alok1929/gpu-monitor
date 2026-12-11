#include "engine/prompt_build.h"
#include "common.h"

#include <sstream>
#include <string>
#include <vector>

namespace myllama {

namespace {

std::vector<std::string> split_csv(const std::string & line) {
    std::vector<std::string> cells;
    std::string cur;
    for (char c : line) {
        if (c == ',') {
            cells.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur.push_back(c);
        }
    }
    cells.push_back(cur);
    return cells;
}

// CSV exports from Excel often use CRLF; '\r' is not in the SentencePiece vocab
// and becomes <unk>, which wrecks table reading for small models.
std::string normalize_context_text(const std::string & text) {
    std::ostringstream cleaned;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ',' || line.back() == ' ')) {
            line.pop_back();
        }
        cleaned << line << '\n';
    }
    return cleaned.str();
}

// Flatten S-1-style multi-header still-birth grids into labeled facts a 1B model can read.
// Falls back to cleaned raw text when the layout is not recognized.
std::string format_context_for_qa(const std::string & text) {
    const std::string cleaned = normalize_context_text(text);
    std::istringstream in(cleaned);
    std::string line;
    std::ostringstream facts;
    std::string area; // URBAN / RURAL
    bool wrote = false;

    auto try_data_row = [&](const std::vector<std::string> & c) {
        // Expect: SL, DISTRICT, then 4+4+4 measure cells (inst / dom / all).
        if (c.size() < 14 || area.empty()) return false;
        const std::string & dist = c[1];
        if (dist.empty()) return false;
        auto emit = [&](const char * group, int base) {
            if (base + 3 >= (int) c.size()) return;
            facts << '[' << area << "] district=" << dist
                  << " group=" << group
                  << " male=" << c[base]
                  << " female=" << c[base + 1]
                  << " other=" << c[base + 2]
                  << " total=" << c[base + 3] << '\n';
            wrote = true;
        };
        emit("INSTITUTIONAL", 2);
        emit("DOMICILIARY", 6);
        emit("ALL", 10);
        return true;
    };

    while (std::getline(in, line)) {
        if (line.find("URBAN") != std::string::npos) area = "URBAN";
        if (line.find("RURAL") != std::string::npos) area = "RURAL";
        auto cells = split_csv(line);
        if (cells.size() >= 2) {
            const std::string & a0 = cells[0];
            const bool looks_row =
                (a0 == "1" || a0 == "2" || a0 == "3" || a0.empty() || a0 == "ALL" ||
                 (a0.size() == 1 && a0[0] >= '0' && a0[0] <= '9'));
            if (looks_row && cells[1] != "DISTRICT") {
                try_data_row(cells);
            }
        }
    }

    if (!wrote) return cleaned;
    return std::string("Labeled rows (male/female/other/total):\n") + facts.str() +
           "\nOriginal CSV (cleaned):\n" + cleaned;
}

} // namespace

std::string build_user_message(const std::string & question, const std::string & context) {
    if (context.empty()) return question;
    const std::string ctx = format_context_for_qa(context);
    return std::string(
               "Use ONLY the table below. Column labels matter:\n"
               "- male / female / other are sex counts.\n"
               "- total is male+female+other — never use total when asked for males.\n"
               "- INSTITUTIONAL / DOMICILIARY / ALL are place-of-occurrence groups.\n"
               "- URBAN and RURAL are separate; do not mix them.\n"
               "- Reply with the single requested number when asked for a count.\n\n") +
           ctx + "\nQuestion:\n" + question;
}

PromptStageLog build_and_trace_prompt(const Vocab & vocab,
                                      const std::string & question,
                                      const std::string & context,
                                      FILE * log) {
    PromptStageLog s;
    s.raw_user_input = question;
    s.before_template = build_user_message(question, context);
    s.serialized_chat_prompt = vocab.wrap_user_prompt(s.before_template);
    s.tokenizer_input = s.serialized_chat_prompt;
    s.token_ids = vocab.tokenize(s.tokenizer_input, true);

    std::string decoded;
    for (int32_t id : s.token_ids) decoded += vocab.token_to_piece(id);
    s.decoded_tokens = vocab.pieces_to_text(decoded);

    if (log) {
        fprintf(log, "========== Prompt integrity stages ==========\n");
        fprintf(log, "[1] raw user input (%zu chars):\n%s\n\n", s.raw_user_input.size(),
                s.raw_user_input.c_str());
        fprintf(log, "[2] before chat-template (%zu chars):\n%s\n\n", s.before_template.size(),
                s.before_template.c_str());
        fprintf(log, "[3] serialized chat prompt (%zu chars):\n%s\n\n",
                s.serialized_chat_prompt.size(), s.serialized_chat_prompt.c_str());
        fprintf(log, "[4] tokenizer input string (%zu chars): same as [3]\n\n",
                s.tokenizer_input.size());
        fprintf(log, "[5] decoded tokens before inference (%zu toks):\n%s\n\n",
                s.token_ids.size(), s.decoded_tokens.c_str());
        const bool has_unk = s.decoded_tokens.find("<unk>") != std::string::npos ||
                             s.decoded_tokens.find("▁<unk>") != std::string::npos;
        fprintf(log, "[check] decoded contains <unk>: %s\n\n", has_unk ? "YES (bad)" : "no");
        fflush(log);
    }
    return s;
}

bool prompt_contains_question(const PromptStageLog & stages, const std::string & question) {
    if (question.empty()) return false;
    if (stages.raw_user_input != question) return false;
    if (stages.before_template.find(question) == std::string::npos) return false;
    if (stages.serialized_chat_prompt.find(question) == std::string::npos) return false;
    if (stages.tokenizer_input.find(question) == std::string::npos) return false;
    if (stages.decoded_tokens.find(question) == std::string::npos) return false;
    return true;
}

} // namespace myllama
