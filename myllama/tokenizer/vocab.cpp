#include "tokenizer/vocab.h"
#include "common.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <queue>
#include <utility>

namespace myllama {

namespace {

constexpr const char * k_escaped_space = "\xe2\x96\x81"; // U+2581

inline size_t utf8_len(char src) {
    // Same lookup as llama.cpp unicode_len_utf8.
    static const size_t lookup[] = {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4
    };
    return lookup[static_cast<uint8_t>(src) >> 4];
}

void escape_whitespace(std::string & text) {
    std::string out;
    out.reserve(text.size() + text.size() / 8);
    for (char ch : text) {
        if (ch == ' ') out += k_escaped_space;
        else out.push_back(ch);
    }
    text.swap(out);
}

struct SpmSymbol {
    int prev = -1;
    int next = -1;
    const char * text = nullptr;
    size_t n = 0;
};

struct SpmBigram {
    int left = -1;
    int right = -1;
    float score = 0.0f;
    size_t size = 0;

    struct Cmp {
        bool operator()(const SpmBigram & l, const SpmBigram & r) const {
            return (l.score < r.score) || (l.score == r.score && l.left > r.left);
        }
    };
};

enum class FragKind { Raw, Token };

struct Fragment {
    FragKind kind = FragKind::Raw;
    const std::string * raw = nullptr;
    size_t offset = 0;
    size_t length = 0;
    int32_t token = -1;

    Fragment(const std::string & text, size_t off, size_t len)
        : kind(FragKind::Raw), raw(&text), offset(off), length(len) {}
    explicit Fragment(int32_t id) : kind(FragKind::Token), token(id) {}
};

// Specials processed longest-first (same order as llama.cpp cache_special_tokens).
// Each special is fully applied across all current fragments before the next.
std::vector<Fragment> split_on_special(const Vocab & vocab,
                                       const std::string & raw_text,
                                       bool parse_special) {
    std::vector<Fragment> frags;
    if (!raw_text.empty()) frags.emplace_back(raw_text, 0, raw_text.size());

    for (const int32_t special_id : vocab.special_tokens) {
        const std::string & needle = vocab.id_to_token[special_id];
        const int32_t ty = vocab.token_types[special_id];
        if (!parse_special && (ty == TOK_CONTROL || ty == TOK_UNKNOWN)) continue;
        if (needle.empty()) continue;

        std::vector<Fragment> next;
        next.reserve(frags.size());
        for (const Fragment & frag : frags) {
            if (frag.kind != FragKind::Token) {
                // Raw
            } else {
                next.push_back(frag);
                continue;
            }
            const std::string & raw = *frag.raw;
            size_t pos = frag.offset;
            const size_t end = frag.offset + frag.length;
            while (pos < end) {
                size_t match = raw.find(needle, pos);
                if (match == std::string::npos || match >= end) {
                    next.emplace_back(raw, pos, end - pos);
                    break;
                }
                if (match > pos) {
                    next.emplace_back(raw, pos, match - pos);
                }
                next.emplace_back(special_id);
                pos = match + needle.size();
            }
        }
        frags.swap(next);
    }
    return frags;
}

void spm_tokenize(const Vocab & vocab,
                  const std::string & text,
                  std::vector<int32_t> & output) {
    if (text.empty()) return;

    std::vector<SpmSymbol> symbols;
    symbols.reserve(text.size());
    int index = 0;
    size_t offs = 0;
    while (offs < text.size()) {
        SpmSymbol sym;
        size_t len = utf8_len(text[offs]);
        sym.text = text.c_str() + offs;
        sym.n = std::min(len, text.size() - offs);
        offs += sym.n;
        sym.prev = index - 1;
        sym.next = offs == text.size() ? -1 : index + 1;
        symbols.push_back(sym);
        index++;
    }

    std::priority_queue<SpmBigram, std::vector<SpmBigram>, SpmBigram::Cmp> work_queue;
    std::map<std::string, std::pair<int, int>> rev_merge;

    auto try_add_bigram = [&](int left, int right) {
        if (left == -1 || right == -1) return;
        const std::string merged(symbols[left].text,
                                 symbols[left].n + symbols[right].n);
        const int32_t token = vocab.text_to_token(merged);
        if (token < 0 || (size_t) token >= vocab.id_to_token.size()) return;

        SpmBigram bigram;
        bigram.left = left;
        bigram.right = right;
        bigram.score = vocab.scores[token];
        bigram.size = merged.size();
        work_queue.push(bigram);
        rev_merge[merged] = { left, right };
    };

    for (int i = 1; i < (int) symbols.size(); ++i) {
        try_add_bigram(i - 1, i);
    }

    while (!work_queue.empty()) {
        SpmBigram bigram = work_queue.top();
        work_queue.pop();

        SpmSymbol & left_sym = symbols[bigram.left];
        SpmSymbol & right_sym = symbols[bigram.right];
        if (left_sym.n == 0 || right_sym.n == 0 ||
            left_sym.n + right_sym.n != bigram.size) {
            continue;
        }

        left_sym.n += right_sym.n;
        right_sym.n = 0;
        left_sym.next = right_sym.next;
        if (right_sym.next >= 0) {
            symbols[right_sym.next].prev = bigram.left;
        }

        try_add_bigram(left_sym.prev, bigram.left);
        try_add_bigram(bigram.left, left_sym.next);
    }

    auto resegment = [&](SpmSymbol & symbol) {
        std::vector<const SpmSymbol *> todo = { &symbol };
        while (!todo.empty()) {
            const SpmSymbol & cur = *todo.back();
            todo.pop_back();

            const std::string piece(cur.text, cur.n);
            const int32_t token = vocab.text_to_token(piece);
            if (token >= 0) {
                output.push_back(token);
                continue;
            }

            auto p = rev_merge.find(piece);
            if (p == rev_merge.end()) {
                for (size_t j = 0; j < cur.n; ++j) {
                    output.push_back(vocab.byte_to_token((uint8_t) cur.text[j]));
                }
                continue;
            }
            todo.push_back(&symbols[p->second.second]);
            todo.push_back(&symbols[p->second.first]);
        }
    };

    for (int i = 0; i != -1; i = symbols[i].next) {
        resegment(symbols[i]);
    }
}

} // namespace

void Vocab::load(const GgufFile & gf) {
    id_to_token = gf.arr_strs(gkey::TOK_LIST);
    const size_t n = id_to_token.size();

    if (gf.has(gkey::TOK_SCORES)) {
        scores = gf.arr_f32(gkey::TOK_SCORES);
        if (scores.size() != n) MYLLAMA_ABORT("tokenizer scores size mismatch");
    } else {
        scores.assign(n, 0.0f);
    }

    if (gf.has(gkey::TOK_TYPES)) {
        token_types = gf.arr_i32(gkey::TOK_TYPES);
        if (token_types.size() != n) MYLLAMA_ABORT("tokenizer token_type size mismatch");
    } else {
        token_types.assign(n, TOK_NORMAL);
    }

    tokenizer_model = gf.has(gkey::TOK_MODEL) ? gf.str(gkey::TOK_MODEL) : "llama";

    token_to_id.clear();
    token_to_id.reserve(n * 2);
    for (int32_t i = 0; i < (int32_t) n; i++) {
        const std::string & t = id_to_token[i];
        if (!t.empty()) token_to_id.emplace(t, i);
    }

    bos_id = gf.has(gkey::TOK_BOS) ? gf.i32(gkey::TOK_BOS) : -1;
    eos_id = gf.has(gkey::TOK_EOS) ? gf.i32(gkey::TOK_EOS) : -1;
    unk_id = gf.has(gkey::TOK_UNK) ? gf.i32(gkey::TOK_UNK) : 3;
    add_bos = gf.val_bool_or(gkey::TOK_ADD_BOS, true);
    add_eos = gf.val_bool_or(gkey::TOK_ADD_EOS, false);
    // SPM default in llama.cpp is true; GGUF may override (Gemma sets false).
    add_space_prefix = gf.val_bool_or(gkey::TOK_ADD_PREFIX, tokenizer_model == "llama");

    special_tokens.clear();
    special_tokens.reserve(4096);
    for (int32_t i = 0; i < (int32_t) n; i++) {
        const int32_t ty = token_types[i];
        if (ty == TOK_CONTROL || ty == TOK_USER_DEFINED || ty == TOK_UNKNOWN) {
            special_tokens.push_back(i);
        }
    }
    std::sort(special_tokens.begin(), special_tokens.end(),
              [&](int32_t a, int32_t b) {
                  return id_to_token[a].size() > id_to_token[b].size();
              });

    MYLLAMA_LOG("vocab: %zu tokens (SPM score-merge, model=%s), bos=%d add_bos=%d "
                "add_eos=%d add_space_prefix=%d specials=%zu",
                n, tokenizer_model.c_str(), bos_id, (int) add_bos, (int) add_eos,
                (int) add_space_prefix, special_tokens.size());
}

int32_t Vocab::text_to_token(const std::string & text) const {
    auto it = token_to_id.find(text);
    return it == token_to_id.end() ? -1 : it->second;
}

int32_t Vocab::byte_to_token(uint8_t ch) const {
    static const char * hex = "0123456789ABCDEF";
    char buf[8];
    buf[0] = '<';
    buf[1] = '0';
    buf[2] = 'x';
    buf[3] = hex[ch >> 4];
    buf[4] = hex[ch & 15];
    buf[5] = '>';
    buf[6] = 0;
    int32_t id = text_to_token(buf);
    if (id >= 0) return id;
    id = text_to_token(std::string(1, (char) ch));
    return id >= 0 ? id : unk_id;
}

std::vector<int32_t> Vocab::tokenize(const std::string & raw,
                                     bool add_special,
                                     bool parse_special) const {
    std::vector<int32_t> out;
    if (add_special && add_bos && bos_id >= 0) out.push_back(bos_id);

    const std::vector<Fragment> frags = split_on_special(*this, raw, parse_special);

    bool prepend_space = add_space_prefix;
    for (const Fragment & frag : frags) {
        if (frag.kind == FragKind::Token) {
            out.push_back(frag.token);
            prepend_space = add_space_prefix;
            continue;
        }
        std::string text = frag.raw->substr(frag.offset, frag.length);
        escape_whitespace(text);
        if (prepend_space && text.rfind(k_escaped_space, 0) != 0) {
            text.insert(0, k_escaped_space);
        }
        spm_tokenize(*this, text, out);
        prepend_space = false;
    }

    if (add_special && add_eos && eos_id >= 0) out.push_back(eos_id);
    return out;
}

std::string Vocab::token_to_piece(int32_t id) const {
    if (id < 0 || id >= (int32_t) id_to_token.size()) return "?";
    return id_to_token[id];
}

std::string Vocab::wrap_user_prompt(const std::string & user_message) const {
    return "<start_of_turn>user\n" + user_message + "<end_of_turn>\n<start_of_turn>model\n";
}

std::string Vocab::pieces_to_text(const std::string & pieces) const {
    std::string out;
    out.reserve(pieces.size());
    const size_t sp_len = 3;
    for (size_t i = 0; i < pieces.size();) {
        if (i + sp_len <= pieces.size() && pieces.compare(i, sp_len, k_escaped_space) == 0) {
            out.push_back(' ');
            i += sp_len;
        } else {
            out.push_back(pieces[i]);
            i++;
        }
    }
    return out;
}

} // namespace myllama
