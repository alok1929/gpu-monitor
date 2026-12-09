#include "tokenizer/vocab.h"
#include "common.h"

#include <algorithm>
#include <cstdint>

namespace myllama {

void Vocab::load(const GgufFile & gf) {
    id_to_token = gf.arr_strs(gkey::TOK_LIST);
    token_to_id.reserve(id_to_token.size() * 2);
    for (int32_t i = 0; i < (int32_t) id_to_token.size(); i++) {
        const std::string & t = id_to_token[i];
        if (!t.empty()) token_to_id[t] = i;
    }

    by_first_byte.assign(256, {});
    for (int32_t i = 0; i < (int32_t) id_to_token.size(); i++) {
        const std::string & t = id_to_token[i];
        if (t.empty()) continue;
        by_first_byte[(unsigned char) t[0]].push_back(i);
    }
    for (auto & v : by_first_byte) {
        std::sort(v.begin(), v.end(), [&](int32_t a, int32_t b) {
            return id_to_token[a].size() > id_to_token[b].size();
        });
    }

    bos_id = gf.has(gkey::TOK_BOS) ? gf.i32(gkey::TOK_BOS) : -1;
    eos_id = gf.has(gkey::TOK_EOS) ? gf.i32(gkey::TOK_EOS) : -1;
    add_bos = gf.val_bool_or(gkey::TOK_ADD_BOS, true);

    MYLLAMA_LOG("vocab: %zu tokens (longest-prefix tokenizer), bos=%d add_bos=%d",
                id_to_token.size(), bos_id, (int) add_bos);
}

std::vector<int32_t> Vocab::tokenize(const std::string & raw, bool add_special) const {
    std::vector<int32_t> out;
    if (add_special && add_bos && bos_id >= 0) out.push_back(bos_id);

    // SentencePiece normalization: spaces are stored as U+2581 in the vocab.
    std::string text;
    text.reserve(raw.size() + raw.size() / 2);
    for (char ch : raw) {
        if (ch == ' ') text += "\xe2\x96\x81";
        else           text.push_back(ch);
    }

    size_t pos = 0;
    while (pos < text.size()) {
        int32_t best = -1;
        size_t best_len = 0;
        const unsigned char c = (unsigned char) text[pos];
        for (int32_t id : by_first_byte[c]) {
            const std::string & t = id_to_token[id];
            if (text.compare(pos, t.size(), t) == 0 && t.size() > best_len) {
                best = id;
                best_len = t.size();
            }
        }
        if (best < 0) {
            out.push_back(3); // <unk>
            pos += 1;
        } else {
            out.push_back(best);
            pos += best_len;
        }
    }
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
    const char * sp = "\xe2\x96\x81"; // U+2581 lower block (SentencePiece space)
    const size_t sp_len = 3;
    for (size_t i = 0; i < pieces.size();) {
        if (i + sp_len <= pieces.size() && pieces.compare(i, sp_len, sp) == 0) {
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