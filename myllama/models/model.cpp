#include "models/model.h"
#include "models/gemma3.h"
#include "utils/gguf.h"
#include "common.h"

#include <fstream>

namespace myllama {

Model::~Model() {
    for (auto b : bufs) {
        if (b) ggml_backend_buffer_free(b);
    }
    if (ctx_meta) ggml_free(ctx_meta);
}

void Model::embed_tokens(const int32_t * ids, int n, float * dst) const {
    const auto    to_float = ggml_get_type_traits(embd_type)->to_float;
    const char *  base     = (const char *) embd_data;
    const int64_t n_vocab  = hparams.n_vocab;
    for (int i = 0; i < n; i++) {
        int64_t id = ids[i];
        if (id < 0 || id >= n_vocab) id = 0;
        to_float(base + (size_t) id * embd_row_bytes, dst + (size_t) i * hparams.n_embd, hparams.n_embd);
    }
}

void load_embd(Model & m, ggml_tensor * tok_embd) {
    if (!tok_embd) MYLLAMA_ABORT("missing token_embd.weight");
    if (!ggml_get_type_traits(tok_embd->type)->to_float)
        MYLLAMA_ABORT("token_embd type %s has no dequantizer", ggml_type_name(tok_embd->type));
    m.embd_type      = tok_embd->type;
    m.embd_row_bytes = ggml_row_size(tok_embd->type, m.hparams.n_embd);
    m.embd_data      = tok_embd->data;
}

void load_tensors(const std::string & path, const GgufFile & gf, const std::vector<ggml_tensor *> & tensors) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) MYLLAMA_ABORT("cannot reopen model file");
    std::vector<char> staging;
    for (ggml_tensor * t : tensors) {
        if (!t) continue;
        size_t nb = ggml_nbytes(t);
        staging.resize(nb);
        fin.seekg((std::streamoff) gf.tensor_file_offset(t->name));
        fin.read(staging.data(), (std::streamsize) nb);
        if (!fin) MYLLAMA_ABORT("short read for tensor %s", t->name);
        ggml_backend_tensor_set(t, staging.data(), 0, nb);
    }
}

Model * load_model(const ModelParams & mp) {
    GgufFile gf(mp.path);
    std::string arch = gf.str(gkey::ARCH);
    if (arch == "gemma3") {
        auto * m = new gemma3_model();
        m->path = mp.path;
        if (!gemma3_load(*m, mp)) {
            delete m;
            return nullptr;
        }
        return m;
    }
    MYLLAMA_ABORT("unsupported architecture '%s'", arch.c_str());
    return nullptr;
}

} // namespace myllama