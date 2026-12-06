#pragma once

#include "config.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <string>
#include <vector>

namespace myllama {

struct hparams_common {
    int32_t n_vocab       = 0;
    int32_t n_embd        = 0;
    int32_t n_layer       = 0;
    int32_t n_head        = 0;
    int32_t n_head_kv     = 0;
    int32_t head_dim      = 0;
    int32_t n_ff          = 0;
    int32_t n_ctx_train   = 0;
    int32_t sliding_window = 512;
    float   rms_eps       = 1e-6f;
    float   rope_theta_global = 1e6f;
};

struct Model {
    hparams_common hparams;
    std::string    arch;
    std::string    name;
    std::string    path;

    const void *      embd_data      = nullptr;
    ggml_type         embd_type      = GGML_TYPE_F32;
    size_t            embd_row_bytes = 0;

    ggml_context *                  ctx_meta = nullptr;
    std::vector<ggml_backend_buffer_t> bufs;

    void embed_tokens(const int32_t * ids, int n, float * dst) const;

    virtual ~Model();
};

struct GgufFile;
void load_embd(Model & m, ggml_tensor * tok_embd);
void load_tensors(const std::string & path, const GgufFile & gf, const std::vector<ggml_tensor *> & tensors);

Model * load_model(const ModelParams & mp);

} // namespace myllama