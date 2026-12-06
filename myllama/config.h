#pragma once

#include <string>

namespace myllama {

struct ModelParams {
    std::string path;
};

struct ContextParams {
    int n_ctx     = 4096;
    int n_threads = 8;
};

} // namespace myllama