#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>

namespace myllama {

void tensor_print_stats(FILE * out, const char * label, ggml_backend_t backend, ggml_tensor * t);
void tensor_print_slice(FILE * out, const char * label, ggml_backend_t backend, ggml_tensor * t,
                        int max_elems);

void tensor_print_stats_tee(FILE * out, FILE * log_dup, const char * label,
                            ggml_backend_t backend, ggml_tensor * t);
void tensor_print_slice_tee(FILE * out, FILE * log_dup, const char * label,
                            ggml_backend_t backend, ggml_tensor * t, int max_elems);

} // namespace myllama